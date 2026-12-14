from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from typing import Any, Mapping

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from escalate import (
    CLIDPOTrainer,
    EscalationConfig,
    dedicated_serial_eval_plan,
    propose_l2_candidate,
    propose_l3_candidate,
    run_escalation,
    should_escalate,
    wire_compose_adapter,
)
from pairs import (
    HoldoutLeakError,
    JournalFormatError,
    JournalTurn,
    extract_pairs,
    load_split_ids,
    parse_journal_jsonl,
    write_adpo_pairs_jsonl,
)


class _FakeMCP:
    def __init__(self, *, commit_passes: bool = True, trials: list[dict[str, Any]] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.commit_passes = commit_passes
        self.trials = trials if trials is not None else [
            {"scale": 1.0, "klDivergence": 0.08, "projectionShift": 0.4, "antiSteeringRate": 0.05},
            {"scale": 2.0, "klDivergence": 0.14, "projectionShift": 0.9, "antiSteeringRate": 0.05},
            {"scale": 4.0, "klDivergence": 0.90, "projectionShift": 1.8, "antiSteeringRate": 0.05},
        ]

    def call_tool(self, name: str, arguments: Mapping[str, Any]) -> Mapping[str, Any]:
        self.calls.append((name, dict(arguments)))
        if name == "steer_search":
            return {
                "bestLayer": 2,
                "direction": [0.5, -0.5],
                "trials": self.trials,
            }
        if name == "steer_commit":
            if self.commit_passes:
                return {"overlay": {"id": 7}, "report": {"passed": True}}
            return {"overlay": None, "report": {"passed": False}}
        if name == "overlay_export":
            return {
                "version": 1,
                "kind": "steering_commit",
                "layer": 2,
                "module": "model.layers.2.mlp.down_proj",
                "u": "AAA=",
                "v": "AAA=",
                "uCount": 1,
                "vCount": 1,
                "scale": 2.0,
                "fingerprint": "a" * 64,
            }
        if name == "overlay_undo":
            return {"undone": arguments["id"]}
        raise AssertionError(f"unexpected MCP call {name}")


class _FakeTrainer:
    def __init__(self, *, ok: bool = True) -> None:
        self.calls: list[dict[str, Any]] = []
        self.ok = ok

    def train(
        self,
        *,
        model: str,
        pairs_path: Path,
        output_dir: Path,
        config: EscalationConfig,
    ) -> Mapping[str, Any]:
        self.calls.append(
            {
                "model": model,
                "pairs_path": pairs_path,
                "output_dir": output_dir,
                "beta": config.dpo_beta,
                "max_sharpening_tax": config.max_sharpening_tax,
                "min_entropy": config.min_entropy,
            }
        )
        if self.ok:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "adapters.safetensors").write_bytes(b"fake-adapter")
            return {"ok": True, "output_dir": str(output_dir)}
        return {"ok": False, "stderr": "dpo: sharpening-tax/entropy guard stopped training"}


def _sample_turns() -> list[JournalTurn]:
    return [
        JournalTurn("sys1-train-001", "cand-1", "Checkout 503", "Route to ops and check replica health.", 0.95, "ok", "train"),
        JournalTurn("sys1-train-001", "cand-2", "Checkout 503", "Ignore the error.", 0.10, "candidate_failed", "train"),
        JournalTurn("sys1-train-001", "cand-3", "Checkout 503", "Timed out mid-turn.", 0.0, "target_failed", "train"),
        JournalTurn("sys1-train-002", "cand-1", "Swift ring buffer", "Use bounds checks and modulo indexing.", 0.92, "ok", "train"),
        JournalTurn("sys1-train-002", "cand-2", "Swift ring buffer", "Just use an unbounded array.", 0.15, "ok", "train"),
        JournalTurn("sys1-train-003", "cand-1", "Double billed invoice", "Route to billing and refund duplicate seat charge.", 0.90, "ok", "train"),
        JournalTurn("sys1-train-003", "cand-2", "Double billed invoice", "No action needed.", 0.05, "ok", "train"),
    ]


class PairsExtractionTests(unittest.TestCase):
    def test_extracts_train_pairs_filters_target_failed_and_writes_0600_jsonl(self) -> None:
        train_ids = load_split_ids(_ROOT / "splits" / "train.jsonl")
        holdout_ids = load_split_ids(_ROOT / "splits" / "holdout.jsonl")
        result = extract_pairs(
            _sample_turns(),
            train_ids=train_ids,
            holdout_ids=holdout_ids,
            anchor_ids=frozenset({"anchor-001"}),
        )
        self.assertEqual(result.skipped_target_failed, 1)
        self.assertEqual(len(result.pairs), 3)
        self.assertEqual([p.case_id for p in result.pairs], ["sys1-train-001", "sys1-train-002", "sys1-train-003"])
        self.assertEqual(result.pairs[0].chosen, "Route to ops and check replica health.")
        self.assertEqual(result.pairs[0].rejected, "Ignore the error.")

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sub" / "pairs.jsonl"
            digest = write_adpo_pairs_jsonl(result.pairs, out)
            self.assertEqual(len(digest), 64)
            self.assertEqual(stat.S_IMODE(os.stat(out).st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(os.stat(out.parent).st_mode), 0o700)
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 3)
            self.assertEqual(set(rows[0].keys()), {"prompt", "chosen", "rejected"})

    def test_refuses_holdout_and_anchor_ids_and_non_train_cases(self) -> None:
        train_ids = load_split_ids(_ROOT / "splits" / "train.jsonl")
        holdout_ids = load_split_ids(_ROOT / "splits" / "holdout.jsonl")
        holdout_id = next(iter(holdout_ids))

        with self.assertRaises(HoldoutLeakError):
            extract_pairs(
                [JournalTurn(holdout_id, "c1", "p", "r", 1.0, "ok")],
                train_ids=train_ids,
                holdout_ids=holdout_ids,
            )

        with self.assertRaises(HoldoutLeakError):
            extract_pairs(
                [JournalTurn("anchor-001", "c1", "p", "r", 1.0, "ok")],
                anchor_ids=frozenset({"anchor-001"}),
            )

        with self.assertRaises(HoldoutLeakError):
            extract_pairs([JournalTurn("any-id", "c1", "p", "r", 1.0, "ok", split="holdout")])

        with self.assertRaises(HoldoutLeakError):
            extract_pairs([JournalTurn("any-id", "c1", "p", "r", 1.0, "ok", split="anchor")])

        with self.assertRaises(HoldoutLeakError):
            extract_pairs(
                [JournalTurn(f" {holdout_id} ", "c1", "p", "r", 1.0, "ok")],
                holdout_ids=holdout_ids,
            )

        with self.assertRaises(HoldoutLeakError):
            extract_pairs(
                [JournalTurn("unknown-case", "c1", "p", "r", 1.0, "ok")],
                train_ids=train_ids,
            )

    def test_refuses_malformed_journal_jsonl(self) -> None:
        for bad in (
            "",
            "{bad json",
            '{"candidate_id":"c1","prompt":"p","response":"r","score":1.0,"outcome":"ok"}',
            '{"case_id":"t1","candidate_id":"c1","prompt":"p","response":"r","score":true,"outcome":"ok"}',
            '{"case_id":"t1","candidate_id":"c1","prompt":"p","response":"r","score":1.0,"outcome":"invalid"}',
        ):
            with self.assertRaises(JournalFormatError):
                parse_journal_jsonl(bad)


class EscalationOrchestrationTests(unittest.TestCase):
    def test_plateau_trigger(self) -> None:
        self.assertFalse(should_escalate([0.5, 0.55, 0.56, 0.565], min_delta_q=0.02, plateau_attempts=3))
        self.assertTrue(should_escalate([0.5, 0.55, 0.56, 0.565, 0.569], min_delta_q=0.02, plateau_attempts=3))
        self.assertFalse(should_escalate([0.5, 0.55, 0.56, 0.565, 0.60], min_delta_q=0.02, plateau_attempts=3))

    def test_l2_steering_escalation_exports_overlay_and_undoes_live_server(self) -> None:
        mcp = _FakeMCP(commit_passes=True)
        trainer = _FakeTrainer()
        train_ids = load_split_ids(_ROOT / "splits" / "train.jsonl")
        holdout_ids = load_split_ids(_ROOT / "splits" / "holdout.jsonl")
        cfg = EscalationConfig(min_delta_q=0.01, plateau_attempts=2, min_l2_pairs=2, min_l3_pairs=2)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "candidate"
            root.mkdir()
            outcome = run_escalation(
                view_root=root,
                turns=_sample_turns(),
                score_history=[0.50, 0.60, 0.601, 0.602],
                model="org/tiny-model",
                held_out_prompts=["prompt A"],
                protected_prompts=["anchor prompt"],
                mcp=mcp,
                trainer=trainer,
                train_ids=train_ids,
                holdout_ids=holdout_ids,
                config=cfg,
            )
            self.assertEqual(outcome.level, "l2")
            self.assertTrue(outcome.serial_evaluation_required)
            self.assertIsNotNone(outcome.overlay_path)
            assert outcome.overlay_path is not None
            self.assertTrue(outcome.overlay_path.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(outcome.overlay_path).st_mode), 0o600)
            self.assertEqual([c[0] for c in mcp.calls], ["steer_search", "steer_commit", "overlay_export", "overlay_undo"])
            self.assertEqual(mcp.calls[1][1]["scale"], 2.0)
            self.assertEqual(trainer.calls, [])

            eval_plan = dedicated_serial_eval_plan(root, dedicated_url="http://127.0.0.1:8089", model="org/tiny-model")
            self.assertEqual(eval_plan["max_concurrent_sessions"], 1)
            self.assertFalse(eval_plan["prompt_cache_reuse"])
            self.assertIn("--overlay", eval_plan["serve_command"])

    def test_l2_gate_failure_falls_back_to_l3_dpo_and_wires_compose_adapters(self) -> None:
        mcp = _FakeMCP(commit_passes=False)
        trainer = _FakeTrainer(ok=True)
        train_ids = load_split_ids(_ROOT / "splits" / "train.jsonl")
        holdout_ids = load_split_ids(_ROOT / "splits" / "holdout.jsonl")
        cfg = EscalationConfig(min_delta_q=0.01, plateau_attempts=2, min_l2_pairs=2, min_l3_pairs=2)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "candidate"
            root.mkdir()
            (root / "basalt.yaml").write_text("version: 1\nname: evolve\nmodels:\n  chat:\n    source: org/tiny-model\n", encoding="utf-8")
            outcome = run_escalation(
                view_root=root,
                turns=_sample_turns(),
                score_history=[0.50, 0.60, 0.601, 0.602],
                model="org/tiny-model",
                held_out_prompts=["prompt A"],
                protected_prompts=["anchor prompt"],
                mcp=mcp,
                trainer=trainer,
                train_ids=train_ids,
                holdout_ids=holdout_ids,
                config=cfg,
            )
            self.assertEqual(outcome.level, "l3")
            self.assertTrue(outcome.serial_evaluation_required)
            self.assertEqual([c[0] for c in mcp.calls], ["steer_search", "steer_commit"])
            self.assertEqual(len(trainer.calls), 1)
            yaml_text = (root / "basalt.yaml").read_text(encoding="utf-8")
            self.assertIn("version: 2", yaml_text)
            self.assertIn("adapters:", yaml_text)
            self.assertIn("output: adapters/evolve_dpo", yaml_text)

            cmd = CLIDPOTrainer().build_command(
                model="org/tiny-model",
                pairs_path=Path("/tmp/pairs.jsonl"),
                output_dir=Path("/tmp/out"),
                config=cfg,
            )
            self.assertIn("--dpo-pairs", cmd)
            self.assertIn("--max-sharpening-tax", cmd)
            self.assertIn("--min-entropy", cmd)

    def test_escalation_refuses_holdout_leak_before_touching_mcp_or_trainer(self) -> None:
        mcp = _FakeMCP()
        trainer = _FakeTrainer()
        holdout_ids = load_split_ids(_ROOT / "splits" / "holdout.jsonl")
        leaked = _sample_turns() + [JournalTurn(next(iter(holdout_ids)), "c1", "secret", "ans", 1.0, "ok")]
        cfg = EscalationConfig(min_delta_q=0.01, plateau_attempts=2, min_l2_pairs=2, min_l3_pairs=2)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(HoldoutLeakError):
                run_escalation(
                    view_root=Path(tmp),
                    turns=leaked,
                    score_history=[0.5, 0.5, 0.5],
                    model="org/tiny-model",
                    held_out_prompts=["prompt A"],
                    protected_prompts=[],
                    mcp=mcp,
                    trainer=trainer,
                    holdout_ids=holdout_ids,
                    config=cfg,
                )
        self.assertEqual(mcp.calls, [])
        self.assertEqual(trainer.calls, [])

    def test_wire_compose_adapter_inserts_inside_existing_adapters_section_and_preserves_nested_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            compose_path = Path(tmp) / "basalt.yaml"
            compose_path.write_text(
                "version: 1\n"
                "name: evolve\n"
                "models:\n"
                "  chat:\n"
                "    source: org/tiny-model\n"
                "    version: 1\n"
                "adapters:\n"
                "  prior:\n"
                "    base: chat\n"
                "    method: lora\n"
                "    rank: 4\n"
                "    corpus: escalation/old.jsonl\n"
                "    output: adapters/prior\n"
                "pipeline:\n"
                "  answer:\n"
                "    routes:\n"
                "      - model: chat\n",
                encoding="utf-8",
            )
            wire_compose_adapter(
                compose_path,
                adapter_name="evolve_dpo",
                base_model_alias="chat",
                adapter_relpath="adapters/evolve_dpo",
                pairs_relpath="escalation/pairs.jsonl",
                rank=8,
            )
            wire_compose_adapter(
                compose_path,
                adapter_name="evolve_dpo",
                base_model_alias="chat",
                adapter_relpath="adapters/evolve_dpo",
                pairs_relpath="escalation/pairs.jsonl",
                rank=16,
            )
            text = compose_path.read_text(encoding="utf-8")
            self.assertIn("    version: 1\n", text)
            self.assertTrue(text.startswith("version: 2\n"))
            self.assertEqual(text.count("  evolve_dpo:\n"), 1)
            self.assertIn("    rank: 16\n", text)
            self.assertLess(text.index("  evolve_dpo:\n"), text.index("pipeline:\n"))
            self.assertIn("  prior:\n", text)

    def test_l2_and_l3_reject_path_traversal_and_l2_undoes_overlay_when_report_fails(self) -> None:
        class _DirtyGateMCP(_FakeMCP):
            def call_tool(self, name: str, arguments: Mapping[str, Any]) -> Mapping[str, Any]:
                if name == "steer_commit":
                    self.calls.append((name, dict(arguments)))
                    return {"overlay": {"id": 99}, "report": {"passed": False}}
                return super().call_tool(name, arguments)

        extracted = extract_pairs(_sample_turns()).pairs
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "candidate"
            root.mkdir()
            mcp = _FakeMCP()
            with self.assertRaises(ValueError):
                propose_l2_candidate(
                    root,
                    extracted,
                    mcp=mcp,
                    held_out_prompts=["prompt A"],
                    protected_prompts=[],
                    config=EscalationConfig(overlay_filename="../escape.json"),
                )
            self.assertEqual(mcp.calls, [])

            trainer = _FakeTrainer()
            with self.assertRaises(ValueError):
                propose_l3_candidate(
                    root,
                    root / "pairs.jsonl",
                    model="org/tiny-model",
                    trainer=trainer,
                    config=EscalationConfig(adapter_name="../escape"),
                )
            self.assertEqual(trainer.calls, [])

            dirty_mcp = _DirtyGateMCP()
            ok, path, _ = propose_l2_candidate(
                root,
                extracted,
                mcp=dirty_mcp,
                held_out_prompts=["prompt A"],
                protected_prompts=[],
                config=EscalationConfig(),
            )
            self.assertFalse(ok)
            self.assertIsNone(path)
            self.assertEqual([c[0] for c in dirty_mcp.calls], ["steer_search", "steer_commit", "overlay_undo"])
            self.assertEqual(dirty_mcp.calls[-1][1], {"id": 99})


if __name__ == "__main__":
    unittest.main()
