from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Any, Protocol

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")

if __package__:
    from .pairs import (
        ADPOPair,
        JournalTurn,
        extract_pairs,
        write_adpo_pairs_jsonl,
        write_owner_only_bytes,
    )
else:
    from pairs import (
        ADPOPair,
        JournalTurn,
        extract_pairs,
        write_adpo_pairs_jsonl,
        write_owner_only_bytes,
    )


@dataclass(frozen=True)
class EscalationConfig:
    min_delta_q: float = 0.01
    plateau_attempts: int = 3
    min_l2_pairs: int = 20
    min_l3_pairs: int = 200
    max_kl: float = 0.25
    max_perplexity_rise: float = 0.15
    max_anti_steering_rate: float = 0.25
    scales: tuple[float, ...] = (1.0, 2.0, 4.0)
    max_contrast_pairs: int = 16
    dpo_beta: float = 0.1
    dpo_iterations: int = 20
    dpo_learning_rate: float = 5e-5
    dpo_rank: int = 8
    max_sharpening_tax: float = 0.8
    min_entropy: float = 0.05
    adapter_name: str = "evolve_dpo"
    base_model_alias: str = "chat"
    overlay_filename: str = "steering.overlay.json"


@dataclass(frozen=True)
class EscalationOutcome:
    level: str
    candidate_root: Path
    overlay_path: Path | None = None
    adapter_dir: Path | None = None
    pairs_path: Path | None = None
    pairs_sha256: str | None = None
    serial_evaluation_required: bool = False
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)


class MCPToolCaller(Protocol):
    def call_tool(self, name: str, arguments: Mapping[str, Any]) -> Mapping[str, Any]: ...


class DPOTrainerRunner(Protocol):
    def train(
        self,
        *,
        model: str,
        pairs_path: Path,
        output_dir: Path,
        config: EscalationConfig,
    ) -> Mapping[str, Any]: ...


class StdioMCPClient:
    def __init__(self, command: Sequence[str], *, timeout_seconds: float = 120.0) -> None:
        self._command = list(command)
        self._timeout = timeout_seconds
        self._proc: subprocess.Popen[str] | None = None
        self._next_id = 1

    def __enter__(self) -> StdioMCPClient:
        self._proc = subprocess.Popen(
            self._command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self._rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "basalt-evolve-escalate", "version": "1.0"}})
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
            self._proc = None

    def call_tool(self, name: str, arguments: Mapping[str, Any]) -> Mapping[str, Any]:
        result = self._rpc("tools/call", {"name": name, "arguments": dict(arguments)})
        content = result.get("content")
        if isinstance(content, list) and content and isinstance(content[0], Mapping):
            text = content[0].get("text")
            if isinstance(text, str):
                parsed = json.loads(text)
                if isinstance(parsed, Mapping):
                    return parsed
        raise RuntimeError(f"unexpected MCP response for {name}: {result!r}")

    def _rpc(self, method: str, params: Mapping[str, Any]) -> Mapping[str, Any]:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("StdioMCPClient must be entered as a context manager")
        req_id = self._next_id
        self._next_id += 1
        line = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": dict(params)}) + "\n"
        self._proc.stdin.write(line)
        self._proc.stdin.flush()
        raw = self._proc.stdout.readline()
        if not raw:
            raise RuntimeError(f"MCP server closed stdout while awaiting {method}")
        resp = json.loads(raw)
        if "error" in resp:
            raise RuntimeError(f"MCP error on {method}: {resp['error']}")
        result = resp.get("result")
        if not isinstance(result, Mapping):
            raise RuntimeError(f"MCP missing result on {method}: {resp!r}")
        return result


class CLIDPOTrainer:
    def __init__(self, basalt_bin: str = "basalt", *, timeout_seconds: float = 1800.0) -> None:
        self._bin = basalt_bin
        self._timeout = timeout_seconds

    def build_command(
        self,
        *,
        model: str,
        pairs_path: Path,
        output_dir: Path,
        config: EscalationConfig,
    ) -> list[str]:
        return [
            self._bin,
            "models",
            "train",
            model,
            "--dpo-pairs",
            str(pairs_path),
            "--dpo-beta",
            str(config.dpo_beta),
            "--iterations",
            str(config.dpo_iterations),
            "--learning-rate",
            str(config.dpo_learning_rate),
            "--rank",
            str(config.dpo_rank),
            "--max-sharpening-tax",
            str(config.max_sharpening_tax),
            "--min-entropy",
            str(config.min_entropy),
            "--output",
            str(output_dir),
        ]

    def train(
        self,
        *,
        model: str,
        pairs_path: Path,
        output_dir: Path,
        config: EscalationConfig,
    ) -> Mapping[str, Any]:
        cmd = self.build_command(model=model, pairs_path=pairs_path, output_dir=output_dir, config=config)
        completed = subprocess.run(cmd, capture_output=True, text=True, timeout=self._timeout, check=False)
        if completed.returncode != 0:
            return {
                "ok": False,
                "returncode": completed.returncode,
                "stderr": completed.stderr.strip(),
                "stdout": completed.stdout.strip(),
            }
        return {"ok": True, "returncode": 0, "output_dir": str(output_dir), "stdout": completed.stdout.strip()}


def should_escalate(score_history: Sequence[float], *, min_delta_q: float, plateau_attempts: int) -> bool:
    if not math.isfinite(min_delta_q) or min_delta_q < 0:
        raise ValueError("min_delta_q must be finite and non-negative")
    if plateau_attempts < 1:
        raise ValueError("plateau_attempts must be at least 1")
    for score in score_history:
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
            raise ValueError("score_history must contain finite numbers")
    if len(score_history) <= plateau_attempts:
        return False
    best = float(score_history[0])
    stalled = 0
    for raw in score_history[1:]:
        score = float(raw)
        if score - best >= min_delta_q:
            best = score
            stalled = 0
        else:
            best = max(best, score)
            stalled += 1
    return stalled >= plateau_attempts


def select_best_trial_scale(
    trials: Sequence[Mapping[str, Any]],
    *,
    max_kl: float,
    max_anti_steering_rate: float,
) -> float | None:
    best_scale: float | None = None
    best_shift = -math.inf
    best_kl = math.inf
    for trial in trials:
        scale = trial.get("scale")
        kl = trial.get("klDivergence")
        shift = trial.get("projectionShift")
        anti = trial.get("antiSteeringRate", 0.0)
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in (scale, kl, shift, anti)):
            continue
        f_scale, f_kl, f_shift, f_anti = float(scale), float(kl), float(shift), float(anti)
        if f_scale == 0.0 or f_kl > max_kl or f_anti > max_anti_steering_rate:
            continue
        if f_shift > best_shift or (f_shift == best_shift and f_kl < best_kl):
            best_scale = f_scale
            best_shift = f_shift
            best_kl = f_kl
    return best_scale


def _safe_child_path(base_dir: Path, name: str, *, label: str) -> Path:
    if not name or name in (".", "..") or not _SAFE_SEGMENT_RE.match(name):
        raise ValueError(f"invalid {label}: {name!r}")
    resolved_base = base_dir.resolve()
    candidate = (resolved_base / name).resolve()
    try:
        candidate.relative_to(resolved_base)
    except ValueError as exc:
        raise ValueError(f"{label} escapes {base_dir}: {name!r}") from exc
    return base_dir / name


def _validate_yaml_scalar(value: str, *, label: str) -> str:
    if not value or any(ch in value for ch in ("\n", "\r", "\0")):
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def propose_l2_candidate(
    view_root: Path,
    pairs: Sequence[ADPOPair],
    *,
    mcp: MCPToolCaller,
    held_out_prompts: Sequence[str],
    protected_prompts: Sequence[str],
    config: EscalationConfig,
) -> tuple[bool, Path | None, dict[str, Any]]:
    overlay_path = _safe_child_path(view_root / "overlays", config.overlay_filename, label="overlay_filename")
    chosen_pairs = list(pairs[: config.max_contrast_pairs])
    if len(chosen_pairs) < 2:
        return False, None, {"reason": "need at least 2 pairs for steer_search"}
    positive = [f"{p.prompt}\n{p.chosen}" for p in chosen_pairs]
    negative = [f"{p.prompt}\n{p.rejected}" for p in chosen_pairs]
    search = mcp.call_tool(
        "steer_search",
        {
            "positive": positive,
            "negative": negative,
            "heldOut": list(held_out_prompts),
            "protectedPrompts": list(protected_prompts),
            "scales": list(config.scales),
            "topHeads": 0,
        },
    )
    trials = search.get("trials")
    scale = select_best_trial_scale(
        trials if isinstance(trials, list) else (),
        max_kl=config.max_kl,
        max_anti_steering_rate=config.max_anti_steering_rate,
    )
    if scale is None:
        return False, None, {"reason": "no steer_search trial satisfied KL and anti-steering gates", "search": dict(search)}
    verdict = mcp.call_tool(
        "steer_commit",
        {
            "layer": search["bestLayer"],
            "direction": search["direction"],
            "scale": scale,
            "positive": positive,
            "negative": negative,
            "heldOut": list(held_out_prompts),
            "protectedPrompts": list(protected_prompts),
            "maxKL": config.max_kl,
            "maxPerplexityRise": config.max_perplexity_rise,
            "maxAntiSteeringRate": config.max_anti_steering_rate,
        },
    )
    overlay = verdict.get("overlay")
    report = verdict.get("report")
    overlay_id = overlay.get("id") if isinstance(overlay, Mapping) else None
    passed = overlay_id is not None and (not isinstance(report, Mapping) or report.get("passed") is not False)
    if not passed:
        if overlay_id is not None:
            mcp.call_tool("overlay_undo", {"id": overlay_id})
        return False, None, {"reason": "steer_commit failed quality or anti-steering gate", "verdict": dict(verdict)}
    try:
        manifest = mcp.call_tool("overlay_export", {"id": overlay_id})
        write_owner_only_bytes((json.dumps(dict(manifest), sort_keys=True) + "\n").encode("utf-8"), overlay_path)
    finally:
        mcp.call_tool("overlay_undo", {"id": overlay_id})
    return True, overlay_path, {"scale": scale, "layer": search["bestLayer"], "overlay_id": overlay_id}


def wire_compose_adapter(
    compose_path: Path,
    *,
    adapter_name: str,
    base_model_alias: str,
    adapter_relpath: str,
    pairs_relpath: str,
    rank: int,
) -> None:
    if not adapter_name or adapter_name in (".", "..") or not _SAFE_SEGMENT_RE.match(adapter_name):
        raise ValueError(f"invalid adapter_name: {adapter_name!r}")
    if not base_model_alias or not _SAFE_SEGMENT_RE.match(base_model_alias):
        raise ValueError(f"invalid base_model_alias: {base_model_alias!r}")
    _validate_yaml_scalar(adapter_relpath, label="adapter_relpath")
    _validate_yaml_scalar(pairs_relpath, label="pairs_relpath")
    existing = compose_path.read_text(encoding="utf-8") if compose_path.is_file() else f"version: 2\nname: evolve\nmodels:\n  {base_model_alias}:\n    source: default\n"
    lines = existing.splitlines()
    upgraded: list[str] = []
    saw_version = False
    for line in lines:
        if not line[:1].isspace() and line.startswith("version:"):
            upgraded.append("version: 2")
            saw_version = True
        else:
            upgraded.append(line)
    if not saw_version:
        upgraded.insert(0, "version: 2")
    block_lines = [
        f"  {adapter_name}:",
        f"    base: {base_model_alias}",
        "    method: lora",
        f"    rank: {rank}",
        f"    corpus: {pairs_relpath}",
        f"    output: {adapter_relpath}",
    ]
    adapters_idx = next(
        (idx for idx, line in enumerate(upgraded) if not line[:1].isspace() and line.strip() == "adapters:"),
        None,
    )
    if adapters_idx is None:
        while upgraded and not upgraded[-1].strip():
            upgraded.pop()
        upgraded.append("adapters:")
        upgraded.extend(block_lines)
    else:
        section_end = len(upgraded)
        for idx in range(adapters_idx + 1, len(upgraded)):
            line = upgraded[idx]
            if line and not line[:1].isspace() and not line.startswith("#"):
                section_end = idx
                break
        section = upgraded[adapters_idx + 1 : section_end]
        filtered: list[str] = []
        skip_indent: int | None = None
        entry_prefix = f"  {adapter_name}:"
        for line in section:
            stripped = line.strip()
            indent = len(line) - len(line.lstrip(" "))
            if skip_indent is not None:
                if not stripped or indent > skip_indent:
                    continue
                skip_indent = None
            if line.startswith(entry_prefix) and (len(line) == len(entry_prefix) or line[len(entry_prefix) :].strip() == ""):
                skip_indent = 2
                continue
            filtered.append(line)
        while filtered and not filtered[-1].strip():
            filtered.pop()
        upgraded = upgraded[: adapters_idx + 1] + filtered + block_lines + upgraded[section_end:]
    updated = "\n".join(upgraded).rstrip("\n") + "\n"
    write_owner_only_bytes(updated.encode("utf-8"), compose_path)


def propose_l3_candidate(
    view_root: Path,
    pairs_path: Path,
    *,
    model: str,
    trainer: DPOTrainerRunner,
    config: EscalationConfig,
) -> tuple[bool, Path | None, dict[str, Any]]:
    adapter_dir = _safe_child_path(view_root / "adapters", config.adapter_name, label="adapter_name")
    if not config.base_model_alias or not _SAFE_SEGMENT_RE.match(config.base_model_alias):
        raise ValueError(f"invalid base_model_alias: {config.base_model_alias!r}")
    result = trainer.train(model=model, pairs_path=pairs_path, output_dir=adapter_dir, config=config)
    if not result.get("ok"):
        return False, None, {"reason": "offline DPO training failed", "trainer": dict(result)}
    adapter_rel = adapter_dir.relative_to(view_root).as_posix()
    pairs_rel = pairs_path.relative_to(view_root).as_posix() if pairs_path.is_relative_to(view_root) else str(pairs_path)
    wire_compose_adapter(
        view_root / "basalt.yaml",
        adapter_name=config.adapter_name,
        base_model_alias=config.base_model_alias,
        adapter_relpath=adapter_rel,
        pairs_relpath=pairs_rel,
        rank=config.dpo_rank,
    )
    return True, adapter_dir, {"adapter_name": config.adapter_name, "trainer": dict(result)}


def dedicated_serial_eval_plan(
    candidate_root: Path,
    *,
    dedicated_url: str,
    model: str,
) -> dict[str, Any]:
    overlays = sorted((candidate_root / "overlays").glob("*.json")) if (candidate_root / "overlays").is_dir() else []
    adapters_dir = candidate_root / "adapters"
    adapters = sorted(p for p in adapters_dir.iterdir() if p.is_dir()) if adapters_dir.is_dir() else []
    serve_args = ["basalt", "serve", model]
    for overlay in overlays:
        serve_args.extend(["--overlay", str(overlay)])
    for adapter in adapters:
        serve_args.extend(["--adapter", f"{adapter.name}={adapter}"])
    return {
        "dedicated_url": dedicated_url,
        "max_concurrent_sessions": 1,
        "prompt_cache_reuse": False if overlays else True,
        "overlays": [str(p) for p in overlays],
        "adapters": [str(p) for p in adapters],
        "serve_command": serve_args,
    }


def run_escalation(
    *,
    view_root: Path,
    turns: Sequence[JournalTurn],
    score_history: Sequence[float],
    model: str,
    held_out_prompts: Sequence[str],
    protected_prompts: Sequence[str],
    mcp: MCPToolCaller,
    trainer: DPOTrainerRunner,
    train_ids: frozenset[str] | None = None,
    holdout_ids: frozenset[str] = frozenset(),
    anchor_ids: frozenset[str] = frozenset(),
    config: EscalationConfig = EscalationConfig(),
) -> EscalationOutcome:
    if not should_escalate(score_history, min_delta_q=config.min_delta_q, plateau_attempts=config.plateau_attempts):
        return EscalationOutcome(level="none", candidate_root=view_root, reason="not plateaued")
    extracted = extract_pairs(
        turns,
        train_ids=train_ids,
        holdout_ids=holdout_ids,
        anchor_ids=anchor_ids,
    )
    if not extracted.pairs:
        return EscalationOutcome(level="failed", candidate_root=view_root, reason="no contrastive pairs extracted")
    pairs_path = view_root / "escalation" / "pairs.jsonl"
    pairs_sha = write_adpo_pairs_jsonl(extracted.pairs, pairs_path)

    l2_details: dict[str, Any] = {}
    if len(extracted.pairs) >= config.min_l2_pairs:
        ok_l2, overlay_path, l2_details = propose_l2_candidate(
            view_root,
            extracted.pairs,
            mcp=mcp,
            held_out_prompts=held_out_prompts,
            protected_prompts=protected_prompts,
            config=config,
        )
        if ok_l2 and overlay_path is not None:
            return EscalationOutcome(
                level="l2",
                candidate_root=view_root,
                overlay_path=overlay_path,
                pairs_path=pairs_path,
                pairs_sha256=pairs_sha,
                serial_evaluation_required=True,
                reason="L2 steering overlay exported",
                details=l2_details,
            )
    else:
        l2_details = {"reason": f"insufficient pairs for L2 ({len(extracted.pairs)} < {config.min_l2_pairs})"}

    if len(extracted.pairs) >= config.min_l3_pairs:
        ok_l3, adapter_dir, l3_details = propose_l3_candidate(
            view_root,
            pairs_path,
            model=model,
            trainer=trainer,
            config=config,
        )
        if ok_l3 and adapter_dir is not None:
            return EscalationOutcome(
                level="l3",
                candidate_root=view_root,
                adapter_dir=adapter_dir,
                pairs_path=pairs_path,
                pairs_sha256=pairs_sha,
                serial_evaluation_required=True,
                reason="L3 DPO adapter trained after L2 fallback",
                details={"l2": l2_details, "l3": l3_details},
            )
        return EscalationOutcome(
            level="failed",
            candidate_root=view_root,
            pairs_path=pairs_path,
            pairs_sha256=pairs_sha,
            reason="both L2 and L3 escalation failed",
            details={"l2": l2_details, "l3": l3_details},
        )
    return EscalationOutcome(
        level="failed",
        candidate_root=view_root,
        pairs_path=pairs_path,
        pairs_sha256=pairs_sha,
        reason=f"L2 did not pass and insufficient pairs for L3 ({len(extracted.pairs)} < {config.min_l3_pairs})",
        details={"l2": l2_details},
    )
