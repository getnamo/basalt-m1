from __future__ import annotations

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
import unittest
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from _contract_compat import KEEP, AgentView, LaunchContext, Message, TargetConfigurationError, Usage
from basalt_target import (
    OUTCOME_RULES,
    WRITABLE_PATHS_LIMITATION,
    assign_receipt_credit,
    build,
    build_editor_context,
    classify_http_outcome,
    classify_transport_error,
    format_editor_context,
)
from conformance import check_holdout_separation, run_offline_conformance, validate_description


class _MockBasaltState:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.handlers: dict[str, Any] = {}
        self.release_gate = threading.Event()


class _MockBasaltServer:
    def __init__(self) -> None:
        self.state = _MockBasaltState()
        state = self.state

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8") if length else ""
                parsed = json.loads(raw) if raw else {}
                headers = {k.lower(): v for k, v in self.headers.items()}
                record = {"path": self.path, "headers": headers, "body": parsed}
                state.requests.append(record)
                handler = state.handlers.get(self.path)
                if handler is None:
                    self._send(404, {"error": {"type": "not_found_error", "message": f"unknown path {self.path}"}})
                    return
                result = handler(record)
                if result == "drop":
                    self.close_connection = True
                    return
                status, payload = result
                self._send(status, payload)

            def _send(self, status: int, payload: Any) -> None:
                body = payload.encode("utf-8") if isinstance(payload, str) else json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                return

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self._closed = False
        self._thread.start()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.state.release_gate.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


def _unused_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_candidate(tmp: Path, *, yaml_text: str | None = "version: 1\nname: test\n", skills: dict[str, str] | None = None) -> Path:
    root = tmp / "candidate"
    root.mkdir(parents=True, exist_ok=True)
    if yaml_text is not None:
        (root / "basalt.yaml").write_text(yaml_text, encoding="utf-8")
    for rel, content in (skills or {"skills/01_base.md": "Always be concise.", "skills/02_format.md": "Cite facts."}).items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return root


class OutcomeTableTests(unittest.TestCase):
    def test_every_rule_row_is_reachable(self) -> None:
        cases = {
            "compose_budget_refused": ("apply", 400, "compose apply: the new system does not fit, nothing changed: 28 GB > 24 GB", "invalid_request_error", True, "candidate_failed", "basalt", "plan.refused"),
            "metal_oom_status": ("turn", 507, "OOM: requested 28000 MB, available 24000 MB.", "server_error", True, "target_failed", "basalt", "metal.oom"),
            "metal_oom_message": ("turn", 500, "Metal/MLX failure: command buffer failed due to Metal OOM", "server_error", True, "target_failed", "basalt", "metal.oom"),
            "compose_schema_invalid": ("apply", 400, "compose apply: line 3: unknown field 'bogus'", "invalid_request_error", True, "candidate_failed", "basalt", "compose.invalid"),
            "server_busy_503": ("turn", 503, "Server is busy: every generation slot and queue place is taken.", "server_error", True, "target_failed", "basalt", "server.busy"),
            "server_busy_message": ("turn", 200, "overloaded_error: serverBusy", "overloaded_error", True, "target_failed", "basalt", "server.busy"),
            "cloud_rate_limit_429": ("turn", 429, "Rate limit exceeded.", "rate_limit_error", True, "target_failed", "cloud", "rate.limited"),
            "cloud_rate_limit_message": ("turn", 200, "upstream returned 429 too many requests", "rate_limit_error", True, "target_failed", "cloud", "rate.limited"),
            "http_5xx": ("turn", 502, "upstream bad gateway", "server_error", True, "target_failed", "http", "server.error"),
            "turn_invalid_request": ("turn", 422, "schema validation failed", "invalid_request_error", True, "candidate_failed", "basalt", "schema.invalid"),
        }
        self.assertEqual(set(cases.keys()), {r.name for r in OUTCOME_RULES})
        for name, (phase, status, body, err_type, has_err, exp_outcome, exp_cat, exp_code) in cases.items():
            with self.subTest(rule=name):
                outcome, reason = classify_http_outcome(phase, status, body, err_type, has_error_envelope=has_err)
                self.assertEqual(outcome, exp_outcome)
                self.assertIsNotNone(reason)
                self.assertEqual((reason.category, reason.code), (exp_cat, exp_code))

    def test_ok_200_text_mentioning_errors_is_not_misclassified(self) -> None:
        outcome, reason = classify_http_outcome(
            "turn",
            200,
            '{"choices":[{"message":{"content":"HTTP 429 means rate limit and Metal OOM means out of memory."}}]}',
            "",
            has_error_envelope=False,
        )
        self.assertEqual(outcome, "ok")
        self.assertIsNone(reason)

    def test_turn_400_mentioning_rate_limit_stays_schema_invalid_and_plan_429_is_rate_limited(self) -> None:
        outcome, reason = classify_http_outcome(
            "turn",
            400,
            "validation error: rate_limit must be positive",
            "invalid_request_error",
            has_error_envelope=True,
        )
        self.assertEqual(outcome, "candidate_failed")
        self.assertIsNotNone(reason)
        self.assertEqual((reason.category, reason.code), ("basalt", "schema.invalid"))

        plan_outcome, plan_reason = classify_http_outcome(
            "plan",
            429,
            "too many requests",
            "rate_limit_error",
            has_error_envelope=True,
        )
        self.assertEqual(plan_outcome, "target_failed")
        self.assertIsNotNone(plan_reason)
        self.assertEqual((plan_reason.category, plan_reason.code), ("cloud", "rate.limited"))

    def test_transport_error_classification(self) -> None:
        outcome, reason = classify_transport_error(TimeoutError("timed out"))
        self.assertEqual((outcome, reason.category, reason.code), ("target_failed", "transport", "timeout"))
        outcome, reason = classify_transport_error(ConnectionRefusedError("refused"))
        self.assertEqual((outcome, reason.category, reason.code), ("target_failed", "transport", "connection.refused"))
        outcome, reason = classify_transport_error(OSError("dns failure"))
        self.assertEqual((outcome, reason.category, reason.code), ("target_failed", "transport", "network.error"))


class BasaltTargetMockServerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.server = _MockBasaltServer()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)

    def tearDown(self) -> None:
        self.server.close()
        self.tmpdir.cleanup()

    def _context(self, **env_overrides: str) -> LaunchContext:
        env = {
            "BASALT_URL": self.server.url,
            "BASALT_ENDPOINT": "pipeline",
            "BASALT_TEMPERATURE": "0",
            "BASALT_CACHE_KEY": "evolve-target",
            "BASALT_TIMEOUT_SECONDS": "2",
        }
        env.update(env_overrides)
        return LaunchContext(env=env, secrets={"BASALT_API_KEY": "sk-secret-value"}, work_directory=self.tmp)

    async def test_pipeline_happy_path_receipt_events_skills_and_single_apply(self) -> None:
        self.server.state.handlers["/v1/compose/apply"] = lambda _req: (200, {"added": [], "kept": ["chat"]})
        self.server.state.handlers["/v1/pipeline"] = lambda _req: (
            200,
            {
                "perceived": {},
                "answers": {"route": {"answered_by": "decide", "label": "code"}},
                "system2": {"model": "chat", "text": "Implemented ring buffer."},
                "receipt": {
                    "stages": [
                        {"stage": "decide", "model": "jev", "ms": 18, "tokens": 42, "route": 0, "skipped": ["frontier"], "escalated": False},
                        {"stage": "answer", "model": "chat", "ms": 210, "tokens": 128, "route": 0, "rule": "pipeline.answer.routes[0]", "skipped": None, "escalated": True},
                    ],
                    "answered_by": {"route": "decide"},
                    "escalated": True,
                    "system2_calls": 1,
                    "ms": 228,
                },
            },
        )
        root = _make_candidate(self.tmp)
        agent = await build(self._context())(AgentView(root=root, seed_mode="none"))
        state = await agent.open({}, session_id="s1", seed=None)
        turn1 = await agent.turn(Message("Write a ring buffer", fields={"task": "Return Swift code."}), state, session_id="s1", seed=7)
        turn2 = await agent.turn(Message("Second question"), turn1.state, session_id="s1", seed=None)
        await agent.close_session("s1")
        await agent.aclose()

        self.assertEqual(turn1.outcome, "ok")
        self.assertEqual(turn1.text, "Implemented ring buffer.")
        self.assertEqual(turn1.usage, Usage(prompt=None, completion=170, cached=None, total=170))
        self.assertEqual(
            turn1.events[:2],
            (
                {"type": "basalt.stage", "stage": "decide", "model": "jev", "ms": 18, "tokens": 42, "route": 0, "rule": None, "skipped": ["frontier"], "escalated": False},
                {"type": "basalt.stage", "stage": "answer", "model": "chat", "ms": 210, "tokens": 128, "route": 0, "rule": "pipeline.answer.routes[0]", "skipped": None, "escalated": True},
            ),
        )
        self.assertEqual(len(turn1.events), 3)
        self.assertEqual(turn1.events[2]["type"], "basalt.credit")
        self.assertEqual(turn1.events[2]["suspect_stage"], "decide")
        self.assertIn("pipeline.decide", turn1.events[2]["suspect_paths"])
        self.assertIn("pipeline.answer.routes[0].when", turn1.events[2]["suspect_paths"])
        self.assertEqual(turn1.provenance.used, ("skills/01_base.md", "skills/02_format.md", "basalt.yaml"))
        self.assertEqual(turn2.outcome, "ok")
        self.assertEqual(turn2.state, {"turns": 2})

        paths = [r["path"] for r in self.server.state.requests]
        self.assertEqual(paths, ["/v1/compose/apply", "/v1/pipeline", "/v1/pipeline"])
        pipeline_req = self.server.state.requests[1]
        self.assertEqual(pipeline_req["headers"]["authorization"], "Bearer sk-secret-value")
        self.assertEqual(pipeline_req["headers"]["x-basalt-cache-key"], "evolve-target")
        self.assertEqual(pipeline_req["body"]["seed"], 7)
        self.assertIn("Always be concise.", pipeline_req["body"]["task"])
        self.assertIn("Cite facts.", pipeline_req["body"]["task"])
        self.assertIn("Return Swift code.", pipeline_req["body"]["task"])

    async def test_chat_completions_usage_cached_receipt_and_multiturn_state(self) -> None:
        self.server.state.handlers["/v1/chat/completions"] = lambda req: (
            200,
            {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "model": "gemma-4",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": f"reply:{len(req['body']['messages'])}"}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 25,
                    "total_tokens": 145,
                    "prompt_tokens_details": {"cached_tokens": 96},
                },
                "basalt_receipt": {
                    "stages": [{"stage": "answer", "model": "gemma-4", "ms": 95, "tokens": 145, "route": None, "skipped": None, "escalated": False}],
                },
            },
        )
        root = _make_candidate(self.tmp, yaml_text=None)
        agent = await build(self._context(BASALT_ENDPOINT="chat", BASALT_MODEL="gemma-4", BASALT_MAX_TOKENS="256"))(AgentView(root=root))
        state = await agent.open({}, session_id="chat-1", seed=None)
        t1 = await agent.turn(Message("Hello"), state, session_id="chat-1", seed=None)
        t2 = await agent.turn(Message("Follow up"), t1.state, session_id="chat-1", seed=None)
        await agent.aclose()

        self.assertEqual(t1.outcome, "ok")
        self.assertEqual(t1.text, "reply:2")
        self.assertEqual(t2.text, "reply:4")
        self.assertEqual(t1.usage, Usage(prompt=120, completion=25, cached=96, total=145))
        self.assertEqual(len(t1.events), 2)
        self.assertEqual(t1.events[0]["type"], "basalt.stage")
        self.assertEqual(t1.events[1]["type"], "basalt.credit")
        self.assertEqual(t1.events[1]["suspect_stage"], "answer")
        req1 = self.server.state.requests[0]
        self.assertEqual(req1["headers"]["x-basalt-receipt"], "1")
        self.assertEqual(req1["body"]["messages"][0]["role"], "system")
        self.assertIn("Always be concise.", req1["body"]["messages"][0]["content"])
        self.assertEqual(req1["body"]["max_tokens"], 256)
        self.assertEqual(req1["body"]["temperature"], 0.0)

    async def test_compose_apply_plan_refused_and_compose_invalid(self) -> None:
        self.server.state.handlers["/v1/compose/apply"] = lambda _req: (
            400,
            {"type": "error", "error": {"type": "invalid_request_error", "message": "compose apply: the new system does not fit, nothing changed: 30 GB exceeds working set"}},
        )
        root = _make_candidate(self.tmp)
        agent = await build(self._context())(AgentView(root=root))
        state = await agent.open({}, session_id="s1", seed=None)
        r1 = await agent.turn(Message("hi"), state, session_id="s1", seed=None)
        r2 = await agent.turn(Message("hi again"), state, session_id="s1", seed=None)
        await agent.aclose()

        self.assertEqual(r1.outcome, "candidate_failed")
        self.assertEqual((r1.reason.category, r1.reason.code), ("basalt", "plan.refused"))
        self.assertIs(r1.state, KEEP)
        self.assertEqual(r2.outcome, "candidate_failed")
        self.assertEqual(len(self.server.state.requests), 1)

        self.server.state.requests.clear()
        self.server.state.handlers["/v1/compose/apply"] = lambda _req: (
            400,
            {"type": "error", "error": {"type": "invalid_request_error", "message": "compose apply: unknown field 'bad_key'"}},
        )
        agent2 = await build(self._context())(AgentView(root=root))
        s2 = await agent2.open({}, session_id="s2", seed=None)
        r3 = await agent2.turn(Message("hi"), s2, session_id="s2", seed=None)
        await agent2.aclose()
        self.assertEqual(r3.outcome, "candidate_failed")
        self.assertEqual((r3.reason.category, r3.reason.code), ("basalt", "compose.invalid"))

    async def test_transient_apply_503_recovers_on_next_turn(self) -> None:
        attempts = {"count": 0}

        def apply_handler(_req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            attempts["count"] += 1
            if attempts["count"] == 1:
                return 503, {"error": {"type": "server_error", "message": "Server is busy: every generation slot and queue place is taken."}}
            return 200, {"kept": ["chat"]}

        self.server.state.handlers["/v1/compose/apply"] = apply_handler
        self.server.state.handlers["/v1/pipeline"] = lambda _req: (200, {"perceived": {}, "answers": {"route": {"answered_by": "decide", "label": "ops"}}, "receipt": {"stages": []}})
        root = _make_candidate(self.tmp)
        agent = await build(self._context())(AgentView(root=root))
        state = await agent.open({}, session_id="s1", seed=None)
        r1 = await agent.turn(Message("check"), state, session_id="s1", seed=None)
        r2 = await agent.turn(Message("check"), state, session_id="s1", seed=None)
        await agent.aclose()

        self.assertEqual(r1.outcome, "target_failed")
        self.assertEqual((r1.reason.category, r1.reason.code), ("basalt", "server.busy"))
        self.assertEqual(r2.outcome, "ok")
        self.assertEqual(r2.text, "ops")

    async def test_turn_infrastructure_and_schema_outcomes(self) -> None:
        root = _make_candidate(self.tmp, yaml_text=None)
        scenarios = [
            ("503", (503, {"error": {"type": "overloaded_error", "message": "serverBusy"}}), "target_failed", "basalt", "server.busy"),
            ("500", (500, {"error": {"type": "server_error", "message": "internal error"}}), "target_failed", "http", "server.error"),
            ("429", (429, {"error": {"type": "rate_limit_error", "message": "cloud 429 rate limit"}}), "target_failed", "cloud", "rate.limited"),
            ("metal_oom_507", (507, {"error": {"type": "server_error", "message": "OOM: requested 28000 MB, available 24000 MB."}}), "target_failed", "basalt", "metal.oom"),
            ("metal_oom_msg", (500, {"error": {"type": "server_error", "message": "Metal/MLX failure: command buffer failed"}}), "target_failed", "basalt", "metal.oom"),
            ("invalid_json", (200, "not-json"), "candidate_failed", "basalt", "schema.invalid"),
            ("missing_envelope", (200, {"unexpected": True}), "candidate_failed", "basalt", "schema.invalid"),
        ]
        agent = await build(self._context())(AgentView(root=root))
        state = await agent.open({}, session_id="s1", seed=None)
        for label, response, exp_outcome, exp_cat, exp_code in scenarios:
            with self.subTest(scenario=label):
                self.server.state.handlers["/v1/pipeline"] = lambda _req, r=response: r
                res = await agent.turn(Message("ping"), state, session_id="s1", seed=None)
                self.assertEqual(res.outcome, exp_outcome)
                self.assertEqual((res.reason.category, res.reason.code), (exp_cat, exp_code))
                self.assertIs(res.state, KEEP)

        self.server.state.handlers["/v1/pipeline"] = lambda _req: (200, {"system2": {"model": "chat", "text": "not valid json"}, "answers": {}, "perceived": {}, "receipt": {"stages": []}})
        bad_json_turn = await agent.turn(Message("ping", fields={"expect_json": True}), state, session_id="s1", seed=None)
        self.assertEqual(bad_json_turn.outcome, "candidate_failed")
        self.assertEqual((bad_json_turn.reason.category, bad_json_turn.reason.code), ("basalt", "schema.invalid"))
        await agent.aclose()

    async def test_timeout_and_connection_refused_are_target_failed(self) -> None:
        root = _make_candidate(self.tmp, yaml_text=None)

        def slow_handler(_req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            self.server.state.release_gate.wait(timeout=2.0)
            return 200, {"system2": {"model": "chat", "text": "late"}, "answers": {}, "perceived": {}, "receipt": {"stages": []}}

        self.server.state.handlers["/v1/pipeline"] = slow_handler
        agent = await build(self._context(BASALT_TIMEOUT_SECONDS="0.15"))(AgentView(root=root))
        state = await agent.open({}, session_id="s1", seed=None)
        timed_out = await agent.turn(Message("slow"), state, session_id="s1", seed=None)
        await agent.aclose()
        self.assertEqual(timed_out.outcome, "target_failed")
        self.assertEqual((timed_out.reason.category, timed_out.reason.code), ("transport", "timeout"))

        dead_port = _unused_port()
        dead_ctx = LaunchContext(env={"BASALT_URL": f"http://127.0.0.1:{dead_port}", "BASALT_TIMEOUT_SECONDS": "1"}, secrets={}, work_directory=self.tmp)
        dead_agent = await build(dead_ctx)(AgentView(root=root))
        dead_state = await dead_agent.open({}, session_id="s2", seed=None)
        refused = await dead_agent.turn(Message("hello"), dead_state, session_id="s2", seed=None)
        await dead_agent.aclose()
        self.assertEqual(refused.outcome, "target_failed")
        self.assertEqual((refused.reason.category, refused.reason.code), ("transport", "connection.refused"))

    async def test_mid_campaign_server_kill_fault_injection(self) -> None:
        self.server.state.handlers["/v1/pipeline"] = lambda _req: (
            200,
            {"perceived": {}, "answers": {}, "system2": {"model": "chat", "text": "before kill"}, "receipt": {"stages": []}},
        )
        root = _make_candidate(self.tmp, yaml_text=None)
        agent = await build(self._context())(AgentView(root=root))
        state = await agent.open({}, session_id="s-kill", seed=None)
        ok_turn = await agent.turn(Message("turn 1"), state, session_id="s-kill", seed=None)
        self.assertEqual(ok_turn.outcome, "ok")
        self.assertEqual(ok_turn.text, "before kill")
        self.server.close()
        killed_turn = await agent.turn(Message("turn 2"), ok_turn.state, session_id="s-kill", seed=None)
        await agent.aclose()
        self.assertEqual(killed_turn.outcome, "target_failed")
        self.assertEqual((killed_turn.reason.category, killed_turn.reason.code), ("transport", "connection.refused"))
        self.assertIs(killed_turn.state, KEEP)

    async def test_offline_conformance_makes_zero_http_calls(self) -> None:
        root = _make_candidate(self.tmp)
        agent = await build(self._context())(AgentView(root=root, seed_mode="none"))
        desc_errors = validate_description(agent.describe(), secrets=("sk-secret-value",))
        self.assertEqual(desc_errors, [])
        state = await agent.open({"conformance": True}, session_id="conf", seed=None)
        res = await agent.turn(Message("conformance"), state, session_id="conf", seed=None)
        await agent.close_session("conf")
        await agent.aclose()
        self.assertEqual(res.outcome, "ok")
        self.assertEqual(self.server.state.requests, [])

    async def test_config_validation_rejects_bad_settings(self) -> None:
        with self.assertRaises(TargetConfigurationError):
            build(LaunchContext(env={}, secrets={}, work_directory=self.tmp))
        with self.assertRaises(TargetConfigurationError):
            build(LaunchContext(env={"BASALT_URL": "ftp://127.0.0.1:8080"}, secrets={}, work_directory=self.tmp))
        with self.assertRaises(TargetConfigurationError):
            build(LaunchContext(env={"BASALT_URL": self.server.url, "BASALT_ENDPOINT": "/v1/bad"}, secrets={}, work_directory=self.tmp))
        with self.assertRaises(TargetConfigurationError):
            build(LaunchContext(env={"BASALT_URL": self.server.url, "BASALT_ENDPOINT": "/v1/pipelines/../../admin"}, secrets={}, work_directory=self.tmp))
        with self.assertRaises(TargetConfigurationError):
            build(LaunchContext(env={"BASALT_URL": self.server.url, "BASALT_ENDPOINT": "/v1/pipelines/ok?x=1"}, secrets={}, work_directory=self.tmp))
        with self.assertRaises(TargetConfigurationError):
            build(LaunchContext(env={"BASALT_URL": self.server.url, "BASALT_TIMEOUT_SECONDS": "0"}, secrets={}, work_directory=self.tmp))
        with self.assertRaises(TargetConfigurationError):
            build(LaunchContext(env={"BASALT_URL": self.server.url, "BASALT_TEMPERATURE": "nan"}, secrets={}, work_directory=self.tmp))
        factory = build(self._context(BASALT_COMPOSE_FILE="../escape.yaml"))
        root = _make_candidate(self.tmp)
        with self.assertRaises(TargetConfigurationError):
            await factory(AgentView(root=root))
        abs_glob_factory = build(self._context(BASALT_SKILL_PATHS="/etc/passwd"))
        with self.assertRaises(TargetConfigurationError):
            await abs_glob_factory(AgentView(root=root))
        rel_escape_factory = build(self._context(BASALT_SKILL_PATHS="../outside/*.md"))
        with self.assertRaises(TargetConfigurationError):
            await rel_escape_factory(AgentView(root=root))
        with self.assertRaises(TargetConfigurationError):
            build(self._context(BASALT_BUDGET_GB="0"))
        with self.assertRaises(TargetConfigurationError):
            build(self._context(BASALT_ASSUME_SIZE_GB="not-json"))
        with self.assertRaises(TargetConfigurationError):
            build(self._context(BASALT_ASSUME_SIZE_GB='{"coder": -1}'))

    async def test_pre_apply_dry_run_plan_refuses_without_calling_apply_and_passes_when_fitting(self) -> None:
        self.server.state.handlers["/v1/compose/plan"] = lambda req: (
            200,
            {"fits": False, "verdict": ["over budget"], "refusal": "28.0 GB > 16.0 GB", "unknown_sizes": []},
        )
        self.server.state.handlers["/v1/compose/apply"] = lambda _req: (200, {"kept": ["chat"]})
        root = _make_candidate(self.tmp)
        agent = await build(
            self._context(BASALT_BUDGET_GB="16", BASALT_ASSUME_SIZE_GB='{"coder": 4.0}')
        )(AgentView(root=root, seed_mode="exact"))
        desc = agent.describe()
        self.assertEqual(validate_description(desc, secrets=("sk-secret-value",)), [])
        self.assertEqual(desc["tier_measurement"], "planned")
        self.assertEqual(desc["budget_gb"], 16.0)
        self.assertTrue(desc["plan_dry_run"])

        state = await agent.open({}, session_id="p1", seed=42)
        refused = await agent.turn(Message("hello"), state, session_id="p1", seed=42)
        await agent.aclose()
        self.assertEqual(refused.outcome, "candidate_failed")
        self.assertEqual((refused.reason.category, refused.reason.code), ("basalt", "plan.refused"))
        self.assertEqual([r["path"] for r in self.server.state.requests], ["/v1/compose/plan"])
        self.assertEqual(self.server.state.requests[0]["body"]["budget_gb"], 16.0)
        self.assertEqual(self.server.state.requests[0]["body"]["assume_size_gb"], {"coder": 4.0})
        self.assertEqual(refused.events[0]["type"], "basalt.plan")
        self.assertTrue(refused.events[0]["planned"])

        self.server.state.requests.clear()
        self.server.state.handlers["/v1/compose/plan"] = lambda _req: (
            200,
            {"fits": True, "verdict": ["fits in 16.0 GB"], "refusal": None, "unknown_sizes": []},
        )
        self.server.state.handlers["/v1/pipeline"] = lambda _req: (
            200,
            {
                "perceived": {},
                "answers": {},
                "system2": {"model": "chat", "text": "ok"},
                "receipt": {
                    "stages": [{"stage": "answer", "model": "chat", "ms": 12, "tokens": 10, "route": 1, "rule": "pipeline.answer.routes[1]", "escalated": False}],
                    "answered_by": {},
                    "escalated": False,
                    "system2_calls": 1,
                    "ms": 12,
                },
            },
        )
        agent2 = await build(self._context(BASALT_BUDGET_GB="16"))(AgentView(root=root, seed_mode="exact"))
        s2 = await agent2.open({}, session_id="p2", seed=99)
        ok = await agent2.turn(Message("hello"), s2, session_id="p2", seed=99)
        await agent2.aclose()
        self.assertEqual(ok.outcome, "ok")
        self.assertEqual([r["path"] for r in self.server.state.requests], ["/v1/compose/plan", "/v1/compose/apply", "/v1/pipeline"])
        self.assertEqual(self.server.state.requests[2]["body"]["seed"], 99)


class ReceiptCreditTests(unittest.TestCase):
    def test_decide_escalation_and_wrong_label_map_to_decide_prompts_and_when(self) -> None:
        escalated = assign_receipt_credit(
            {
                "stages": [
                    {"stage": "decide", "model": "jev", "ms": 10, "tokens": 20, "escalated": True},
                    {"stage": "answer", "model": "gemma", "ms": 80, "tokens": 64, "route": 2, "rule": "pipelines.triage.answer.routes[2]", "escalated": False},
                ],
                "escalated": True,
                "system2_calls": 1,
            },
            answer_prompt_paths=("prompts/decide/triage.md", "skills/general.md"),
        )
        self.assertEqual(escalated.suspect_stage, "decide")
        self.assertIn("decide.escalated", escalated.reasons)
        self.assertIn("pipelines.triage.decide", escalated.suspect_paths)
        self.assertIn("pipelines.triage.answer.routes[2].when", escalated.suspect_paths)
        self.assertIn("prompts/decide/triage.md", escalated.suspect_paths)

        wrong_label = assign_receipt_credit(
            {
                "stages": [{"stage": "decide", "model": "jev", "ms": 9, "tokens": 18, "escalated": False}],
                "escalated": False,
                "system2_calls": 0,
            },
            answers={"intent": {"answered_by": "decide", "label": "billing"}},
            expected_labels={"intent": "support"},
        )
        self.assertEqual(wrong_label.suspect_stage, "decide")
        self.assertIn("decide.wrong_label", wrong_label.reasons)
        self.assertIn("pipeline.decide.questions.intent", wrong_label.suspect_paths)
        self.assertIn("pipeline.answer.routes[*].when", wrong_label.suspect_paths)

    def test_perceive_stage_maps_to_perceive_model_and_profile(self) -> None:
        credit = assign_receipt_credit(
            {
                "stages": [
                    {"stage": "perceive", "model": "vision-ocr", "ms": 40, "tokens": 0, "escalated": False},
                    {"stage": "answer", "model": "chat", "ms": 90, "tokens": 40, "escalated": False},
                ],
                "escalated": False,
                "system2_calls": 1,
            },
            perceive_paths=("profiles/ocr.yaml",),
        )
        self.assertEqual(credit.suspect_stage, "perceive")
        self.assertIn("pipeline.perceive", credit.suspect_paths)
        self.assertIn("pipeline.perceive.profile", credit.suspect_paths)
        self.assertIn("models.vision-ocr", credit.suspect_paths)
        self.assertIn("profiles/ocr.yaml", credit.suspect_paths)

    def test_answer_route_maps_to_rule_and_route_prompt(self) -> None:
        credit = assign_receipt_credit(
            {
                "stages": [
                    {"stage": "answer", "model": "coder", "ms": 110, "tokens": 90, "route": 1, "rule": "pipeline.answer.routes[1]", "escalated": False},
                ],
                "escalated": False,
                "system2_calls": 1,
            },
            route_prompt_map={"pipeline.answer.routes[1]": ("prompts/coder.md",)},
            answer_prompt_paths=("skills/SKILL.md",),
        )
        self.assertEqual(credit.suspect_stage, "answer")
        self.assertEqual(credit.rule, "pipeline.answer.routes[1]")
        self.assertEqual(credit.route, 1)
        self.assertIn("pipeline.answer.routes[1]", credit.suspect_paths)
        self.assertIn("pipeline.answer.routes[1].prompt", credit.suspect_paths)
        self.assertIn("prompts/coder.md", credit.suspect_paths)

    def test_editor_context_aggregates_fifty_failed_cases_with_high_stage_agreement(self) -> None:
        failed_cases: list[dict[str, Any]] = []
        expected_stages: list[str] = []
        for idx in range(50):
            bucket = idx % 3
            if bucket == 0:
                failed_cases.append(
                    {
                        "case_id": f"c-{idx}",
                        "receipt": {
                            "stages": [
                                {"stage": "decide", "model": "jev", "ms": 8, "tokens": 12, "escalated": True},
                                {"stage": "answer", "model": "chat", "ms": 50, "tokens": 30, "route": 0, "rule": "pipeline.answer.routes[0]"},
                            ],
                            "escalated": True,
                        },
                    }
                )
                expected_stages.append("decide")
            elif bucket == 1:
                failed_cases.append(
                    {
                        "case_id": f"c-{idx}",
                        "receipt": {"stages": [{"stage": "perceive", "model": "apple-vision", "ms": 22, "tokens": 0}], "escalated": False},
                    }
                )
                expected_stages.append("perceive")
            else:
                failed_cases.append(
                    {
                        "case_id": f"c-{idx}",
                        "receipt": {
                            "stages": [{"stage": "answer", "model": "coder", "ms": 75, "tokens": 50, "route": 1, "rule": "pipeline.answer.routes[1]"}],
                            "escalated": False,
                        },
                    }
                )
                expected_stages.append("answer")

        matches = sum(
            assign_receipt_credit(case["receipt"]).suspect_stage == expected
            for case, expected in zip(failed_cases, expected_stages)
        )
        self.assertGreaterEqual(matches / len(failed_cases), 0.8)
        self.assertEqual(matches, 50)

        ctx = build_editor_context(failed_cases, writable_paths=("skills/SKILL.md",), max_examples=5)
        self.assertEqual(ctx["failed_case_count"], 50)
        self.assertEqual(ctx["stage_counts"], {"answer": 16, "decide": 17, "perceive": 17})
        self.assertEqual(len(ctx["examples"]), 5)
        self.assertEqual(ctx["writable_paths_limitation"], WRITABLE_PATHS_LIMITATION)
        rendered = format_editor_context(ctx)
        self.assertIn("50 failed cases", rendered)
        self.assertIn("one campaign per stage", rendered)


class ConformanceAndHoldoutTests(unittest.IsolatedAsyncioTestCase):
    async def test_offline_conformance_runner_passes_for_pipeline_and_chat(self) -> None:
        seed_root = _ROOT / "seed"
        for endpoint in ("pipeline", "chat"):
            report = await run_offline_conformance(seed_root, endpoint=endpoint)
            self.assertEqual(report["kind"], "core-session-public/1")
            self.assertTrue(report["ok"], report)

    def test_launch_and_campaign_configs_enforce_separation(self) -> None:
        launch = json.loads((_ROOT / "launch.json").read_text(encoding="utf-8"))
        manifest = json.loads((_ROOT / "campaign.manifest.json").read_text(encoding="utf-8"))
        holdout_eval = json.loads((_ROOT / "evaluation.holdout.json").read_text(encoding="utf-8"))

        self.assertEqual(launch["conformance"], {"kind": "core-session-public/1"})
        self.assertEqual(launch["limits"]["max_concurrent_sessions"], 1)
        self.assertEqual(launch["identity"]["seed_mode"], "none")
        self.assertEqual(launch["env"]["BASALT_TEMPERATURE"], "0")
        target_url = launch["env"]["BASALT_URL"].rstrip("/")
        self.assertFalse(manifest["editor"]["base_url"].startswith(target_url))
        self.assertFalse(manifest["reflector"]["base_url"].startswith(target_url))
        self.assertEqual(manifest["corpus"]["path"], "splits/train.jsonl")
        self.assertEqual(holdout_eval["corpus"]["path"], "splits/holdout.jsonl")

    def test_holdout_separation_passes_and_catches_canary_leak(self) -> None:
        report = check_holdout_separation(
            _ROOT / "splits" / "train.jsonl",
            _ROOT / "splits" / "holdout.jsonl",
            (_ROOT / "seed", _ROOT / "campaign.manifest.json", _ROOT / "launch.json"),
        )
        self.assertTrue(report["ok"], report)
        self.assertGreaterEqual(report["canary_count"], 2)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            train = tmp_path / "train.jsonl"
            holdout = tmp_path / "holdout.jsonl"
            leaked_skill = tmp_path / "seed" / "skills" / "SKILL.md"
            leaked_skill.parent.mkdir(parents=True)
            train.write_text('{"id": "t1", "text": "ok"}\n', encoding="utf-8")
            holdout.write_text('{"id": "h1", "text": "secret", "canary": "CANARY_LEAK_TEST"}\n', encoding="utf-8")
            leaked_skill.write_text("Leaked CANARY_LEAK_TEST inside skill\n", encoding="utf-8")
            bad = check_holdout_separation(train, holdout, (tmp_path / "seed",))
            self.assertFalse(bad["ok"])
            self.assertEqual(len(bad["leaks"]), 1)

            leaked_skill.write_text("clean skill\n", encoding="utf-8")
            train.write_text('{"id": "h1", "text": "dup"}\n', encoding="utf-8")
            overlap = check_holdout_separation(train, holdout, (tmp_path / "seed",))
            self.assertFalse(overlap["ok"])
            self.assertEqual(overlap["overlap_ids"], ["h1"])

            train.write_text('{"case_id": " h1 ", "text": "dup-case-id"}\n', encoding="utf-8")
            case_id_overlap = check_holdout_separation(train, holdout, (tmp_path / "seed",))
            self.assertFalse(case_id_overlap["ok"])
            self.assertEqual(case_id_overlap["overlap_ids"], ["h1"])

            train.write_text('{"id": "t1", "text": "ok"}\n', encoding="utf-8")
            symlink_leak = tmp_path / "seed" / "skills" / "holdout_link.jsonl"
            symlink_leak.symlink_to(holdout)
            sym_report = check_holdout_separation(train, holdout, (tmp_path / "seed",))
            self.assertFalse(sym_report["ok"])
            self.assertEqual(len(sym_report["leaks"]), 1)
            self.assertEqual(sym_report["leaks"][0]["canary"], "<symlink-to-holdout>")


if __name__ == "__main__":
    unittest.main()
