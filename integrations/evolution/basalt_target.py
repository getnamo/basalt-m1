from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import http.client
import json
import math
from pathlib import Path
import re
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

if __package__:
    from ._contract_compat import (
        KEEP,
        AgentTurn,
        AgentView,
        JsonValue,
        LaunchContext,
        Message,
        TargetConfigurationError,
        TurnAgent,
        TurnProvenance,
        TurnReason,
        Usage,
        component,
    )
    from .receipt_credit import (
        WRITABLE_PATHS_LIMITATION,
        CreditAssignment,
        assign_receipt_credit,
        build_editor_context,
        format_editor_context,
    )
else:
    from _contract_compat import (
        KEEP,
        AgentTurn,
        AgentView,
        JsonValue,
        LaunchContext,
        Message,
        TargetConfigurationError,
        TurnAgent,
        TurnProvenance,
        TurnReason,
        Usage,
        component,
    )
    from receipt_credit import (
        WRITABLE_PATHS_LIMITATION,
        CreditAssignment,
        assign_receipt_credit,
        build_editor_context,
        format_editor_context,
    )


@dataclass(frozen=True)
class OutcomeRule:
    name: str
    phases: frozenset[str]
    statuses: frozenset[int]
    pattern: re.Pattern[str] | None
    outcome: str
    category: str
    code: str


_METAL_OOM_RE = re.compile(
    r"(metal.*(oom|out of memory|command buffer|insufficient)|out of memory|\boom\b:|metal/mlx failure|memory pressure|kiogpu)",
    re.IGNORECASE,
)
_BUDGET_REFUSAL_RE = re.compile(
    r"(does not fit|plan[._\s-]*refused|exceeds.*budget|working set|over[._\s-]*budget)",
    re.IGNORECASE,
)
_SERVER_BUSY_RE = re.compile(r"(server[_\s-]*busy|overloaded_error|every generation slot)", re.IGNORECASE)
_RATE_LIMIT_RE = re.compile(r"(rate[_\s-]*limit|too many requests|\b429\b)", re.IGNORECASE)

OUTCOME_RULES: tuple[OutcomeRule, ...] = (
    OutcomeRule("compose_budget_refused", frozenset({"apply", "plan"}), frozenset({400, 422}), _BUDGET_REFUSAL_RE, "candidate_failed", "basalt", "plan.refused"),
    OutcomeRule("metal_oom_status", frozenset({"apply", "plan", "turn"}), frozenset({507}), None, "target_failed", "basalt", "metal.oom"),
    OutcomeRule("metal_oom_message", frozenset({"apply", "plan", "turn"}), frozenset(), _METAL_OOM_RE, "target_failed", "basalt", "metal.oom"),
    OutcomeRule("compose_schema_invalid", frozenset({"apply", "plan"}), frozenset({400, 422}), None, "candidate_failed", "basalt", "compose.invalid"),
    OutcomeRule("turn_invalid_request", frozenset({"turn"}), frozenset({400, 422}), None, "candidate_failed", "basalt", "schema.invalid"),
    OutcomeRule("server_busy_503", frozenset({"apply", "plan", "turn"}), frozenset({503}), None, "target_failed", "basalt", "server.busy"),
    OutcomeRule("server_busy_message", frozenset({"apply", "plan", "turn"}), frozenset(), _SERVER_BUSY_RE, "target_failed", "basalt", "server.busy"),
    OutcomeRule("cloud_rate_limit_429", frozenset({"apply", "plan", "turn"}), frozenset({429}), None, "target_failed", "cloud", "rate.limited"),
    OutcomeRule("cloud_rate_limit_message", frozenset({"apply", "plan", "turn"}), frozenset(), _RATE_LIMIT_RE, "target_failed", "cloud", "rate.limited"),
    OutcomeRule("http_5xx", frozenset({"apply", "plan", "turn"}), frozenset(range(500, 600)), None, "target_failed", "http", "server.error"),
)

_PIPELINE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")

_DEFAULT_SKILL_GLOBS = ("skills/**/*.md", "prompts/**/*.md", "SKILL.md")
_CONFORMANCE_REPLY = "conformance ok"


@dataclass(frozen=True)
class BasaltConfig:
    base_url: str
    api_key: str | None
    endpoint_mode: str
    endpoint_path: str
    model: str
    cache_key: str | None
    timeout_seconds: float
    temperature: float
    max_tokens: int | None
    compose_file: str
    skill_globs: tuple[str, ...]
    expect_json: bool
    budget_gb: float | None = None
    assume_size_gb: Mapping[str, float] | None = None
    plan_dry_run: bool = False


def classify_http_outcome(
    phase: str,
    status: int,
    body_text: str,
    error_type: str = "",
    *,
    has_error_envelope: bool = False,
) -> tuple[str, TurnReason | None]:
    if 200 <= status < 300 and not has_error_envelope:
        return "ok", None
    haystack = f"{error_type} {body_text}".strip()
    for rule in OUTCOME_RULES:
        if phase not in rule.phases:
            continue
        if rule.statuses and status not in rule.statuses:
            continue
        if rule.pattern is not None and not rule.pattern.search(haystack):
            continue
        if not rule.statuses and rule.pattern is None:
            continue
        return rule.outcome, TurnReason(rule.category, rule.code)
    return "target_failed", TurnReason("http", f"status.{status}")


def classify_transport_error(exc: BaseException) -> tuple[str, TurnReason]:
    cause = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    if isinstance(exc, TimeoutError) or isinstance(cause, TimeoutError):
        return "target_failed", TurnReason("transport", "timeout")
    if isinstance(cause, (ConnectionRefusedError, ConnectionResetError, BrokenPipeError, http.client.RemoteDisconnected)):
        return "target_failed", TurnReason("transport", "connection.refused")
    return "target_failed", TurnReason("transport", "network.error")


def _nonneg_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _parse_endpoint(raw: str) -> tuple[str, str]:
    value = raw.strip()
    if value in ("", "pipeline", "/v1/pipeline"):
        return "pipeline", "/v1/pipeline"
    if value in ("chat", "/v1/chat/completions"):
        return "chat", "/v1/chat/completions"
    if value.startswith("/v1/pipelines/"):
        segment = value[len("/v1/pipelines/") :]
        if segment and segment not in (".", "..") and _PIPELINE_SEGMENT_RE.match(segment):
            return "pipeline", value
    raise TargetConfigurationError(f"unsupported BASALT_ENDPOINT: {raw!r}")


def _parse_config(context: LaunchContext) -> BasaltConfig:
    env = context.env
    raw_url = env.get("BASALT_URL", "").strip().rstrip("/")
    parsed = urllib.parse.urlsplit(raw_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise TargetConfigurationError("BASALT_URL must be a valid http:// or https:// URL")
    endpoint_mode, endpoint_path = _parse_endpoint(env.get("BASALT_ENDPOINT", "pipeline"))
    try:
        timeout = float(env.get("BASALT_TIMEOUT_SECONDS", "120"))
        temperature = float(env.get("BASALT_TEMPERATURE", "0"))
    except ValueError as exc:
        raise TargetConfigurationError("BASALT_TIMEOUT_SECONDS and BASALT_TEMPERATURE must be numbers") from exc
    if not math.isfinite(timeout) or timeout <= 0:
        raise TargetConfigurationError("BASALT_TIMEOUT_SECONDS must be a finite positive number")
    if not math.isfinite(temperature) or temperature < 0:
        raise TargetConfigurationError("BASALT_TEMPERATURE must be a finite non-negative number")
    raw_max_tokens = env.get("BASALT_MAX_TOKENS", "").strip()
    max_tokens: int | None = None
    if raw_max_tokens:
        try:
            max_tokens = int(raw_max_tokens)
        except ValueError as exc:
            raise TargetConfigurationError("BASALT_MAX_TOKENS must be an integer") from exc
        if max_tokens <= 0:
            raise TargetConfigurationError("BASALT_MAX_TOKENS must be positive")
    raw_globs = env.get("BASALT_SKILL_PATHS", "").strip()
    skill_globs = tuple(p.strip() for p in raw_globs.split(",") if p.strip()) if raw_globs else _DEFAULT_SKILL_GLOBS
    api_key = context.secrets.get("BASALT_API_KEY") or env.get("BASALT_API_KEY") or None
    budget_gb: float | None = None
    raw_budget = env.get("BASALT_BUDGET_GB", "").strip()
    if raw_budget:
        try:
            budget_gb = float(raw_budget)
        except ValueError as exc:
            raise TargetConfigurationError("BASALT_BUDGET_GB must be a positive finite number") from exc
        if not math.isfinite(budget_gb) or budget_gb <= 0:
            raise TargetConfigurationError("BASALT_BUDGET_GB must be a positive finite number")
    assume_size_gb: dict[str, float] | None = None
    raw_assume = env.get("BASALT_ASSUME_SIZE_GB", "").strip()
    if raw_assume:
        try:
            parsed_assume = json.loads(raw_assume)
        except ValueError as exc:
            raise TargetConfigurationError("BASALT_ASSUME_SIZE_GB must be a JSON object") from exc
        if not isinstance(parsed_assume, Mapping):
            raise TargetConfigurationError("BASALT_ASSUME_SIZE_GB must be a JSON object")
        assume_size_gb = {}
        for key, val in parsed_assume.items():
            if not isinstance(key, str) or isinstance(val, bool) or not isinstance(val, (int, float)):
                raise TargetConfigurationError("BASALT_ASSUME_SIZE_GB values must be positive finite numbers")
            size = float(val)
            if not math.isfinite(size) or size <= 0:
                raise TargetConfigurationError("BASALT_ASSUME_SIZE_GB values must be positive finite numbers")
            assume_size_gb[key] = size
    raw_plan = env.get("BASALT_PLAN_DRY_RUN", "").strip().lower()
    plan_dry_run = raw_plan in ("1", "true", "yes") or budget_gb is not None or assume_size_gb is not None
    return BasaltConfig(
        base_url=raw_url,
        api_key=api_key,
        endpoint_mode=endpoint_mode,
        endpoint_path=endpoint_path,
        model=env.get("BASALT_MODEL", "default").strip() or "default",
        cache_key=env.get("BASALT_CACHE_KEY", "").strip() or None,
        timeout_seconds=timeout,
        temperature=temperature,
        max_tokens=max_tokens,
        compose_file=env.get("BASALT_COMPOSE_FILE", "basalt.yaml").strip() or "basalt.yaml",
        skill_globs=skill_globs,
        expect_json=env.get("BASALT_EXPECT_JSON", "").strip().lower() in ("1", "true", "yes"),
        budget_gb=budget_gb,
        assume_size_gb=assume_size_gb,
        plan_dry_run=plan_dry_run,
    )


def _load_skills(root: Path, globs: Sequence[str]) -> tuple[str, tuple[str, ...]]:
    resolved_root = root.resolve()
    matched: dict[str, Path] = {}
    for pattern in globs:
        pat_path = Path(pattern)
        if pat_path.is_absolute() or ".." in pat_path.parts:
            raise ValueError(f"skill glob escapes candidate root: {pattern!r}")
        for path in sorted(resolved_root.glob(pattern)):
            if path.is_file():
                rel = path.resolve().relative_to(resolved_root).as_posix()
                matched.setdefault(rel, path)
    rel_paths = tuple(sorted(matched))
    sections = [matched[rel].read_text(encoding="utf-8").strip() for rel in rel_paths]
    return "\n\n".join(part for part in sections if part), rel_paths


def _extract_error_fields(body_text: str) -> tuple[bool, str, str]:
    try:
        parsed = json.loads(body_text)
    except ValueError:
        return False, "", body_text
    if isinstance(parsed, Mapping) and "error" in parsed:
        err = parsed["error"]
        if isinstance(err, Mapping):
            return True, str(err.get("type", "")), str(err.get("message", body_text))
        return True, "", str(err) if isinstance(err, str) else body_text
    return False, "", body_text


def _pipeline_name_from_path(endpoint_path: str) -> str:
    prefix = "/v1/pipelines/"
    if endpoint_path.startswith(prefix) and len(endpoint_path) > len(prefix):
        return endpoint_path[len(prefix) :].strip("/") or "default"
    return "default"


def _receipt_events(
    payload: Mapping[str, Any],
    *,
    pipeline_name: str = "default",
    expected_labels: Mapping[str, Any] | None = None,
    failure_stage_hint: str | None = None,
    skill_paths: Sequence[str] = (),
) -> tuple[dict[str, Any], ...]:
    receipt = payload.get("receipt") or payload.get("basalt_receipt")
    stages = receipt.get("stages") if isinstance(receipt, Mapping) else None
    if not isinstance(stages, list):
        return ()
    events: list[dict[str, Any]] = [
        {
            "type": "basalt.stage",
            "stage": s.get("stage"),
            "model": s.get("model"),
            "ms": s.get("ms"),
            "tokens": s.get("tokens"),
            "route": s.get("route"),
            "rule": s.get("rule"),
            "skipped": s.get("skipped"),
            "escalated": bool(s.get("escalated", False)),
        }
        for s in stages
        if isinstance(s, Mapping)
    ]
    if events:
        answers = payload.get("answers") if isinstance(payload.get("answers"), Mapping) else None
        credit = assign_receipt_credit(
            receipt,
            answers=answers,
            expected_labels=expected_labels,
            failure_stage_hint=failure_stage_hint,
            pipeline_name=pipeline_name,
            answer_prompt_paths=skill_paths,
        )
        events.append(credit.to_event())
    return tuple(events)


def _extract_usage(payload: Mapping[str, Any]) -> Usage | None:
    raw = payload.get("usage")
    if isinstance(raw, Mapping):
        prompt, completion = _nonneg_int(raw.get("prompt_tokens")), _nonneg_int(raw.get("completion_tokens"))
        total = _nonneg_int(raw.get("total_tokens"))
        details = raw.get("prompt_tokens_details")
        cached = _nonneg_int(details.get("cached_tokens")) if isinstance(details, Mapping) else None
        if total is None and prompt is not None and completion is not None:
            total = prompt + completion
        return Usage(prompt=prompt, completion=completion, cached=cached, total=total)
    receipt = payload.get("receipt")
    if isinstance(receipt, Mapping) and isinstance(receipt.get("stages"), list):
        tokens = sum(_nonneg_int(s.get("tokens")) or 0 for s in receipt["stages"] if isinstance(s, Mapping))
        return Usage(prompt=None, completion=tokens, cached=None, total=tokens)
    return None


def _extract_answer_text(endpoint_mode: str, payload: Mapping[str, Any]) -> str | None:
    if endpoint_mode == "chat":
        choices = payload.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
            msg = choices[0].get("message")
            return msg["content"] if isinstance(msg, Mapping) and isinstance(msg.get("content"), str) else None
        return None
    system2 = payload.get("system2")
    if isinstance(system2, Mapping) and isinstance(system2.get("text"), str):
        return system2["text"]
    answers = payload.get("answers")
    if isinstance(answers, Mapping) and answers:
        summary: dict[str, str] = {}
        for key, item in sorted(answers.items()):
            if not isinstance(item, Mapping):
                return None
            val = item.get("text") if isinstance(item.get("text"), str) else item.get("label")
            if not isinstance(val, str):
                return None
            summary[str(key)] = val
        return next(iter(summary.values())) if len(summary) == 1 else json.dumps(summary, sort_keys=True, ensure_ascii=False)
    return None


def _post_json_sync(url: str, payload: Mapping[str, Any], headers: Mapping[str, str], timeout: float) -> tuple[int, str]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    host = urllib.parse.urlsplit(url).hostname or ""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if host in ("127.0.0.1", "localhost", "::1") else urllib.request.build_opener()
    try:
        with opener.open(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        with exc:
            return exc.code, exc.read().decode("utf-8", errors="replace")


class BasaltTurnAgent:
    def __init__(
        self,
        config: BasaltConfig,
        *,
        system_prompt: str,
        skill_paths: tuple[str, ...],
        compose_yaml: str | None,
        compose_relpath: str | None,
        seed_mode: str,
    ) -> None:
        self._config = config
        self._system_prompt = system_prompt
        self._skill_paths = skill_paths
        self._compose_yaml = compose_yaml
        self._compose_relpath = compose_relpath
        self._seed_mode = seed_mode
        self._sessions: dict[str, bool] = {}
        self._apply_lock = asyncio.Lock()
        self._compose_applied = compose_yaml is None
        self._compose_failure: AgentTurn | None = None

    def describe(self) -> Mapping[str, Any]:
        return {
            "adapter": "basalt_target",
            "endpoint_mode": self._config.endpoint_mode,
            "endpoint_path": self._config.endpoint_path,
            "has_compose": self._compose_yaml is not None,
            "compose_sha256": sha256(self._compose_yaml.encode("utf-8")).hexdigest() if self._compose_yaml is not None else None,
            "skill_count": len(self._skill_paths),
            "skills_sha256": sha256(self._system_prompt.encode("utf-8")).hexdigest(),
            "temperature": self._config.temperature,
            "seed_mode": self._seed_mode,
            "budget_gb": self._config.budget_gb,
            "plan_dry_run": self._config.plan_dry_run,
            "tier_measurement": "planned" if self._config.budget_gb is not None else "measured",
        }

    def components(self) -> Mapping[str, Any]:
        out: dict[str, Any] = {}
        if self._skill_paths:
            out["skills"] = component(self._system_prompt, self._skill_paths)
        if self._compose_yaml is not None and self._compose_relpath is not None:
            out["compose"] = component(self._compose_yaml, (self._compose_relpath,))
        return out

    async def open(self, public: Mapping[str, Any], *, session_id: str, seed: int | None) -> JsonValue:
        self._sessions[session_id] = public.get("conformance") is True
        return {"messages": []} if self._config.endpoint_mode == "chat" else {"turns": 0}

    async def turn(self, message: Message, state: JsonValue | None, *, session_id: str, seed: int | None) -> AgentTurn:
        if session_id not in self._sessions:
            return AgentTurn("target_failed", "", reason=TurnReason("session", "unknown_session"))
        if self._sessions[session_id]:
            return AgentTurn(
                "ok",
                _CONFORMANCE_REPLY,
                events=({"type": "basalt.conformance", "offline": True},),
                state=state if state is not None else {},
                usage=Usage(prompt=0, completion=0, cached=0, total=0),
            )
        apply_failure = await self._ensure_compose_applied()
        if apply_failure is not None:
            return apply_failure
        try:
            status, body_text = await asyncio.to_thread(
                _post_json_sync,
                f"{self._config.base_url}{self._config.endpoint_path}",
                self._build_turn_payload(message, state, seed),
                self._headers(include_receipt=True),
                self._config.timeout_seconds,
            )
        except Exception as exc:
            outcome, reason = classify_transport_error(exc)
            return AgentTurn(outcome, "", state=KEEP, reason=reason)
        has_err, error_type, error_msg = _extract_error_fields(body_text)
        outcome, reason = classify_http_outcome("turn", status, error_msg, error_type, has_error_envelope=has_err)
        if outcome != "ok":
            return AgentTurn(outcome, "", state=KEEP, reason=reason)
        try:
            parsed = json.loads(body_text)
        except ValueError:
            return AgentTurn("candidate_failed", "", state=KEEP, reason=TurnReason("basalt", "schema.invalid"))
        text = _extract_answer_text(self._config.endpoint_mode, parsed) if isinstance(parsed, Mapping) else None
        if text is None:
            return AgentTurn("candidate_failed", "", state=KEEP, reason=TurnReason("basalt", "schema.invalid"))
        if self._config.expect_json or message.fields.get("expect_json") is True:
            try:
                json.loads(text)
            except ValueError:
                return AgentTurn("candidate_failed", text, state=KEEP, reason=TurnReason("basalt", "schema.invalid"))
        used = (*self._skill_paths, self._compose_relpath) if self._compose_relpath is not None else self._skill_paths
        raw_expected = message.fields.get("expected_labels")
        raw_hint = message.fields.get("failure_stage_hint")
        return AgentTurn(
            "ok",
            text,
            events=_receipt_events(
                parsed,
                pipeline_name=_pipeline_name_from_path(self._config.endpoint_path),
                expected_labels=raw_expected if isinstance(raw_expected, Mapping) else None,
                failure_stage_hint=raw_hint if isinstance(raw_hint, str) else None,
                skill_paths=self._skill_paths,
            ),
            state=self._next_state(state, message.content, text),
            usage=_extract_usage(parsed),
            provenance=TurnProvenance(used=used) if used else None,
        )

    async def close_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    async def aclose(self) -> None:
        self._sessions.clear()

    async def _dry_run_compose_plan(self) -> AgentTurn | None:
        payload: dict[str, Any] = {"yaml": self._compose_yaml}
        if self._config.budget_gb is not None:
            payload["budget_gb"] = self._config.budget_gb
        if self._config.assume_size_gb is not None:
            payload["assume_size_gb"] = dict(self._config.assume_size_gb)
        try:
            status, body_text = await asyncio.to_thread(
                _post_json_sync,
                f"{self._config.base_url}/v1/compose/plan",
                payload,
                self._headers(include_receipt=False),
                self._config.timeout_seconds,
            )
        except Exception as exc:
            outcome, reason = classify_transport_error(exc)
            return AgentTurn(outcome, "", state=KEEP, reason=reason)
        has_err, error_type, error_msg = _extract_error_fields(body_text)
        outcome, reason = classify_http_outcome("plan", status, error_msg, error_type, has_error_envelope=has_err)
        if outcome != "ok":
            failed = AgentTurn(outcome, "", state=KEEP, reason=reason)
            if outcome == "candidate_failed":
                self._compose_failure = failed
            return failed
        try:
            parsed = json.loads(body_text)
        except ValueError:
            failed = AgentTurn("candidate_failed", "", state=KEEP, reason=TurnReason("basalt", "compose.invalid"))
            self._compose_failure = failed
            return failed
        if not isinstance(parsed, Mapping) or parsed.get("fits") is not True:
            refusal = parsed.get("refusal") if isinstance(parsed, Mapping) else "compose plan refused"
            unknown = parsed.get("unknown_sizes") if isinstance(parsed, Mapping) and isinstance(parsed.get("unknown_sizes"), list) else []
            plan_event = {
                "type": "basalt.plan",
                "fits": False,
                "planned": True,
                "budget_gb": self._config.budget_gb,
                "refusal": refusal,
                "unknown_sizes": unknown,
            }
            failed = AgentTurn("candidate_failed", "", events=(plan_event,), state=KEEP, reason=TurnReason("basalt", "plan.refused"))
            self._compose_failure = failed
            return failed
        return None

    async def _ensure_compose_applied(self) -> AgentTurn | None:
        if self._compose_applied or self._compose_failure is not None:
            return self._compose_failure
        async with self._apply_lock:
            if self._compose_applied or self._compose_failure is not None:
                return self._compose_failure
            if self._config.plan_dry_run:
                plan_failure = await self._dry_run_compose_plan()
                if plan_failure is not None:
                    return plan_failure
            try:
                status, body_text = await asyncio.to_thread(
                    _post_json_sync,
                    f"{self._config.base_url}/v1/compose/apply",
                    {"yaml": self._compose_yaml},
                    self._headers(include_receipt=False),
                    self._config.timeout_seconds,
                )
            except Exception as exc:
                outcome, reason = classify_transport_error(exc)
                return AgentTurn(outcome, "", state=KEEP, reason=reason)
            has_err, error_type, error_msg = _extract_error_fields(body_text)
            outcome, reason = classify_http_outcome("apply", status, error_msg, error_type, has_error_envelope=has_err)
            if outcome == "ok":
                self._compose_applied = True
                return None
            failed = AgentTurn(outcome, "", state=KEEP, reason=reason)
            if outcome == "candidate_failed":
                self._compose_failure = failed
            return failed

    def _headers(self, *, include_receipt: bool) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if include_receipt and self._config.endpoint_mode == "chat":
            headers["X-Basalt-Receipt"] = "1"
        if self._config.cache_key:
            headers["X-Basalt-Cache-Key"] = self._config.cache_key
        if self._config.api_key:
            headers["Authorization"] = f"Bearer {self._config.api_key}"
        return headers

    def _build_turn_payload(self, message: Message, state: JsonValue | None, seed: int | None) -> dict[str, Any]:
        if self._config.endpoint_mode == "chat":
            messages: list[dict[str, str]] = [{"role": "system", "content": self._system_prompt}] if self._system_prompt else []
            if isinstance(state, Mapping) and isinstance(state.get("messages"), list):
                messages.extend(m for m in state["messages"] if isinstance(m, Mapping))
            messages.append({"role": "user", "content": message.content})
            payload: dict[str, Any] = {"model": self._config.model, "messages": messages, "temperature": self._config.temperature, "stream": False}
            if self._config.max_tokens is not None:
                payload["max_tokens"] = self._config.max_tokens
        else:
            payload = {"text": message.content}
            raw_task = message.fields.get("task")
            task_parts = [part for part in (self._system_prompt, raw_task if isinstance(raw_task, str) else "") if part]
            if task_parts:
                payload["task"] = "\n\n".join(task_parts)
            for key in ("questions", "attachments", "pages"):
                if key in message.fields:
                    payload[key] = message.fields[key]
            if "questions" not in payload and "task" not in payload:
                payload["task"] = "Answer the input concisely."
        if seed is not None:
            payload["seed"] = seed
        return payload

    def _next_state(self, state: JsonValue | None, user_text: str, assistant_text: str) -> JsonValue:
        if self._config.endpoint_mode == "chat":
            history = list(state.get("messages", [])) if isinstance(state, Mapping) and isinstance(state.get("messages"), list) else []
            history.extend(({"role": "user", "content": user_text}, {"role": "assistant", "content": assistant_text}))
            return {"messages": history}
        turns = state.get("turns", 0) if isinstance(state, Mapping) and isinstance(state.get("turns"), int) else 0
        return {"turns": turns + 1}


def build(context: LaunchContext) -> Callable[[AgentView], Awaitable[TurnAgent]]:
    config = _parse_config(context)

    async def factory(view: AgentView) -> TurnAgent:
        root = Path(view.root)
        if not root.is_dir():
            raise TargetConfigurationError(f"candidate root is not a directory: {root}")
        try:
            resolved_root = root.resolve()
            system_prompt, skill_paths = _load_skills(resolved_root, config.skill_globs)
            compose_path = (resolved_root / config.compose_file).resolve()
            compose_path.relative_to(resolved_root)
            compose_yaml = compose_path.read_text(encoding="utf-8") if compose_path.is_file() else None
            compose_relpath = compose_path.relative_to(resolved_root).as_posix() if compose_yaml is not None else None
        except (OSError, ValueError) as exc:
            raise TargetConfigurationError(f"failed to load candidate artifacts from {root}") from exc
        return BasaltTurnAgent(
            config,
            system_prompt=system_prompt,
            skill_paths=skill_paths,
            compose_yaml=compose_yaml,
            compose_relpath=compose_relpath,
            seed_mode=getattr(view, "seed_mode", "none"),
        )

    return factory
