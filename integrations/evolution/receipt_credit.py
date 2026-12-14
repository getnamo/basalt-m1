from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re
from typing import Any

_PIPELINE_PREFIX_RE = re.compile(r"^(pipeline|pipelines\.[^.\s]+)\.")

WRITABLE_PATHS_LIMITATION = (
    "evolution cannot restrict writable_paths per attempt; "
    "these suspect paths are advisory editor context, and hard stage restriction "
    "requires running one campaign per stage with stage-scoped artifacts.writable_paths."
)


@dataclass(frozen=True)
class CreditAssignment:
    suspect_stage: str
    reasons: tuple[str, ...]
    suspect_paths: tuple[str, ...]
    rule: str | None = None
    route: int | None = None
    model: str | None = None

    def to_event(self) -> dict[str, Any]:
        return {
            "type": "basalt.credit",
            "suspect_stage": self.suspect_stage,
            "reasons": list(self.reasons),
            "suspect_paths": list(self.suspect_paths),
            "rule": self.rule,
            "route": self.route,
            "model": self.model,
        }


def _dedupe(items: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def _pipeline_prefix(pipeline_name: str, rule: str | None) -> str:
    if isinstance(rule, str):
        match = _PIPELINE_PREFIX_RE.match(rule)
        if match:
            return match.group(1)
    cleaned = pipeline_name.strip()
    if not cleaned or cleaned == "default":
        return "pipeline"
    return f"pipelines.{cleaned}"


def _wrong_decide_questions(
    answers: Mapping[str, Any] | None,
    expected_labels: Mapping[str, Any] | None,
) -> tuple[str, ...]:
    if not isinstance(answers, Mapping) or not isinstance(expected_labels, Mapping):
        return ()
    mismatched: list[str] = []
    for qid, expected in sorted(expected_labels.items()):
        if expected is None:
            continue
        ans = answers.get(qid)
        actual = ans.get("label") if isinstance(ans, Mapping) else None
        if not isinstance(actual, str) or actual.strip().lower() != str(expected).strip().lower():
            mismatched.append(str(qid))
    return tuple(mismatched)


def _lookup_route_prompts(
    route_prompt_map: Mapping[Any, Any] | None,
    *,
    rule: str | None,
    route: int | None,
    model: str | None,
) -> list[str]:
    if not isinstance(route_prompt_map, Mapping):
        return []
    found: list[str] = []
    keys: list[Any] = [k for k in (rule, route, str(route) if route is not None else None, model) if k is not None]
    for key in keys:
        if key not in route_prompt_map:
            continue
        val = route_prompt_map[key]
        if isinstance(val, str):
            found.append(val)
        elif isinstance(val, Sequence):
            found.extend(str(item) for item in val if isinstance(item, str) and item)
    return found


def _filter_by_hint(paths: Sequence[str] | None, keyword: str) -> list[str]:
    if not paths:
        return []
    return [p for p in paths if keyword in p.lower()]


def _decide_paths(
    prefix: str,
    rule_path: str | None,
    decide_prompt_paths: Sequence[str] | None,
    answer_prompt_paths: Sequence[str] | None,
    wrong_questions: Sequence[str],
) -> tuple[str, ...]:
    paths: list[str] = [f"{prefix}.decide"]
    for qid in wrong_questions:
        paths.append(f"{prefix}.decide.questions.{qid}")
    paths.append(f"{rule_path}.when" if rule_path else f"{prefix}.answer.routes[*].when")
    if decide_prompt_paths:
        paths.extend(decide_prompt_paths)
    else:
        matched = _filter_by_hint(answer_prompt_paths, "decide")
        paths.extend(matched if matched else ("prompts/decide/**", "skills/decide/**"))
    if rule_path:
        paths.append(rule_path)
    return _dedupe(paths)


def _perceive_paths(
    prefix: str,
    perceive_model: str | None,
    perceive_paths: Sequence[str] | None,
) -> tuple[str, ...]:
    paths: list[str] = [f"{prefix}.perceive", f"{prefix}.perceive.profile"]
    if perceive_model:
        paths.append(f"models.{perceive_model}")
    if perceive_paths:
        paths.extend(perceive_paths)
    return _dedupe(paths)


def _answer_paths(
    prefix: str,
    rule_path: str | None,
    route: int | None,
    answer_model: str | None,
    route_prompt_map: Mapping[Any, Any] | None,
    answer_prompt_paths: Sequence[str] | None,
    perceive_model: str | None,
) -> tuple[str, ...]:
    paths: list[str] = []
    if rule_path:
        paths.extend((rule_path, f"{rule_path}.prompt"))
    else:
        paths.extend((f"{prefix}.answer", f"{prefix}.answer.prompt"))
    paths.extend(_lookup_route_prompts(route_prompt_map, rule=rule_path, route=route, model=answer_model))
    if answer_prompt_paths:
        paths.extend(answer_prompt_paths)
    else:
        paths.extend(("prompts/**", "skills/**"))
    if perceive_model:
        paths.extend((f"{prefix}.perceive", f"models.{perceive_model}"))
    return _dedupe(paths)


def assign_receipt_credit(
    receipt: Mapping[str, Any] | None,
    *,
    answers: Mapping[str, Any] | None = None,
    expected_labels: Mapping[str, Any] | None = None,
    failure_stage_hint: str | None = None,
    pipeline_name: str = "default",
    route_prompt_map: Mapping[Any, Any] | None = None,
    decide_prompt_paths: Sequence[str] | None = None,
    perceive_paths: Sequence[str] | None = None,
    answer_prompt_paths: Sequence[str] | None = None,
) -> CreditAssignment:
    if not isinstance(receipt, Mapping):
        fallback = _dedupe(("basalt.yaml", *(answer_prompt_paths or ("skills/**", "prompts/**"))))
        return CreditAssignment("unknown", ("receipt.missing",), fallback)
    raw_stages = receipt.get("stages")
    stages = [s for s in raw_stages if isinstance(s, Mapping)] if isinstance(raw_stages, list) else []
    perceive_stages = [s for s in stages if s.get("stage") == "perceive"]
    decide_stages = [s for s in stages if s.get("stage") == "decide"]
    answer_stages = [s for s in stages if s.get("stage") == "answer"]

    last_answer = answer_stages[-1] if answer_stages else None
    last_decide = decide_stages[-1] if decide_stages else None
    last_perceive = perceive_stages[-1] if perceive_stages else None

    route = last_answer.get("route") if isinstance(last_answer, Mapping) and isinstance(last_answer.get("route"), int) and not isinstance(last_answer.get("route"), bool) else None
    raw_rule = last_answer.get("rule") if isinstance(last_answer, Mapping) and isinstance(last_answer.get("rule"), str) and last_answer.get("rule") else None
    prefix = _pipeline_prefix(pipeline_name, raw_rule)
    rule_path = raw_rule or (f"{prefix}.answer.routes[{route}]" if route is not None else None)

    wrong_questions = _wrong_decide_questions(answers, expected_labels)
    decide_escalated = bool(receipt.get("escalated")) or any(bool(s.get("escalated")) for s in decide_stages)
    decide_skipped = any(bool(s.get("skipped")) for s in decide_stages)
    perceive_escalated = any(bool(s.get("escalated")) or bool(s.get("skipped")) for s in perceive_stages)
    hint = failure_stage_hint.strip().lower() if isinstance(failure_stage_hint, str) else ""

    perceive_model = str(last_perceive["model"]) if last_perceive and isinstance(last_perceive.get("model"), str) else None
    decide_model = str(last_decide["model"]) if last_decide and isinstance(last_decide.get("model"), str) else None
    answer_model = str(last_answer["model"]) if last_answer and isinstance(last_answer.get("model"), str) else None

    if hint == "perceive" and perceive_stages:
        return CreditAssignment(
            "perceive",
            ("perceive.hint",),
            _perceive_paths(prefix, perceive_model, perceive_paths),
            rule=rule_path,
            route=route,
            model=perceive_model,
        )

    if hint == "decide" or wrong_questions or decide_escalated or decide_skipped:
        reasons: list[str] = []
        if wrong_questions:
            reasons.append("decide.wrong_label")
        if decide_escalated:
            reasons.append("decide.escalated")
        if decide_skipped:
            reasons.append("decide.skipped")
        if hint == "decide" and not reasons:
            reasons.append("decide.hint")
        return CreditAssignment(
            "decide",
            tuple(reasons),
            _decide_paths(prefix, rule_path, decide_prompt_paths, answer_prompt_paths, wrong_questions),
            rule=rule_path,
            route=route,
            model=decide_model,
        )

    if perceive_stages and (perceive_escalated or last_answer is None or (rule_path is None and route is None)):
        reasons = ["perceive.escalated"] if perceive_escalated else ["perceive.stage_present"]
        return CreditAssignment(
            "perceive",
            tuple(reasons),
            _perceive_paths(prefix, perceive_model, perceive_paths),
            rule=rule_path,
            route=route,
            model=perceive_model,
        )

    if last_answer is not None:
        reasons = ["answer.route_matched"] if (rule_path is not None or route is not None) else ["answer.direct"]
        return CreditAssignment(
            "answer",
            tuple(reasons),
            _answer_paths(prefix, rule_path, route, answer_model, route_prompt_map, answer_prompt_paths, perceive_model),
            rule=rule_path,
            route=route,
            model=answer_model,
        )

    fallback = _dedupe(("basalt.yaml", *(answer_prompt_paths or ("skills/**", "prompts/**"))))
    return CreditAssignment("unknown", ("receipt.empty_stages",), fallback)


def build_editor_context(
    failed_cases: Sequence[Mapping[str, Any]],
    *,
    writable_paths: Sequence[str] | None = None,
    route_prompt_map: Mapping[Any, Any] | None = None,
    max_examples: int = 8,
) -> dict[str, Any]:
    stage_counts: Counter[str] = Counter()
    path_counts: Counter[str] = Counter()
    rule_counts: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []

    for idx, case in enumerate(failed_cases):
        receipt = case.get("receipt") or case.get("basalt_receipt")
        credit = assign_receipt_credit(
            receipt if isinstance(receipt, Mapping) else None,
            answers=case.get("answers") if isinstance(case.get("answers"), Mapping) else None,
            expected_labels=case.get("expected_labels") if isinstance(case.get("expected_labels"), Mapping) else None,
            failure_stage_hint=case.get("failure_stage_hint") if isinstance(case.get("failure_stage_hint"), str) else None,
            pipeline_name=str(case.get("pipeline_name", "default")),
            route_prompt_map=route_prompt_map,
            answer_prompt_paths=writable_paths,
        )
        stage_counts[credit.suspect_stage] += 1
        for path in credit.suspect_paths:
            path_counts[path] += 1
        if credit.rule:
            rule_counts[credit.rule] += 1
        if len(examples) < max(0, max_examples):
            examples.append(
                {
                    "case_id": str(case.get("case_id", f"case-{idx}")),
                    "suspect_stage": credit.suspect_stage,
                    "reasons": list(credit.reasons),
                    "suspect_paths": list(credit.suspect_paths),
                    "rule": credit.rule,
                    "model": credit.model,
                }
            )

    ranked_paths = [
        {"path": path, "count": count}
        for path, count in sorted(path_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    ranked_rules = [
        {"rule": rule, "count": count}
        for rule, count in sorted(rule_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return {
        "failed_case_count": len(failed_cases),
        "stage_counts": dict(sorted(stage_counts.items())),
        "suspect_paths": ranked_paths,
        "suspect_rules": ranked_rules,
        "examples": examples,
        "writable_paths_limitation": WRITABLE_PATHS_LIMITATION,
    }


def format_editor_context(context: Mapping[str, Any]) -> str:
    lines = [
        f"Receipt credit summary ({context.get('failed_case_count', 0)} failed cases):",
        f"Suspect stages: {context.get('stage_counts', {})}",
    ]
    top_paths = context.get("suspect_paths") or []
    if top_paths:
        formatted = ", ".join(f"{item['path']} ({item['count']})" for item in top_paths[:10])
        lines.append(f"Top suspect paths: {formatted}")
    top_rules = context.get("suspect_rules") or []
    if top_rules:
        formatted_rules = ", ".join(f"{item['rule']} ({item['count']})" for item in top_rules[:6])
        lines.append(f"Top suspect rules: {formatted_rules}")
    note = context.get("writable_paths_limitation")
    if note:
        lines.append(f"Note: {note}")
    return "\n".join(lines)
