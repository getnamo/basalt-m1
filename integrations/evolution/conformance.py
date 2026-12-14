from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

if __package__:
    from ._contract_compat import AgentView, LaunchContext, Message, Usage
    from .basalt_target import build
else:
    from _contract_compat import AgentView, LaunchContext, Message, Usage
    from basalt_target import build

_DESCRIBE_KEY_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_CONFORMANCE_KIND = "core-session-public/1"
_SECRET_CANARY = "sk-basalt-conformance-secret-do-not-leak"


def validate_description(description: Mapping[str, Any], *, secrets: Sequence[str] = ()) -> list[str]:
    errors: list[str] = []
    if not isinstance(description, Mapping):
        return ["describe() must return a mapping"]
    if len(description) > 32:
        errors.append(f"describe() has {len(description)} keys (max 32)")
    for key, value in description.items():
        if not isinstance(key, str) or not _DESCRIBE_KEY_RE.match(key):
            errors.append(f"invalid describe key: {key!r}")
        if value is not None and not isinstance(value, (str, bool, int, float)):
            errors.append(f"describe[{key!r}] must be a flat scalar, got {type(value).__name__}")
        if isinstance(value, float) and not math.isfinite(value):
            errors.append(f"describe[{key!r}] float must be finite")
    try:
        canonical = json.dumps(dict(description), sort_keys=True, separators=(",", ":"), allow_nan=False)
    except ValueError as exc:
        errors.append(f"describe() is not canonical JSON: {exc}")
        return errors
    if len(canonical.encode("utf-8")) > 4096:
        errors.append("describe() exceeds 4096 bytes")
    for secret in secrets:
        if secret and secret in canonical:
            errors.append("describe() leaked a declared secret")
    return errors


def _extract_row_id(row: Mapping[str, Any]) -> str | None:
    for key in ("id", "case_id", "caseId"):
        val = row.get(key)
        if isinstance(val, str):
            stripped = val.strip()
            if stripped:
                return stripped
    return None


def check_holdout_separation(
    train_path: Path,
    holdout_path: Path,
    search_roots: Sequence[Path],
    *,
    extra_canaries: Sequence[str] = (),
) -> dict[str, Any]:
    train_rows = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    holdout_rows = [json.loads(line) for line in holdout_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    train_ids = {cid for row in train_rows if isinstance(row, Mapping) and (cid := _extract_row_id(row)) is not None}
    holdout_ids = {cid for row in holdout_rows if isinstance(row, Mapping) and (cid := _extract_row_id(row)) is not None}
    overlap_ids = sorted(train_ids & holdout_ids)
    canaries = {str(row["canary"]) for row in holdout_rows if isinstance(row, Mapping) and row.get("canary")}
    canaries.update(c for c in extra_canaries if c)
    leaks: list[dict[str, str]] = []
    files_to_scan: list[Path] = [train_path]
    for root in search_roots:
        if root.is_file() or root.is_symlink():
            files_to_scan.append(root)
        elif root.is_dir():
            files_to_scan.extend(p for p in sorted(root.rglob("*")) if p.is_file() or p.is_symlink())
    holdout_resolved = holdout_path.resolve()
    for path in files_to_scan:
        if path.is_symlink() and path.resolve() == holdout_resolved:
            leaks.append({"file": str(path), "canary": "<symlink-to-holdout>"})
            continue
        if path.resolve() == holdout_resolved:
            continue
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for canary in sorted(canaries):
            if canary in text:
                leaks.append({"file": str(path), "canary": canary})
    return {
        "ok": not overlap_ids and not leaks,
        "train_count": len(train_rows),
        "holdout_count": len(holdout_rows),
        "overlap_ids": overlap_ids,
        "canary_count": len(canaries),
        "leaks": leaks,
    }


async def run_offline_conformance(seed_root: Path, *, endpoint: str = "pipeline") -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    context = LaunchContext(
        env={
            "BASALT_URL": "http://127.0.0.1:9",
            "BASALT_ENDPOINT": endpoint,
            "BASALT_TEMPERATURE": "0",
            "BASALT_TIMEOUT_SECONDS": "1",
        },
        secrets={"BASALT_API_KEY": _SECRET_CANARY},
        work_directory=seed_root,
    )
    factory = build(context)
    agent = await factory(AgentView(root=seed_root, candidate_digest="offline-check", dependency_digest="none", seed_mode="none"))
    try:
        desc = agent.describe()
        desc_errors = validate_description(desc, secrets=(_SECRET_CANARY,))
        checks.append({"name": "describe_flat_no_secrets", "ok": not desc_errors, "errors": desc_errors})
        comps = agent.components()
        comp_ok = isinstance(comps, Mapping) and all(
            isinstance(v, Mapping) and isinstance(v.get("sha256"), str) and isinstance(v.get("sources"), list)
            for v in comps.values()
        )
        checks.append({"name": "components_digests", "ok": comp_ok})
        state = await agent.open({"conformance": True}, session_id="conf-1", seed=None)
        checks.append({"name": "open_conformance_session", "ok": isinstance(state, dict)})
        reply = await agent.turn(Message("conformance"), state, session_id="conf-1", seed=None)
        turn_ok = (
            reply.outcome == "ok"
            and bool(reply.text.strip())
            and bool(reply.events)
            and all(isinstance(e.get("type"), str) and e["type"] for e in reply.events)
            and isinstance(reply.usage, Usage)
        )
        checks.append({"name": "turn_offline_zero_http", "ok": turn_ok, "outcome": reply.outcome})
        unknown = await agent.turn(Message("conformance"), state, session_id="unknown-session", seed=None)
        checks.append({"name": "unknown_session_target_failed", "ok": unknown.outcome == "target_failed"})
        await agent.close_session("conf-1")
        await agent.close_session("conf-1")
        checks.append({"name": "close_session_idempotent", "ok": True})
    finally:
        await agent.aclose()
        await agent.aclose()
    checks.append({"name": "aclose_idempotent", "ok": True})
    return {
        "kind": _CONFORMANCE_KIND,
        "ok": all(c["ok"] for c in checks),
        "checks": checks,
    }


def main(argv: Sequence[str] | None = None) -> int:
    base = Path(__file__).resolve().parent
    seed_root = Path(argv[0]) if argv else base / "seed"
    report = asyncio.run(run_offline_conformance(seed_root))
    holdout_report = check_holdout_separation(
        base / "splits" / "train.jsonl",
        base / "splits" / "holdout.jsonl",
        (seed_root, base / "campaign.manifest.json", base / "launch.json"),
    )
    payload = {"conformance": report, "holdout_separation": holdout_report}
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if report["ok"] and holdout_report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
