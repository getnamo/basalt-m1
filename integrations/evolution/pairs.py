from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import stat
import sys
import uuid
from typing import Any

_VALID_OUTCOMES = frozenset({"ok", "candidate_failed", "target_failed"})
_PROTECTED_SPLITS = frozenset({"holdout", "anchor"})


class HoldoutLeakError(ValueError):
    pass


class JournalFormatError(ValueError):
    pass


@dataclass(frozen=True)
class JournalTurn:
    case_id: str
    candidate_id: str
    prompt: str
    response: str
    score: float
    outcome: str
    split: str | None = None


@dataclass(frozen=True)
class ADPOPair:
    prompt: str
    chosen: str
    rejected: str
    case_id: str
    chosen_score: float
    rejected_score: float
    winner_candidate_id: str
    loser_candidate_id: str

    def to_jsonl_record(self) -> dict[str, str]:
        return {
            "chosen": self.chosen,
            "prompt": self.prompt,
            "rejected": self.rejected,
        }


@dataclass(frozen=True)
class PairExtractionResult:
    pairs: tuple[ADPOPair, ...]
    skipped_target_failed: int
    skipped_empty_or_invalid: int
    skipped_duplicate: int
    cases_considered: int


def _nonempty_str(row: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    for key in keys:
        val = row.get(key)
        if isinstance(val, str):
            stripped = val.strip()
            if stripped:
                return stripped
    return None


def _opt_str(row: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    for key in keys:
        val = row.get(key)
        if isinstance(val, str):
            return val
    return None


def _finite_float(raw: Any) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    return val if math.isfinite(val) else None


def load_split_ids(path: Path) -> frozenset[str]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise JournalFormatError(f"split file is not a regular file: {path}")
    ids: set[str] = set()
    for line_no, raw in enumerate(resolved.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except ValueError as exc:
            raise JournalFormatError(f"{path}:{line_no}: invalid JSON") from exc
        if not isinstance(row, Mapping):
            raise JournalFormatError(f"{path}:{line_no}: expected JSON object")
        case_id = _nonempty_str(row, ("id", "case_id", "caseId"))
        if case_id is None:
            raise JournalFormatError(f"{path}:{line_no}: missing case id")
        ids.add(case_id)
    return frozenset(ids)


def parse_journal_jsonl(text: str, *, source_name: str = "journal.jsonl") -> list[JournalTurn]:
    turns: list[JournalTurn] = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except ValueError as exc:
            raise JournalFormatError(f"{source_name}:{line_no}: invalid JSON") from exc
        if not isinstance(row, Mapping):
            raise JournalFormatError(f"{source_name}:{line_no}: expected JSON object")
        case_id = _nonempty_str(row, ("case_id", "caseId"))
        if case_id is None:
            raise JournalFormatError(f"{source_name}:{line_no}: missing case_id")
        candidate_id = _nonempty_str(row, ("candidate_id", "candidateId"))
        if candidate_id is None:
            raise JournalFormatError(f"{source_name}:{line_no}: missing candidate_id")
        prompt = _opt_str(row, ("prompt", "input"))
        if prompt is None:
            raise JournalFormatError(f"{source_name}:{line_no}: missing prompt")
        response = _opt_str(row, ("response", "output", "text")) or ""
        outcome = _nonempty_str(row, ("outcome",))
        if outcome not in _VALID_OUTCOMES:
            raise JournalFormatError(f"{source_name}:{line_no}: invalid outcome {outcome!r}")
        score = _finite_float(row.get("score"))
        if score is None:
            raise JournalFormatError(f"{source_name}:{line_no}: missing or non-finite score")
        split = _nonempty_str(row, ("split",))
        turns.append(
            JournalTurn(
                case_id=case_id,
                candidate_id=candidate_id,
                prompt=prompt,
                response=response,
                score=score,
                outcome=outcome,
                split=split,
            )
        )
    if not turns:
        raise JournalFormatError(f"{source_name}: journal is empty")
    return turns


def load_journal(path: Path) -> list[JournalTurn]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise JournalFormatError(f"journal is not a regular file: {path}")
    return parse_journal_jsonl(resolved.read_text(encoding="utf-8"), source_name=resolved.name)


def _check_split_isolation(
    turn: JournalTurn,
    *,
    train_ids: frozenset[str] | None,
    holdout_ids: frozenset[str],
    anchor_ids: frozenset[str],
) -> None:
    case_id = turn.case_id.strip()
    if not case_id:
        raise HoldoutLeakError("refused empty case_id")
    if turn.split is not None and turn.split.strip().lower() in _PROTECTED_SPLITS:
        raise HoldoutLeakError(f"refused protected {turn.split!r} split case_id {case_id!r}")
    if case_id in holdout_ids:
        raise HoldoutLeakError(f"refused holdout case_id {case_id!r}")
    if case_id in anchor_ids:
        raise HoldoutLeakError(f"refused anchor case_id {case_id!r}")
    if train_ids is not None and case_id not in train_ids:
        raise HoldoutLeakError(f"case_id {case_id!r} is not in the train split")


def extract_pairs(
    turns: Iterable[JournalTurn],
    *,
    train_ids: frozenset[str] | None = None,
    holdout_ids: frozenset[str] = frozenset(),
    anchor_ids: frozenset[str] = frozenset(),
    min_score_gap: float = 0.0,
    max_pairs_per_case: int = 1,
    allow_candidate_failed_as_rejected: bool = True,
) -> PairExtractionResult:
    if not math.isfinite(min_score_gap) or min_score_gap < 0:
        raise ValueError("min_score_gap must be finite and non-negative")
    if max_pairs_per_case < 1:
        raise ValueError("max_pairs_per_case must be at least 1")
    norm_train_ids = frozenset(cid.strip() for cid in train_ids) if train_ids is not None else None
    norm_holdout_ids = frozenset(cid.strip() for cid in holdout_ids)
    norm_anchor_ids = frozenset(cid.strip() for cid in anchor_ids)
    turn_list = list(turns)
    for turn in turn_list:
        _check_split_isolation(
            turn,
            train_ids=norm_train_ids,
            holdout_ids=norm_holdout_ids,
            anchor_ids=norm_anchor_ids,
        )

    skipped_target_failed = 0
    skipped_empty_or_invalid = 0
    grouped: dict[str, list[JournalTurn]] = {}
    for turn in turn_list:
        if turn.outcome == "target_failed":
            skipped_target_failed += 1
            continue
        if (
            not math.isfinite(turn.score)
            or not turn.prompt.strip()
            or not turn.response.strip()
            or (turn.outcome == "candidate_failed" and not allow_candidate_failed_as_rejected)
        ):
            skipped_empty_or_invalid += 1
            continue
        grouped.setdefault(turn.case_id, []).append(turn)

    pairs: list[ADPOPair] = []
    seen: set[tuple[str, str, str]] = set()
    skipped_duplicate = 0
    for case_id in sorted(grouped):
        ordered = sorted(grouped[case_id], key=lambda t: (-t.score, t.candidate_id, t.response))
        winners = [t for t in ordered if t.outcome == "ok"]
        if not winners:
            continue
        losers = list(reversed(ordered))
        used_losers: set[int] = set()
        case_count = 0
        for winner in winners:
            if case_count >= max_pairs_per_case:
                break
            w_norm = winner.response.strip()
            for idx, loser in enumerate(losers):
                if idx in used_losers:
                    continue
                if winner.score <= loser.score or (winner.score - loser.score) <= min_score_gap:
                    continue
                if winner.response == loser.response or w_norm == loser.response.strip():
                    continue
                used_losers.add(idx)
                case_count += 1
                dedup_key = (winner.prompt.strip(), w_norm, loser.response.strip())
                if dedup_key in seen:
                    skipped_duplicate += 1
                else:
                    seen.add(dedup_key)
                    pairs.append(
                        ADPOPair(
                            prompt=winner.prompt,
                            chosen=winner.response,
                            rejected=loser.response,
                            case_id=winner.case_id,
                            chosen_score=winner.score,
                            rejected_score=loser.score,
                            winner_candidate_id=winner.candidate_id,
                            loser_candidate_id=loser.candidate_id,
                        )
                    )
                break
    return PairExtractionResult(
        pairs=tuple(pairs),
        skipped_target_failed=skipped_target_failed,
        skipped_empty_or_invalid=skipped_empty_or_invalid,
        skipped_duplicate=skipped_duplicate,
        cases_considered=len(grouped),
    )


def write_owner_only_bytes(data: bytes, path: Path) -> str:
    parent = path.parent
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    parent_stat = os.stat(parent)
    if not (parent_stat.st_mode & stat.S_ISVTX):
        os.chmod(parent, 0o700)
    tmp_path = parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp_path, flags, 0o600)
    try:
        view = memoryview(data)
        written = 0
        while written < len(view):
            written += os.write(fd, view[written:])
        os.fchmod(fd, 0o600)
        os.fsync(fd)
    except BaseException:
        os.close(fd)
        tmp_path.unlink(missing_ok=True)
        raise
    os.close(fd)
    try:
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return sha256(data).hexdigest()


def write_adpo_pairs_jsonl(pairs: Sequence[ADPOPair], output_path: Path) -> str:
    if not pairs:
        raise ValueError("cannot write empty ADPOPair list")
    lines: list[str] = []
    for pair in pairs:
        if not pair.prompt.strip() or not pair.chosen.strip() or not pair.rejected.strip():
            raise ValueError(f"empty prompt/chosen/rejected for case {pair.case_id!r}")
        if pair.chosen == pair.rejected or pair.chosen.strip() == pair.rejected.strip():
            raise ValueError(f"identical chosen and rejected for case {pair.case_id!r}")
        lines.append(json.dumps(pair.to_jsonl_record(), sort_keys=True, ensure_ascii=False))
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    return write_owner_only_bytes(payload, output_path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract train-only ADPOPair JSONL from an evolution campaign journal.")
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-split", type=Path, default=None)
    parser.add_argument("--holdout-split", type=Path, default=None)
    parser.add_argument("--anchor-split", type=Path, default=None)
    parser.add_argument("--min-score-gap", type=float, default=0.0)
    parser.add_argument("--max-pairs-per-case", type=int, default=1)
    args = parser.parse_args(argv)

    train_ids = load_split_ids(args.train_split) if args.train_split else None
    holdout_ids = load_split_ids(args.holdout_split) if args.holdout_split else frozenset()
    anchor_ids = load_split_ids(args.anchor_split) if args.anchor_split else frozenset()
    turns = load_journal(args.journal)
    result = extract_pairs(
        turns,
        train_ids=train_ids,
        holdout_ids=holdout_ids,
        anchor_ids=anchor_ids,
        min_score_gap=args.min_score_gap,
        max_pairs_per_case=args.max_pairs_per_case,
    )
    digest = write_adpo_pairs_jsonl(result.pairs, args.output)
    print(
        json.dumps(
            {
                "pairs": len(result.pairs),
                "skipped_target_failed": result.skipped_target_failed,
                "skipped_empty_or_invalid": result.skipped_empty_or_invalid,
                "skipped_duplicate": result.skipped_duplicate,
                "sha256": digest,
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
