from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
from typing import Any

try:
    from evolution.tree import Message, Usage
    from evolution_lab.target import (
        KEEP,
        AgentTurn,
        AgentView,
        JsonValue,
        LaunchContext,
        TargetConfigurationError,
        TurnAgent,
        TurnProvenance,
        TurnReason,
        component,
    )
except ImportError:
    OUTCOMES = frozenset({"ok", "candidate_failed", "target_failed"})
    _REASON_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

    class _Keep:
        _instance: _Keep | None = None

        def __new__(cls) -> _Keep:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
            return cls._instance

    KEEP = _Keep()
    JsonValue = Any
    TurnAgent = Any

    class TargetConfigurationError(Exception):
        pass

    @dataclass(frozen=True)
    class Usage:
        prompt: int | None = None
        completion: int | None = None
        cached: int | None = None
        total: int | None = None

        def __post_init__(self) -> None:
            for name in ("prompt", "completion", "cached", "total"):
                val = getattr(self, name)
                if val is not None and (not isinstance(val, int) or isinstance(val, bool) or val < 0):
                    raise ValueError(f"usage {name} must be a nonnegative integer or None")

    @dataclass(frozen=True)
    class Message:
        content: str
        fields: Mapping[str, Any] = ()

        def __post_init__(self) -> None:
            object.__setattr__(self, "fields", dict(self.fields))

    @dataclass(frozen=True)
    class AgentView:
        root: Path
        candidate_digest: str = ""
        dependency_digest: str = ""
        policy: Any = None
        seed_mode: str = "none"

    @dataclass(frozen=True)
    class LaunchContext:
        env: Mapping[str, str]
        secrets: Mapping[str, str]
        work_directory: Path

    @dataclass(frozen=True)
    class TurnReason:
        category: str
        code: str

        def __post_init__(self) -> None:
            if not _REASON_RE.match(self.category) or not _REASON_RE.match(self.code):
                raise ValueError("turn reason category and code must match [A-Za-z0-9._-]{1,64}")

        def to_payload(self) -> dict[str, str]:
            return {"category": self.category, "code": self.code}

    @dataclass(frozen=True)
    class TurnProvenance:
        used: Sequence[str]

        def __post_init__(self) -> None:
            object.__setattr__(self, "used", tuple(self.used))

        def to_payload(self) -> dict[str, list[str]]:
            return {"used": list(self.used)}

    @dataclass(frozen=True)
    class AgentTurn:
        outcome: str
        text: str
        events: tuple[Mapping[str, Any], ...] = ()
        state: Any = KEEP
        usage: Usage | None = None
        truncated: bool = False
        reason: TurnReason | None = None
        provenance: TurnProvenance | None = None

        def __post_init__(self) -> None:
            if self.outcome not in OUTCOMES:
                raise ValueError(f"unknown turn outcome: {self.outcome!r}")
            events = tuple(dict(event) for event in self.events)
            if any(not isinstance(event.get("type"), str) or not event["type"] for event in events):
                raise ValueError("every event needs a non-empty string type")
            object.__setattr__(self, "events", events)

    def component(rendered: bytes | str, sources: Sequence[str]) -> dict[str, Any]:
        data = rendered.encode("utf-8") if isinstance(rendered, str) else rendered
        return {"sha256": sha256(data).hexdigest(), "sources": list(sources)}

__all__ = [
    "KEEP",
    "AgentTurn",
    "AgentView",
    "JsonValue",
    "LaunchContext",
    "Message",
    "TargetConfigurationError",
    "TurnAgent",
    "TurnProvenance",
    "TurnReason",
    "Usage",
    "component",
]
