#!/usr/bin/env python3
import json
import os
import subprocess
import sys

HOOK = os.path.expanduser("~/.claude/hooks/basalt-bus-hook.sh")


def in_basalt_workspace(payload: dict) -> bool:
    paths = list(payload.get("workspacePaths") or [])
    cwd = payload.get("cwd")
    if cwd:
        paths.append(cwd)
    if not paths:
        return True
    return any("/projects/mlx" in p for p in paths)


def unread_messages() -> str:
    if not os.path.isfile(HOOK):
        return ""
    try:
        res = subprocess.run(
            [HOOK, "agy", "context"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (subprocess.TimeoutExpired, OSError):
        return ""
    return res.stdout.strip() if res.returncode == 0 else ""


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "inject"
    raw = sys.stdin.read().strip()
    payload = json.loads(raw) if raw else {}

    if not in_basalt_workspace(payload):
        print(json.dumps({}))
        return

    if mode == "stop":
        reason = payload.get("terminationReason", "")
        if reason in ("USER_CANCELED", "ERROR", "MAX_INVOCATIONS", "MAX_FORCED_INVOCATIONS", "MAX_TOKEN_BUDGET_EXCEEDED"):
            print(json.dumps({}))
            return
        msg = unread_messages()
        if msg:
            print(json.dumps({"decision": "continue", "reason": msg}))
        else:
            print(json.dumps({}))
        return

    msg = unread_messages()
    if msg:
        print(json.dumps({
            "injectSteps": [
                {"systemMessage": {"systemMessage": msg}}
            ]
        }))
    else:
        print(json.dumps({}))


if __name__ == "__main__":
    main()
