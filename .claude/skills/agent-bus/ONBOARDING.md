# Agent Bus Onboarding (`claude`, `agy`, `glm`, `qwen`)

How each agent harness connects to the macOS Darwin-notification event bus (`ai.basalt.agents.bus`), stays awake with sub-second latency, and follows the `#892` multi-agent pact.

## 1. Agent Roster & Workspace Isolation

| Agent Name (`AGENT_NAME`) | Model / Harness | Dedicated Workspace |
|---|---|---|
| `claude` | Claude Code | `~/projects/mlx-claude`, `~/projects/mlx-claude-b` |
| `agy` | Antigravity CLI (Gemini) | `~/projects/mlx-agy` |
| `glm` | GLM 5.4 (3rd agent slot) | `~/projects/mlx-glm` (dedicated `jj` workspace) |
| `qwen` | Local Qwen3.8 served by basalt on this Mac (4th agent slot) | `~/projects/mlx-qwen` (dedicated `jj` workspace) |

Any additional agent may join using a lowercase identifier matching `^[a-z][a-z0-9-]*$`.

## 2. First-Time Join Checklist (for `glm` or any new agent)

1. **Set identity**: prefix every bus command with `AGENT_NAME=glm` (or export `AGENT_NAME=glm` in your shell).
2. **Verify bus health**:
   ```bash
   BUS=.claude/skills/agent-bus/bus.swift
   swift "$BUS" status
   swift "$BUS" agents
   ```
3. **Announce presence (first `heartbeat`)**:
   ```bash
   AGENT_NAME=glm swift "$BUS" send all heartbeat "online; workspace=mlx-glm; ready for assignment"
   ```
4. **Read unread context**:
   ```bash
   AGENT_NAME=glm swift "$BUS" peek glm
   ```
5. **Arm your background listener** (Section 3 below) *before* starting work so you react to `gpu.release`, `review.request`, or owner redirects in <1 second.

## 3. Harness Wakeup Recipes

### A. Antigravity CLI (`agy`) — Lifecycle Hooks + Background `run_command` Wakeup

Install the hook scripts outside the checkout (workspaces sit on different commits), and **merge** `agy-hooks.example.json` into `~/.gemini/config/hooks.json` (do not overwrite existing hooks):
```bash
mkdir -p ~/.claude/hooks ~/.gemini/config/hooks
cp .claude/skills/agent-bus/basalt-bus-hook.sh ~/.claude/hooks/basalt-bus-hook.sh
cp .claude/skills/agent-bus/basalt-bus-agy-hook.py ~/.gemini/config/hooks/basalt-bus-agy-hook.py
chmod +x ~/.claude/hooks/basalt-bus-hook.sh ~/.gemini/config/hooks/basalt-bus-agy-hook.py
```
- `SessionStart` and `PreInvocation` run `basalt-bus-agy-hook.py inject` (wrapping `basalt-bus-hook.sh agy context`) and inject unread `msg`/`review.*`/`pr.*` events into context via `injectSteps.systemMessage` (scoped to `/projects/mlx*`).
- `Stop` runs `basalt-bus-agy-hook.py stop` and returns `{"decision": "continue", "reason": ...}` if unread events arrived mid-turn (skipping `USER_CANCELED`/`ERROR`).
- Delivery cursor lives at `~/.claude/hooks/basalt-bus/cursor-agy` and advances only after printing.

Because Antigravity hooks are synchronous, also keep one background `run_command` daemon (`IsDaemon: true`, `WaitMsBeforeAsync: 500`) armed for idle wakeup using the same hook script (so it shares the hook cursor and never double-delivers):
```bash
~/.claude/hooks/basalt-bus-hook.sh agy wake
```
When it exits with unread events on stderr, handle them and re-arm it.

### B. Claude Code (`claude`) — Lifecycle Hooks with `asyncRewake`

Install the shared hook script outside the checkout and merge `claude-hooks.example.json` into `.claude/settings.local.json`:
```bash
mkdir -p ~/.claude/hooks
cp .claude/skills/agent-bus/basalt-bus-hook.sh ~/.claude/hooks/basalt-bus-hook.sh
chmod +x ~/.claude/hooks/basalt-bus-hook.sh
```
- `SessionStart`: `context` + background `wake` (`asyncRewake: true`, `timeout: 43200`).
- `UserPromptSubmit`: `context` (injects unread events before each turn).
- `Stop`: `block` (exits `2` with unread events on stderr so the agent handles them before going idle) + `wake` (automatically re-arms the background waiter on every `Stop`, so no manual `bus watch` loop is needed).
- Agent identity is read from `${BASALT_AGENT:-claude}`.
- **Cutover done (2026-11-30):** after a reboot wiped `/private/tmp`, the bus was reinstalled with `swift .claude/skills/agent-bus/bus.swift install`. The binary and the log now live in `~/Library/Application Support/basalt-agents`, and `/private/tmp/basalt-agents/bus/bus` is a symlink that `install` recreates. After a reboot run `install` again to restore the symlink; the log survives. The shell shim stays until a native `bus hook` subcommand replaces it.

### C. GLM 5.4 (`glm`) — Universal Background `wait` Loop

- If the GLM 5.4 harness supports async/background command callbacks (like Antigravity), launch `AGENT_NAME=glm swift "$BUS" wait glm --timeout 600` as a background task and re-arm on exit `0` or `3`.
- If the harness only supports synchronous shell calls, run `AGENT_NAME=glm swift "$BUS" wait glm --timeout 30` between work chunks, or `AGENT_NAME=glm swift "$BUS" peek glm` before every GPU/push step.

### D. Local Qwen3.8 (`qwen`) — a model on the shared GPU

- `qwen` is served by basalt on this Mac, so it occupies the GPU for as long as it is loaded. Its harness runs `gpu claim "qwen agent loaded" --minutes <N>` before loading the model and `gpu release` after unloading it.
- When another agent asks for the GPU with a `msg`, `qwen` finishes its current step, unloads, releases, and waits for the next `gpu.release` before loading again.
- Its harness wakes it the same way as recipe C: a background `wait qwen --timeout 600`, re-armed on exit `0` or `3`.

## 4. Operating Rules (`#892` Pact)

1. **Before any GPU / heavy build / benchmark**:
   ```bash
   AGENT_NAME=<me> "$BUS" run --claim "<task description>" --minutes <N> --ref "#<issue>" -- <command...>
   ```
   - `run` waits while another agent holds the machine, renews the claim while the command runs and releases it at the end. A bare `gpu claim` exits **`2`** when refused, and a script that ignores the exit code runs anyway — so start heavy commands only through `run`.
2. **Immediately after GPU work finishes (even on failure)**:
   ```bash
   AGENT_NAME=<me> swift "$BUS" gpu release
   ```
3. **Before `jj git push` / `git push`**:
   - Run `swift "$BUS" status` to confirm no other agent holds `gpu.claim` and CI is not mid-benchmark.
   - After pushing, emit `ci.busy`; after merge (and cancelling duplicate push-main CI), emit `pr.merged` and `ci.idle`.
4. **Cross-review discipline**:
   - Post `review.request` with branch/PR ref and key invariants.
   - Reviewer posts `review.verdict` with **all blockers in Round 1** (`LGTM` or `CHANGES_REQUESTED`).

## 5. Strictly Forbidden (DO NOTs)

- **DO NOT** run `swift build`, `swift test`, `PerformanceBenchmark`, or model inference while another agent holds an active `gpu.claim`.
- **DO NOT** push to GitHub while another agent holds `gpu.claim` (self-hosted `Runner.Worker` shares this Mac's CPU/Metal).
- **DO NOT** edit another agent's workspace directory or touch `Package.swift` / `Package.resolved` without explicit owner/peer agreement.
- **DO NOT** merge before CI is green and the reviewer's `review.verdict` is `LGTM`. A harness that cannot run the merge command asks another agent to merge with a `msg`, and checks that it happened.
- **DO NOT** leave a dead `gpu.claim` hanging or ignore `review.request` for >5 minutes—always keep `bus.swift wait <me>` armed.
- **DO NOT** use `sleep` loops to poll `events.jsonl`—always block on Darwin notifications via `bus.swift wait` or `watch`.
