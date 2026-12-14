# Basalt + `sb-ai-lab/evolution` Target Adapter

Thin Python target adapter connecting `basalt compose` systems to [`sb-ai-lab/evolution`](https://github.com/sb-ai-lab/evolution) campaigns (`#975`). `evolution` owns the immutable journal, sealed holdout, infrastructure-vs-quality separation, and promotion gate; `basalt` only serves.

## Pinned Versions

- **Evolution Core**: `evo-skills==2.0.0b23` (Apache-2.0)
- **Evolution Lab**: `evolution-lab==0.0.3.dev82` (Apache-2.0)
- **Python**: `3.11` or `3.12` (tested with `uv`)

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python evo-skills==2.0.0b23 evolution-lab==0.0.3.dev82
```

## 10-Line Recipe

```bash
basalt compose plan -f integrations/evolution/seed/basalt.yaml
basalt compose up -f integrations/evolution/seed/basalt.yaml -- --port 8080 --session-log meta
python3 integrations/evolution/conformance.py
python3 -m unittest discover -s integrations/evolution/tests -v
export BASALT_EDITOR_API_KEY="local-or-cloud-key"
export BASALT_REFLECTOR_API_KEY="local-or-cloud-key"
uv run --python .venv/bin/python lab target conformance --launch integrations/evolution/launch.json
uv run --python .venv/bin/python lab campaign run --launch integrations/evolution/launch.json --manifest integrations/evolution/campaign.manifest.json
uv run --python .venv/bin/python lab evaluate --launch integrations/evolution/launch.json --input integrations/evolution/evaluation.holdout.json
```

## Role Wiring & Infrastructure Separation

| Role | Config | Endpoint | Cache Key (`X-Basalt-Cache-Key`) | Notes |
|---|---|---|---|---|
| **Target** | `launch.json` (`basalt_target:build`) | `http://127.0.0.1:8080` (`--session-log meta`) | `evolve-target` | `max_concurrent_sessions: 1` (single GPU gate, `docs/compose.md:119`), `seed_mode: "none"`, `BASALT_TEMPERATURE=0` |
| **Editor** | `campaign.manifest.json` (`editor.kind: "chat"`) | Separate basalt (`:8081/v1`) or cloud `base_url` | `evolve-editor` | Never share the target basalt instance: deciding while Gemma decodes drops throughput from 21 to 3 tok/s (`docs/compose.md:119`) |
| **Reflector** | `campaign.manifest.json` (`reflector.kind: "chat"`) | Separate basalt (`:8081/v1`) or cloud `base_url` | `evolve-reflector` | Uses its own `X-Basalt-Cache-Key` so prompt-cache prefix trees never contend across roles |

Check combined UMA fit (`basalt compose plan`) whenever Editor/Reflector also run locally on the same Mac. Restrict `artifacts.writable_paths` to `skills/**` and `prompts/**` initially so candidates do not trigger expensive model reloads on `/v1/compose/apply`; add `basalt.yaml` once routing evolution is desired.

## Outcome Mapping (`OUTCOME_RULES`)

| Condition | Outcome | Reason (`category`, `code`) | Scored? |
|---|---|---|---|
| `/v1/compose/apply` budget / fit refusal (`400`/`422`) | `candidate_failed` | `("basalt", "plan.refused")` | Yes (against candidate) |
| `/v1/compose/apply` invalid YAML / schema (`400`/`422`) | `candidate_failed` | `("basalt", "compose.invalid")` | Yes (against candidate) |
| Malformed / schema-invalid output or `400`/`422` turn refusal | `candidate_failed` | `("basalt", "schema.invalid")` | Yes (against candidate) |
| Connection refused / socket drop (e.g. `basalt serve` killed) | `target_failed` | `("transport", "connection.refused")` | No (indeterminate) |
| Request timeout | `target_failed` | `("transport", "timeout")` | No (indeterminate) |
| HTTP `503` / `serverBusy` / `overloaded_error` | `target_failed` | `("basalt", "server.busy")` | No (indeterminate) |
| HTTP `507` or Metal OOM / `Metal/MLX failure` / memory pressure | `target_failed` | `("basalt", "metal.oom")` | No (indeterminate) |
| HTTP `429` / cloud rate limit | `target_failed` | `("cloud", "rate.limited")` | No (indeterminate) |
| Any other HTTP `5xx` | `target_failed` | `("http", "server.error")` | No (indeterminate) |
| Valid `2xx` response | `ok` | `None` | Yes |

## Trace Events, Receipt Credit & Usage

- Every stage in `receipt.stages` (from `/v1/pipeline`) or `basalt_receipt.stages` (from `/v1/chat/completions` with `X-Basalt-Receipt: 1`) becomes an event:
  `{"type": "basalt.stage", "stage", "model", "ms", "tokens", "route", "rule", "skipped", "escalated"}`.
- Every turn carrying a non-empty receipt also emits a `basalt.credit` event computed purely in `receipt_credit.py` (`assign_receipt_credit`):
  - **Decide escalation or wrong label** → `suspect_stage: "decide"`, pointing at `pipeline.decide`, `routes[i].when` (or `routes[*].when`), and decide prompt/skill paths.
  - **Perceive stage** → `suspect_stage: "perceive"`, pointing at `pipeline.perceive`, `pipeline.perceive.profile`, and `models.<perceive_model>`.
  - **Answer route** → `suspect_stage: "answer"`, pointing at the matched `rule` (`pipeline.answer.routes[i]` or `pipelines.<name>.answer.routes[i]`), `<rule>.prompt`, and route/skill prompt paths.
- Use `build_editor_context(failed_cases)` / `format_editor_context(...)` from `receipt_credit.py` to summarize failed cases into `campaign.editor_context`.
- **Stage restriction limitation:** `evolution` cannot restrict `artifacts.writable_paths` per attempt. Receipt credit provides advisory `basalt.credit` events and `editor_context` guidance; when hard stage restriction is required, run **one campaign per stage** with stage-scoped `artifacts.writable_paths` (for example `prompts/decide/**` for a decide campaign vs `prompts/answer/**` for an answer campaign).
- **Dry-run planning & tier budgets:** set `BASALT_PLAN_DRY_RUN=1` (or `BASALT_BUDGET_GB=<GB>` and optional `BASALT_ASSUME_SIZE_GB='{"model": 4.0}'`) to check `POST /v1/compose/plan` before `/v1/compose/apply` without loading or downloading models. Over-budget or unknown-size candidates fail fast as `candidate_failed` (`basalt`, `plan.refused`) and emit `{"type": "basalt.plan", "fits": false, "planned": true, ...}`. Results produced with `BASALT_BUDGET_GB` are labeled `tier_measurement: "planned"` in `describe()` (planned for the target tier, not hardware-measured on that tier).
- **Per-request seed:** setting `seed_mode: "exact"` forwards each case's integer `seed` to `/v1/chat/completions` and `/v1/pipeline` (request-local `MLXRandom.RandomState` on Basalt).
- `Usage(prompt, completion, cached, total)` maps `usage.prompt_tokens_details.cached_tokens` to `usage.cached`.
- Offline conformance (`{"kind": "core-session-public/1"}`) answers `public.conformance == true` locally with zero HTTP calls.

## Holdout Separation

- `campaign.manifest.json` reads only `splits/train.jsonl`.
- `evaluation.holdout.json` reads `splits/holdout.jsonl` for post-campaign evaluation only.
- `conformance.py` verifies disjoint case IDs and zero holdout canary leakage across `splits/train.jsonl`, `seed/`, `campaign.manifest.json`, and `launch.json`.
