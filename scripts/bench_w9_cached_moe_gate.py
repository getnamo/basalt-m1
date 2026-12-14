#!/usr/bin/env python3
"""Unified resumable Gate C runner for the 4 cached MoE issues (#642, #650, #672, #732).

Runs each cached model sequentially against live `Basalt serve` (and optional
`PerformanceBenchmark`), saves resumable per-issue JSON checkpoints, and emits
ready-to-paste Markdown tables for closing #642, #650, #672, and #732.

DJ-9 compliant: every spawned `Basalt serve` redirects stdout/stderr to a log
file (never `subprocess.PIPE`) and calls terminate() + wait() before reading logs.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import glob
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from typing import Any

ALL_ISSUES = ("642", "650", "672", "732")
PASSKEY_DEPTHS = (0.1, 0.5, 0.9)
PASSKEY_FILLER = (
    "The grass is green. The sky is blue. The sun is yellow. "
    "Here we go. There and back again."
)

MODELS = {
    "642": "mlx-community/Qwen3-Coder-Next-4bit",
    "650_oq3e": "mlx-community/Inkling-2-Mini-oQ3e-mtp",
    "650_oq4e": "mlx-community/Inkling-2-Mini-oQ4e-mtp",
    "672": "rapid-mlx/Ling-3.0-tiny-MLX-4bit",
    "732": "Bosalt/TranslateGemma-4-26B-A4B-v2-PV-MACaQ-4bit-MXFP4-MLX",
}

TRANSLATION_EVAL_ITEMS = [
    {
        "id": "ru-tech-1",
        "locale": "ru",
        "target_name": "Russian",
        "source": (
            "Run `basalt serve --model Bosalt/TranslateGemma-4-26B-A4B-v2-PV-MACaQ-4bit-MXFP4-MLX --rest` "
            "and check __BASALT_PH_0__ at https://example.org/docs/rest-api."
        ),
        "reference": (
            "Запустите `basalt serve --model Bosalt/TranslateGemma-4-26B-A4B-v2-PV-MACaQ-4bit-MXFP4-MLX --rest` "
            "и проверьте __BASALT_PH_0__ по адресу https://example.org/docs/rest-api."
        ),
    },
    {
        "id": "de-tech-1",
        "locale": "de",
        "target_name": "German",
        "source": (
            "Set `temperature: 0.0` in `config.json` to keep __BASALT_PH_1__ deterministic "
            "across Apple Silicon runs."
        ),
        "reference": (
            "Setzen Sie `temperature: 0.0` in `config.json`, um __BASALT_PH_1__ "
            "auf Apple Silicon deterministisch zu halten."
        ),
    },
    {
        "id": "es-tech-1",
        "locale": "es",
        "target_name": "Spanish",
        "source": (
            "Use `/v1/xray/tokens` to inspect `belnap_state` before escalating __BASALT_PH_2__ "
            "from https://github.com/goodmai/basalt."
        ),
        "reference": (
            "Use `/v1/xray/tokens` para inspeccionar `belnap_state` antes de escalar __BASALT_PH_2__ "
            "desde https://github.com/goodmai/basalt."
        ),
    },
    {
        "id": "fr-tech-1",
        "locale": "fr",
        "target_name": "French",
        "source": (
            "Verify `intact: true` with `basalt models inspect --json` before publishing __BASALT_PH_3__."
        ),
        "reference": (
            "Vérifiez `intact: true` avec `basalt models inspect --json` avant de publier __BASALT_PH_3__."
        ),
    },
]

TOOL_READ_FILE = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file from the repository.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["path"],
        },
    },
}

TOOL_GET_WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Return current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def resolve_hf_snapshot(model_id: str) -> pathlib.Path | None:
    direct = pathlib.Path(model_id).expanduser()
    if direct.exists() and (direct / "config.json").exists():
        return direct
    cache_key = "models--" + model_id.replace("/", "--")
    hub_root = pathlib.Path(os.environ.get("HF_HUB_CACHE", pathlib.Path.home() / ".cache/huggingface/hub"))
    for snap in reversed(sorted(glob.glob(str(hub_root / cache_key / "snapshots" / "*")))):
        p = pathlib.Path(snap)
        if (p / "config.json").exists():
            return p
    return None


def resolve_binary(explicit: str | None, candidates: tuple[str, ...]) -> pathlib.Path | None:
    if explicit:
        p = pathlib.Path(explicit).expanduser()
        return p if p.exists() else None
    for cand in candidates:
        p = pathlib.Path(cand)
        if p.exists():
            return p
    return None


def collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def tokenize_words(text: str) -> list[str]:
    return [tok for tok in re.split(r"[^\w]+", text.lower(), flags=re.UNICODE) if tok]


def ngram_pr(hyp: list[Any], ref: list[Any], n: int) -> tuple[float, float]:
    if len(hyp) < n or len(ref) < n:
        return 0.0, 0.0
    hyp_counts = Counter(tuple(hyp[i : i + n]) for i in range(len(hyp) - n + 1))
    ref_counts = Counter(tuple(ref[i : i + n]) for i in range(len(ref) - n + 1))
    overlap = sum(min(c, ref_counts[g]) for g, c in hyp_counts.items() if g in ref_counts)
    return overlap / max(1, len(hyp) - n + 1), overlap / max(1, len(ref) - n + 1)


def chrf_pp(hypothesis: str, reference: str, char_order: int = 6, word_order: int = 2, beta: float = 2.0) -> float:
    hyp_norm = collapse_whitespace(hypothesis)
    ref_norm = collapse_whitespace(reference)
    if not hyp_norm or not ref_norm:
        return 0.0
    hyp_chars, ref_chars = list(hyp_norm), list(ref_norm)
    hyp_words, ref_words = tokenize_words(hyp_norm), tokenize_words(ref_norm)
    p_sum, r_sum, orders = 0.0, 0.0, 0
    for n in range(1, max(1, char_order) + 1):
        p, r = ngram_pr(hyp_chars, ref_chars, n)
        p_sum += p
        r_sum += r
        orders += 1
    for n in range(1, max(0, word_order) + 1):
        p, r = ngram_pr(hyp_words, ref_words, n)
        p_sum += p
        r_sum += r
        orders += 1
    avg_p, avg_r = p_sum / max(1, orders), r_sum / max(1, orders)
    if avg_p + avg_r <= 0.0:
        return 0.0
    b2 = beta * beta
    return 100.0 * (1.0 + b2) * avg_p * avg_r / (b2 * avg_p + avg_r)


def extract_technical_tokens(text: str) -> list[str]:
    patterns = (r"`[^`\n]+`", r"https?://[^\s)\]>]+", r"__BASALT_PH_\d+__")
    found: list[str] = []
    for pat in patterns:
        found.extend(tok.rstrip(".,;:!?") for tok in re.findall(pat, text))
    return found


def tech_fidelity_score(source: str, hypothesis: str) -> float:
    expected = extract_technical_tokens(source)
    if not expected:
        return 1.0
    kept = sum(1 for tok in expected if tok in hypothesis)
    return kept / len(expected)


def build_passkey_prompt(target_tokens: int, key: int, depth: float) -> str:
    line_count = max(8, target_tokens // 22)
    lines = [PASSKEY_FILLER] * line_count
    insert_at = max(0, min(len(lines), int(len(lines) * depth)))
    lines.insert(insert_at, f"The pass key is {key}. Remember it. {key} is the pass key.")
    return "\n".join(lines) + "\nWhat is the pass key? Reply with the number only."


def http_json(
    base_url: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 300.0,
) -> tuple[int, dict[str, Any], float]:
    url = base_url.rstrip("/") + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}, time.monotonic() - t0
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw_error": raw[:400]}
        return exc.code, body, time.monotonic() - t0


def read_log_tail(log_path: pathlib.Path, max_lines: int = 30) -> str:
    if not log_path.exists():
        return ""
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])


@contextlib.contextmanager
def gpu_lock(lock_path: pathlib.Path, enabled: bool, poll_interval: float = 0.25) -> Any:
    if not enabled:
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    owner_path = lock_path / "owner"
    pid_str = str(os.getpid())
    while True:
        try:
            os.mkdir(lock_path, 0o755)
            owner_path.write_text(pid_str, encoding="utf-8")
            break
        except FileExistsError:
            try:
                raw_owner = owner_path.read_text(encoding="utf-8").strip()
                holder_pid = int(raw_owner)
            except (OSError, ValueError):
                time.sleep(poll_interval)
                continue
            try:
                os.kill(holder_pid, 0)
            except ProcessLookupError:
                try:
                    if owner_path.read_text(encoding="utf-8").strip() == raw_owner:
                        owner_path.unlink(missing_ok=True)
                        os.rmdir(lock_path)
                except OSError:
                    pass
                continue
            except PermissionError:
                pass
            time.sleep(poll_interval)
    try:
        yield
    finally:
        try:
            if owner_path.read_text(encoding="utf-8").strip() == pid_str:
                owner_path.unlink(missing_ok=True)
                os.rmdir(lock_path)
        except OSError:
            pass


@contextlib.contextmanager
def managed_serve(
    basalt_bin: pathlib.Path,
    model_id: str,
    port: int,
    extra_args: list[str],
    log_path: pathlib.Path,
    startup_timeout: float = 240.0,
) -> Any:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(basalt_bin),
        "serve",
        "--model",
        model_id,
        "--rest",
        "--port",
        str(port),
        *extra_args,
    ]
    base_url = f"http://127.0.0.1:{port}"
    log_file = log_path.open("wb")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=log_file)
    try:
        deadline = time.monotonic() + startup_timeout
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            try:
                status, _, _ = http_json(base_url, "/api/v1/stats", payload=None, timeout=2.0)
                if status == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(1.0)
        if not ready:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            log_file.close()
            tail = read_log_tail(log_path)
            raise RuntimeError(f"Basalt serve failed to become ready for {model_id} (rc={proc.returncode}):\n{tail}")
        yield base_url
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        if not log_file.closed:
            log_file.close()


def parse_server_metrics(
    stats: dict[str, Any],
    frontier_code: int,
    frontier: dict[str, Any],
) -> dict[str, Any]:
    gpu_peak_bytes = stats.get("gpuPeakBytes") or stats.get("peak_memory_bytes") or 0
    frontier_ok = frontier_code == 200 and isinstance(frontier, dict)
    slo = stats.get("servingSLO") or (frontier.get("servingSLO") if frontier_ok else None) or {}
    if not isinstance(slo, dict):
        slo = {}
    non_finite_count: int | None = None
    if frontier_ok:
        state_health = frontier.get("stateHealth")
        if isinstance(state_health, dict) and "total_non_finite_count" in state_health:
            non_finite_count = state_health["total_non_finite_count"]
    return {
        "peak_gpu_mb": round(float(gpu_peak_bytes) / (1024.0 * 1024.0), 1) if gpu_peak_bytes else None,
        "ttft_s": slo.get("ttft_p50_seconds") or stats.get("timeToFirstToken"),
        "prefill_tok_s": slo.get("prefill_tokens_per_second"),
        "decode_tok_s": slo.get("decode_tokens_per_second") or stats.get("tokensPerSecond"),
        "non_finite_count": non_finite_count,
        "stats_raw": stats,
        "frontier_raw": frontier,
    }


def fetch_server_metrics(base_url: str) -> dict[str, Any]:
    _, stats, _ = http_json(base_url, "/api/v1/stats", payload=None, timeout=15.0)
    frontier_code, frontier, _ = http_json(base_url, "/v1/telemetry/frontier", payload=None, timeout=15.0)
    return parse_server_metrics(stats, frontier_code, frontier)


def extract_tool_call(body: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
    choices = body.get("choices") or []
    if not choices:
        return None, None
    msg = choices[0].get("message") or {}
    calls = msg.get("tool_calls") or []
    if not calls:
        return None, None
    fn = calls[0].get("function") or {}
    name = fn.get("name")
    raw_args = fn.get("arguments")
    if isinstance(raw_args, dict):
        return name, raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            return name, parsed if isinstance(parsed, dict) else None
        except Exception:
            return name, None
    return name, None


def parse_perf_bench_output(text: str) -> tuple[float | None, float | None]:
    decode_m = re.search(r"TPS\s+avg=([0-9]+(?:\.[0-9]+)?)", text)
    ttft_m = re.search(r"TTFT\s+avg=([0-9]+(?:\.[0-9]+)?).*?\b(ms|s)\b", text, flags=re.IGNORECASE)
    ttft_s = None
    if ttft_m:
        val = float(ttft_m.group(1))
        ttft_s = round(val / 1000.0, 3) if ttft_m.group(2).lower() == "ms" else round(val, 3)
    return (float(decode_m.group(1)) if decode_m else None), ttft_s


def run_perf_bench(
    bench_bin: pathlib.Path | None,
    model_id: str,
    extra_args: list[str],
    log_path: pathlib.Path,
) -> dict[str, Any] | None:
    if bench_bin is None:
        return None
    cmd = [str(bench_bin), "--model", model_id, "-i", "2", "-t", "64", "--temperature", "0", *extra_args]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=fh, timeout=600)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    decode_tok_s, ttft_s = parse_perf_bench_output(text)
    return {
        "returncode": proc.returncode,
        "decode_tok_s": decode_tok_s,
        "ttft_s": ttft_s,
    }


def run_passkey_suite(
    base_url: str,
    model_id: str,
    lengths: list[int],
    extra_body: dict[str, Any],
    max_tokens: int = 64,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for target_len in lengths:
        passed = 0
        rows: list[dict[str, Any]] = []
        for idx, depth in enumerate(PASSKEY_DEPTHS):
            key = 100_000 + idx * 271_828 + (target_len % 997)
            prompt = build_passkey_prompt(target_len, key, depth)
            payload = {
                "model": model_id,
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}],
                **extra_body,
            }
            code, body, wall_s = http_json(base_url, "/v1/chat/completions", payload=payload, timeout=600.0)
            choices = body.get("choices") or [{}]
            msg = choices[0].get("message") or {}
            content = str(msg.get("content") or "")
            ok = code == 200 and str(key) in content
            passed += 1 if ok else 0
            usage = body.get("usage") or {}
            rows.append(
                {
                    "depth": depth,
                    "key": key,
                    "http": code,
                    "ok": ok,
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "wall_s": round(wall_s, 2),
                    "preview": content[:80],
                }
            )
        results[str(target_len)] = {"passed": passed, "total": len(PASSKEY_DEPTHS), "rows": rows}
    return results


def run_issue_642(args: argparse.Namespace, out_dir: pathlib.Path) -> dict[str, Any]:
    model_id = MODELS["642"]
    extra = ["--experimental-expert-streaming", "--expert-cache-gb", "10.5"]
    log_path = out_dir / "serve-642.log"
    with managed_serve(args.basalt_bin, model_id, args.port, extra, log_path) as base_url:
        cases = []
        for label, tool_choice in [("forced", {"type": "function", "function": {"name": "read_file"}}), ("auto", "auto")]:
            payload = {
                "model": model_id,
                "temperature": 0.0,
                "max_tokens": 128,
                "tools": [TOOL_READ_FILE],
                "tool_choice": tool_choice,
                "messages": [{"role": "user", "content": "Read Package.swift with limit 20 using read_file."}],
            }
            code, body, wall_s = http_json(base_url, "/v1/chat/completions", payload=payload, timeout=240.0)
            name, parsed = extract_tool_call(body)
            ok = code == 200 and name == "read_file" and isinstance(parsed, dict) and "path" in parsed
            cases.append({"case": label, "http": code, "ok": ok, "tool_name": name, "args": parsed, "wall_s": round(wall_s, 2)})
        metrics = fetch_server_metrics(base_url)
    return {
        "issue": "642",
        "model": model_id,
        "xml_tool_passed": sum(1 for c in cases if c["ok"]),
        "xml_tool_total": len(cases),
        "cases": cases,
        **metrics,
    }


def run_issue_650(args: argparse.Namespace, out_dir: pathlib.Path) -> dict[str, Any]:
    packs = ["650_oq3e", "650_oq4e"] if args.inkling_pack == "both" else [f"650_{args.inkling_pack}"]
    pack_results: list[dict[str, Any]] = []
    for pack_key in packs:
        model_id = MODELS[pack_key]
        log_path = out_dir / f"serve-{pack_key}.log"
        perf = None if args.skip_perf_bench else run_perf_bench(args.bench_bin, model_id, ["--mtp"], out_dir / f"perf-{pack_key}.log")
        with managed_serve(args.basalt_bin, model_id, args.port, ["--mtp"], log_path) as base_url:
            tool_payload = {
                "model": model_id,
                "temperature": 0.0,
                "max_tokens": 256,
                "reasoning_effort": "none",
                "tools": [TOOL_READ_FILE],
                "messages": [{"role": "user", "content": "Read README.md with limit 10 using read_file."}],
            }
            code, body, wall_s = http_json(base_url, "/v1/chat/completions", payload=tool_payload, timeout=240.0)
            name, parsed = extract_tool_call(body)
            tool_ok = code == 200 and name == "read_file" and isinstance(parsed, dict) and "path" in parsed
            passkey = run_passkey_suite(
                base_url,
                model_id,
                args.passkey_lengths,
                extra_body={"reasoning_effort": "none"},
                max_tokens=64,
            )
            metrics = fetch_server_metrics(base_url)
        pack_results.append(
            {
                "pack": pack_key,
                "model": model_id,
                "tool_ok": tool_ok,
                "tool_name": name,
                "tool_wall_s": round(wall_s, 2),
                "passkey": passkey,
                "perf_bench_mtp": perf,
                **metrics,
            }
        )
    return {"issue": "650", "packs": pack_results}


def run_issue_672(args: argparse.Namespace, out_dir: pathlib.Path) -> dict[str, Any]:
    model_id = MODELS["672"]
    log_path = out_dir / "serve-672.log"
    perf = None if args.skip_perf_bench else run_perf_bench(args.bench_bin, model_id, [], out_dir / "perf-672.log")
    with managed_serve(args.basalt_bin, model_id, args.port, [], log_path) as base_url:
        tool_payload = {
            "model": model_id,
            "temperature": 0.0,
            "max_tokens": 256,
            "enable_thinking": False,
            "tools": [TOOL_GET_WEATHER],
            "messages": [{"role": "user", "content": "What is the weather in Berlin right now? Use get_weather."}],
        }
        code, body, wall_s = http_json(base_url, "/v1/chat/completions", payload=tool_payload, timeout=180.0)
        name, parsed = extract_tool_call(body)
        tool_ok = code == 200 and name == "get_weather" and isinstance(parsed, dict) and "Berlin" in json.dumps(parsed)
        passkey = run_passkey_suite(
            base_url,
            model_id,
            args.passkey_lengths,
            extra_body={"enable_thinking": False},
            max_tokens=64,
        )
        metrics = fetch_server_metrics(base_url)
    return {
        "issue": "672",
        "model": model_id,
        "tool_ok": tool_ok,
        "tool_name": name,
        "tool_wall_s": round(wall_s, 2),
        "passkey": passkey,
        "perf_bench": perf,
        **metrics,
    }


def run_issue_732(args: argparse.Namespace, out_dir: pathlib.Path) -> dict[str, Any]:
    model_id = MODELS["732"]
    log_path = out_dir / "serve-732.log"
    belnap_counts: Counter[str] = Counter()
    risk_counts: Counter[str] = Counter()
    samples: list[dict[str, Any]] = []
    with managed_serve(args.basalt_bin, model_id, args.port, ["--research-tools"], log_path) as base_url:
        for item in TRANSLATION_EVAL_ITEMS:
            system = (
                f"You are a technical documentation translator. Translate English into natural {item['target_name']}. "
                "Preserve every backticked span, URL, and __BASALT_PH_N__ placeholder verbatim. Output only the translation."
            )
            xray_payload = {
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": item["source"]},
                ],
                "max_tokens": 160,
                "temperature": 0.0,
                "top_logprobs": 5,
                "top_heads": 4,
                "include_logit_lens": False,
            }
            code, body, wall_s = http_json(base_url, "/v1/xray/tokens", payload=xray_payload, timeout=180.0)
            hyp = str(body.get("generated_text") or "").strip() if code == 200 else ""
            summary = body.get("summary") or {}
            belnap = str(summary.get("belnap_state") or "unknown")
            belnap_counts[belnap] += 1
            for tok in body.get("tokens") or []:
                risk_counts[str(tok.get("risk_state") or "unknown")] += 1
            score = chrf_pp(hyp, item["reference"])
            fidelity = tech_fidelity_score(item["source"], hyp)
            samples.append(
                {
                    "id": item["id"],
                    "locale": item["locale"],
                    "http": code,
                    "chrf_pp": round(score, 2),
                    "tech_fidelity": round(fidelity, 4),
                    "belnap_state": belnap,
                    "wall_s": round(wall_s, 2),
                    "hypothesis": hyp,
                }
            )
        metrics = fetch_server_metrics(base_url)
    mean_chrf = sum(s["chrf_pp"] for s in samples) / max(1, len(samples))
    mean_fid = sum(s["tech_fidelity"] for s in samples) / max(1, len(samples))
    return {
        "issue": "732",
        "model": model_id,
        "mean_chrf_pp": round(mean_chrf, 2),
        "mean_tech_fidelity": round(mean_fid, 4),
        "belnap_span_counts": dict(belnap_counts),
        "token_risk_counts": dict(risk_counts),
        "samples": samples,
        **metrics,
    }


def fmt_num(val: Any, suffix: str = "") -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:.2f}{suffix}"
    return f"{val}{suffix}"


def render_markdown(results: dict[str, dict[str, Any]]) -> str:
    lines = [
        f"## Wave 9 Cached MoE Gate C Report ({dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})",
        "",
        "| Issue | Model | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Peak GPU (MB) | Quality / Gate Summary |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    if "642" in results:
        r = results["642"]
        qual = f"XML tools {r.get('xml_tool_passed', 0)}/{r.get('xml_tool_total', 0)}, non_finite={fmt_num(r.get('non_finite_count'))}"
        lines.append(
            f"| #642 | `{r['model']}` | {fmt_num(r.get('ttft_s'))} | {fmt_num(r.get('prefill_tok_s'))} | "
            f"{fmt_num(r.get('decode_tok_s'))} | {fmt_num(r.get('peak_gpu_mb'))} | {qual} |"
        )
    if "650" in results:
        for p in results["650"].get("packs", []):
            pk = ", ".join(f"{k}:{v['passed']}/{v['total']}" for k, v in (p.get("passkey") or {}).items())
            qual = f"Inkling tool={'✓' if p.get('tool_ok') else '✗'}, passkey({pk})"
            lines.append(
                f"| #650 | `{p['model']}` | {fmt_num(p.get('ttft_s'))} | {fmt_num(p.get('prefill_tok_s'))} | "
                f"{fmt_num(p.get('decode_tok_s'))} | {fmt_num(p.get('peak_gpu_mb'))} | {qual} |"
            )
    if "672" in results:
        r = results["672"]
        pk = ", ".join(f"{k}:{v['passed']}/{v['total']}" for k, v in (r.get("passkey") or {}).items())
        qual = f"GLM4 tool={'✓' if r.get('tool_ok') else '✗'}, passkey({pk})"
        lines.append(
            f"| #672 | `{r['model']}` | {fmt_num(r.get('ttft_s'))} | {fmt_num(r.get('prefill_tok_s'))} | "
            f"{fmt_num(r.get('decode_tok_s'))} | {fmt_num(r.get('peak_gpu_mb'))} | {qual} |"
        )
    if "732" in results:
        r = results["732"]
        belnap = r.get("belnap_span_counts") or {}
        b_str = "/".join(f"{k}:{belnap.get(k, 0)}" for k in ("true", "false", "both", "neither"))
        qual = f"chrF++={fmt_num(r.get('mean_chrf_pp'))}, tech_fidelity={fmt_num(r.get('mean_tech_fidelity'))}, Belnap({b_str})"
        lines.append(
            f"| #732 | `{r['model']}` | {fmt_num(r.get('ttft_s'))} | {fmt_num(r.get('prefill_tok_s'))} | "
            f"{fmt_num(r.get('decode_tok_s'))} | {fmt_num(r.get('peak_gpu_mb'))} | {qual} |"
        )
    return "\n".join(lines)


def run_dry_run(args: argparse.Namespace, issues: list[str]) -> int:
    print("W9 Cached MoE Gate C Dry Run")
    print(f"  basalt_bin : {args.basalt_bin or 'not found (pass --basalt-bin)'}")
    print(f"  bench_bin  : {args.bench_bin or 'not found (optional)'}")
    print(f"  out_dir    : {args.out_dir}")
    print(f"  issues     : {', '.join(issues)}")
    print(f"  passkeys   : {args.passkey_lengths}")
    print()
    plan_models: list[tuple[str, str, list[str]]] = []
    for issue in issues:
        if issue == "642":
            plan_models.append(("642", MODELS["642"], ["--experimental-expert-streaming", "--expert-cache-gb", "10.5"]))
        elif issue == "650":
            keys = ["650_oq3e", "650_oq4e"] if args.inkling_pack == "both" else [f"650_{args.inkling_pack}"]
            for k in keys:
                plan_models.append(("650", MODELS[k], ["--mtp"]))
        elif issue == "672":
            plan_models.append(("672", MODELS["672"], []))
        elif issue == "732":
            plan_models.append(("732", MODELS["732"], ["--research-tools"]))
    for issue, model_id, flags in plan_models:
        snap = resolve_hf_snapshot(model_id)
        status = f"CACHED ({snap})" if snap else "MISSING"
        print(f"  [#{issue}] {model_id}")
        print(f"         snapshot: {status}")
        print(f"         serve   : basalt serve --model {model_id} --rest --port {args.port} {' '.join(flags)} > serve-{issue}.log 2>&1")
    sample = {
        "642": {"model": MODELS["642"], "xml_tool_passed": 2, "xml_tool_total": 2, "non_finite_count": 0},
        "650": {"packs": [{"model": MODELS["650_oq3e"], "tool_ok": True, "passkey": {"4096": {"passed": 3, "total": 3}}}]},
        "672": {"model": MODELS["672"], "tool_ok": True, "passkey": {"4096": {"passed": 3, "total": 3}}},
        "732": {"model": MODELS["732"], "mean_chrf_pp": 0.0, "mean_tech_fidelity": 1.0, "belnap_span_counts": {"true": 4}},
    }
    print("\nPreview Markdown Table Schema:")
    print(render_markdown({k: sample[k] for k in issues if k in sample}))
    return 0


def run_self_test() -> int:
    assert abs(chrf_pp("Hello world!", "Hello world!") - 100.0) < 1e-6
    assert chrf_pp("", "Hello") == 0.0
    for item in TRANSLATION_EVAL_ITEMS:
        assert abs(tech_fidelity_score(item["source"], item["reference"]) - 1.0) < 1e-9
    assert tech_fidelity_score(TRANSLATION_EVAL_ITEMS[0]["source"], "missing everything") == 0.0
    tech_tokens = extract_technical_tokens(TRANSLATION_EVAL_ITEMS[0]["source"])
    assert "https://example.org/docs/rest-api" in tech_tokens
    assert "https://example" not in tech_tokens
    assert extract_technical_tokens("See https://a.b.c/x.y; (https://d.e/f?k=1)!") == [
        "https://a.b.c/x.y",
        "https://d.e/f?k=1",
    ]
    pk = build_passkey_prompt(4096, 371828, 0.5)
    assert "371828 is the pass key." in pk and pk.endswith("Reply with the number only.")
    name, parsed = extract_tool_call(
        {"choices": [{"message": {"tool_calls": [{"function": {"name": "read_file", "arguments": '{"path":"README.md"}'}}]}}]}
    )
    assert name == "read_file" and parsed == {"path": "README.md"}

    perf_sample = (
        "  TPS         avg=144.250   min=140.100   max=148.400   σ=4.150     tok/s\n"
        "  TTFT        avg=0.273     min=0.250     max=0.296     σ=0.023     s\n"
        "  GenTime     avg=0.444     min=0.431     max=0.457     σ=0.013     s\n"
    )
    tps, ttft = parse_perf_bench_output(perf_sample)
    assert tps == 144.25 and ttft == 0.273
    tps_ms, ttft_ms = parse_perf_bench_output(
        "  TPS         avg=58.500    min=55.000    max=62.000    σ=3.500     tok/s\n"
        "  TTFT        avg=412.500   min=400.000   max=425.000   σ=12.500    ms\n"
    )
    assert tps_ms == 58.5 and ttft_ms == 0.412

    m_ok = parse_server_metrics(
        {"gpuPeakBytes": 1024 * 1024 * 512, "timeToFirstToken": 0.9, "tokensPerSecond": 20.0},
        200,
        {
            "servingSLO": {
                "ttft_p50_seconds": 0.42,
                "prefill_tokens_per_second": 510.5,
                "decode_tokens_per_second": 48.2,
            },
            "stateHealth": {"total_non_finite_count": 0},
        },
    )
    assert m_ok["ttft_s"] == 0.42 and m_ok["prefill_tok_s"] == 510.5 and m_ok["decode_tok_s"] == 48.2
    assert m_ok["non_finite_count"] == 0 and m_ok["peak_gpu_mb"] == 512.0
    m_fail = parse_server_metrics(
        {"timeToFirstToken": 1.25, "tokensPerSecond": 15.0},
        404,
        {"stateHealth": {"total_non_finite_count": 0}},
    )
    assert m_fail["non_finite_count"] is None and m_fail["ttft_s"] == 1.25 and m_fail["decode_tok_s"] == 15.0
    m_missing_health = parse_server_metrics({}, 200, {"loaded": True})
    assert m_missing_health["non_finite_count"] is None

    with tempfile.TemporaryDirectory() as tmp:
        lock_dir = pathlib.Path(tmp) / "gpu.lock"
        with gpu_lock(lock_dir, enabled=True, poll_interval=0.01):
            assert lock_dir.is_dir()
            assert (lock_dir / "owner").read_text(encoding="utf-8").strip() == str(os.getpid())
        assert not lock_dir.exists()

        dead_proc = subprocess.Popen([sys.executable, "-c", "pass"])
        dead_pid = dead_proc.pid
        dead_proc.wait()
        os.mkdir(lock_dir, 0o755)
        (lock_dir / "owner").write_text(str(dead_pid), encoding="utf-8")
        with gpu_lock(lock_dir, enabled=True, poll_interval=0.01):
            assert (lock_dir / "owner").read_text(encoding="utf-8").strip() == str(os.getpid())
        assert not lock_dir.exists()

        with gpu_lock(lock_dir, enabled=True, poll_interval=0.01):
            (lock_dir / "owner").write_text("99999999", encoding="utf-8")
        assert lock_dir.is_dir() and (lock_dir / "owner").read_text(encoding="utf-8") == "99999999"

    default_args = parse_args(["--self-test"])
    assert default_args.gpu_lock == pathlib.Path("/private/tmp/basalt-gpu.lock")

    table = render_markdown(
        {
            "642": {"model": MODELS["642"], "ttft_s": 7.6, "prefill_tok_s": 44.3, "decode_tok_s": 11.8, "peak_gpu_mb": 13957.0, "xml_tool_passed": 2, "xml_tool_total": 2, "non_finite_count": 0},
            "650": {"packs": [{"model": MODELS["650_oq3e"], "ttft_s": 1.4, "prefill_tok_s": 310.0, "decode_tok_s": 49.8, "peak_gpu_mb": 13400.0, "tool_ok": True, "passkey": {"4096": {"passed": 3, "total": 3}, "32768": {"passed": 3, "total": 3}}}]},
            "672": {"model": MODELS["672"], "ttft_s": 0.27, "prefill_tok_s": 790.0, "decode_tok_s": 144.0, "peak_gpu_mb": 5130.0, "tool_ok": True, "passkey": {"4096": {"passed": 3, "total": 3}, "32768": {"passed": 3, "total": 3}}},
            "732": {"model": MODELS["732"], "ttft_s": 0.41, "prefill_tok_s": 420.0, "decode_tok_s": 58.2, "peak_gpu_mb": 14800.0, "mean_chrf_pp": 78.4, "mean_tech_fidelity": 1.0, "belnap_span_counts": {"true": 3, "false": 0, "both": 0, "neither": 1}},
        }
    )
    for tag in ("#642", "#650", "#672", "#732", "Belnap(true:3/false:0/both:0/neither:1)"):
        assert tag in table, f"missing {tag} in rendered table"
    print("bench_w9_cached_moe_gate.py self-test OK")
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified Gate C runner for cached MoE issues #642, #650, #672, #732")
    parser.add_argument("--only", default=",".join(ALL_ISSUES), help="Comma-separated issue numbers (subset of 642,650,672,732)")
    parser.add_argument("--inkling-pack", choices=("oq3e", "oq4e", "both"), default="oq3e")
    parser.add_argument("--passkey-lengths", default="4096,32768", help="Comma-separated passkey prompt token targets")
    parser.add_argument("--basalt-bin", default=None)
    parser.add_argument("--bench-bin", default=None)
    parser.add_argument("--port", type=int, default=18970)
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("logs/w9-cached-moe-gate"))
    parser.add_argument("--gpu-lock", type=pathlib.Path, default=pathlib.Path("/private/tmp/basalt-gpu.lock"))
    parser.add_argument("--no-gpu-lock", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-perf-bench", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    args.basalt_bin = resolve_binary(
        args.basalt_bin,
        (".build/release/basalt", ".build/out/Products/Release/Basalt", ".build/debug/basalt"),
    )
    args.bench_bin = resolve_binary(
        args.bench_bin,
        (".build/release/PerformanceBenchmark", ".build/out/Products/Release/PerformanceBenchmark"),
    )
    args.passkey_lengths = [int(x.strip()) for x in args.passkey_lengths.split(",") if x.strip()]
    return args


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    issues = [x.strip() for x in args.only.split(",") if x.strip()]
    invalid = [x for x in issues if x not in ALL_ISSUES]
    if invalid:
        print(f"Unsupported issue ids: {invalid} (expected subset of {ALL_ISSUES})", file=sys.stderr)
        return 2
    if args.dry_run:
        return run_dry_run(args, issues)
    if args.basalt_bin is None:
        print("Basalt binary not found; build Release binary or pass --basalt-bin.", file=sys.stderr)
        return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    runners = {"642": run_issue_642, "650": run_issue_650, "672": run_issue_672, "732": run_issue_732}
    results: dict[str, dict[str, Any]] = {}
    with gpu_lock(args.gpu_lock, enabled=not args.no_gpu_lock):
        for issue in issues:
            ckpt = args.out_dir / f"gate-{issue}.json"
            if args.resume and ckpt.exists():
                results[issue] = json.loads(ckpt.read_text(encoding="utf-8"))
                continue
            res = runners[issue](args, args.out_dir)
            ckpt.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
            results[issue] = res

    report = render_markdown(results)
    (args.out_dir / "w9-cached-moe-gate-report.md").write_text(report + "\n", encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
