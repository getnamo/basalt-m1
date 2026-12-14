#!/usr/bin/env python3
"""Reproducible A/B prefill benchmark for Gemma 4 12B unified (#997).

Compares Basalt (`PerformanceBenchmark` and optional `Basalt serve`) against
`mlx-vlm` (and checks `mlx-lm`) on identical text-only 2K/8K/32K prompts,
logging `vm.swapusage`, `memory_pressure`, peak GPU GB, TTFT, prefill tok/s,
and decode tok/s to separate swap/pressure from compute overhead.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import glob
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_MODELS = [
    "mlx-community/gemma-4-12B-it-qat-4bit",
    "goodmai/gemma-4-12B-it-PV-MACaQ-4bit-MXFP4-MLX",
]
DEFAULT_CONTEXTS = [2048, 8192, 32768]
VOCABULARY = (
    "expert",
    "router",
    "token",
    "cache",
    "stream",
    "decode",
    "prefill",
    "memory",
    "budget",
    "layer",
    "shard",
    "slot",
)


@dataclasses.dataclass
class HostSnapshot:
    timestamp: str
    swap_total_mb: float
    swap_used_mb: float
    swap_free_mb: float
    memory_pressure_free_pct: float | None
    memory_pressure_raw: str


@dataclasses.dataclass
class ArmResult:
    engine: str
    model: str
    target_context: int
    prompt_tokens: int
    ttft_seconds: float
    prefill_tok_s: float
    decode_tok_s: float
    peak_gpu_gb: float | None
    active_gpu_gb: float | None
    swap_before_mb: float
    swap_after_mb: float
    pressure_before_pct: float | None
    pressure_after_pct: float | None
    output_preview: str = ""
    error: str | None = None


def run_cmd(cmd: list[str], *, check: bool = False, timeout: int | None = None, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        text=True,
        capture_output=True,
        check=check,
        timeout=timeout,
        env=env,
    )


def detect_host_info() -> dict[str, Any]:
    chip = run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"]).stdout.strip() or "Apple Silicon"
    hw_model = run_cmd(["sysctl", "-n", "hw.model"]).stdout.strip() or "unknown"
    mem_raw = run_cmd(["sysctl", "-n", "hw.memsize"]).stdout.strip()
    mem_gb = round(int(mem_raw) / (1024**3), 1) if mem_raw.isdigit() else None
    return {"chip": chip, "hw_model": hw_model, "physical_ram_gb": mem_gb}


def sample_host_memory() -> HostSnapshot:
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    swap_out = run_cmd(["sysctl", "-n", "vm.swapusage"]).stdout.strip()
    swap_total = _parse_mb(swap_out, "total")
    swap_used = _parse_mb(swap_out, "used")
    swap_free = _parse_mb(swap_out, "free")

    pressure_proc = run_cmd(["memory_pressure", "-Q"])
    pressure_raw = (pressure_proc.stdout or pressure_proc.stderr).strip()
    match = re.search(r"System-wide memory free percentage:\s*(\d+(?:\.\d+)?)%", pressure_raw)
    pressure_pct = float(match.group(1)) if match else None
    return HostSnapshot(
        timestamp=now,
        swap_total_mb=swap_total,
        swap_used_mb=swap_used,
        swap_free_mb=swap_free,
        memory_pressure_free_pct=pressure_pct,
        memory_pressure_raw=pressure_raw.splitlines()[-1] if pressure_raw else "",
    )


def _parse_mb(text: str, field: str) -> float:
    match = re.search(rf"{field}\s*=\s*([0-9.]+)([MGT])", text)
    if not match:
        return 0.0
    value = float(match.group(1))
    unit = match.group(2)
    if unit == "G":
        return round(value * 1024.0, 1)
    if unit == "T":
        return round(value * 1024.0 * 1024.0, 1)
    return round(value, 1)


def ci_runner_busy() -> bool:
    proc = run_cmd(["pgrep", "-f", "Runner.Worker"])
    return proc.returncode == 0 and bool(proc.stdout.strip())


def resolve_hf_snapshot(model_id_or_path: str) -> Path | None:
    direct = Path(model_id_or_path).expanduser()
    if direct.exists() and (direct / "config.json").exists():
        return direct
    cache_key = "models--" + model_id_or_path.replace("/", "--")
    hub_root = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    snapshots = sorted(glob.glob(str(hub_root / cache_key / "snapshots" / "*")))
    for snap in reversed(snapshots):
        snap_path = Path(snap)
        if (snap_path / "config.json").exists():
            return snap_path
    return None


def make_prompt_text(tag: str, words: int) -> str:
    body = " ".join(f"{VOCABULARY[i % len(VOCABULARY)]}{(i * 13) % 997}" for i in range(words))
    return f"Run {tag}. Continue this list with as many new entries as you can, in the same format.\n{body}"


def calibrate_word_counts(model_dir: Path, contexts: list[int]) -> dict[int, tuple[int, int]]:
    try:
        from transformers import AutoTokenizer  # type: ignore

        tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        probe_words = 1000
        probe_ids = tok.encode(make_prompt_text("calibrate", probe_words), add_special_tokens=True)
        toks_per_word = max(0.5, len(probe_ids) / probe_words)
        result: dict[int, tuple[int, int]] = {}
        for ctx in contexts:
            words = max(16, int(ctx / toks_per_word))
            actual = len(tok.encode(make_prompt_text(f"ctx-{ctx}", words), add_special_tokens=True))
            if actual > 0:
                words = max(16, int(words * (ctx / actual)))
                actual = len(tok.encode(make_prompt_text(f"ctx-{ctx}", words), add_special_tokens=True))
            while actual > ctx and words > 16:
                step = max(1, int((actual - ctx) / max(toks_per_word, 1.0)))
                words = max(16, words - step)
                actual = len(tok.encode(make_prompt_text(f"ctx-{ctx}", words), add_special_tokens=True))
            result[ctx] = (words, actual)
        return result
    except Exception:
        return {ctx: (max(16, int(ctx / 2.0)), ctx) for ctx in contexts}


def find_basalt_binary(explicit: str | None, name: str) -> Path | None:
    if explicit:
        p = Path(explicit).expanduser()
        return p if p.exists() else None
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        repo_root / ".build/release" / name,
        repo_root / ".build/arm64-apple-macosx/release" / name,
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    found = shutil.which(name)
    return Path(found) if found else None


def run_basalt_perf_bench(
    perf_bin: Path,
    model_dir: Path,
    model_id: str,
    context: int,
    prompt_text: str,
    estimated_tokens: int,
    max_tokens: int,
    iterations: int,
) -> ArmResult:
    before = sample_host_memory()
    cmd = [
        str(perf_bin),
        "--model",
        str(model_dir),
        "--prompt",
        prompt_text,
        "--tokens",
        str(max_tokens),
        "--iterations",
        str(iterations),
        "--temperature",
        "0",
        "--seed",
        "1",
        "--reasoning-effort",
        "none",
        "--no-warmup",
        "--print-output",
    ]
    proc = run_cmd(cmd)
    after = sample_host_memory()
    if proc.returncode != 0:
        return ArmResult(
            engine="basalt-perfbench",
            model=model_id,
            target_context=context,
            prompt_tokens=estimated_tokens,
            ttft_seconds=0.0,
            prefill_tok_s=0.0,
            decode_tok_s=0.0,
            peak_gpu_gb=None,
            active_gpu_gb=None,
            swap_before_mb=before.swap_used_mb,
            swap_after_mb=after.swap_used_mb,
            pressure_before_pct=before.memory_pressure_free_pct,
            pressure_after_pct=after.memory_pressure_free_pct,
            error=(proc.stderr or proc.stdout).strip()[-400:],
        )

    out = proc.stdout
    tps_match = re.search(r"TPS\s+avg=([0-9.]+)", out)
    ttft_match = re.search(r"TTFT\s+avg=([0-9.]+)", out)
    mem_match = re.search(r"Memory \(active\):\s*(\d+)\s*MB", out)
    out_match = re.search(r"--- OUTPUT ---\n(.*?)\n--- END OUTPUT ---", out, re.S)
    ttft = float(ttft_match.group(1)) if ttft_match else 0.0
    tps = float(tps_match.group(1)) if tps_match else 0.0
    active_gb = round(int(mem_match.group(1)) / 1024.0, 2) if mem_match else None
    prefill_tps = round(estimated_tokens / ttft, 1) if ttft > 0 else 0.0
    preview = (out_match.group(1).strip().replace("\n", " ")[:120]) if out_match else ""

    return ArmResult(
        engine="basalt-perfbench",
        model=model_id,
        target_context=context,
        prompt_tokens=estimated_tokens,
        ttft_seconds=round(ttft, 3),
        prefill_tok_s=prefill_tps,
        decode_tok_s=round(tps, 2),
        peak_gpu_gb=None,
        active_gpu_gb=active_gb,
        swap_before_mb=before.swap_used_mb,
        swap_after_mb=after.swap_used_mb,
        pressure_before_pct=before.memory_pressure_free_pct,
        pressure_after_pct=after.memory_pressure_free_pct,
        output_preview=preview,
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _stop_server(server: subprocess.Popen[Any]) -> None:
    if server.poll() is not None:
        return
    server.terminate()
    try:
        server.wait(timeout=15)
    except subprocess.TimeoutExpired:
        server.kill()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def run_basalt_serve(
    basalt_bin: Path,
    model_dir: Path,
    model_id: str,
    prompts: list[tuple[int, str]],
    max_tokens: int,
) -> list[ArmResult]:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    stderr_file = tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace")
    server: subprocess.Popen[Any] | None = None
    results: list[ArmResult] = []
    try:
        server = subprocess.Popen(
            [
                str(basalt_bin),
                "serve",
                str(model_dir),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--reasoning-effort",
                "none",
                "--prompt-cache-mb",
                "0",
            ],
            stdout=subprocess.DEVNULL,
            stderr=stderr_file,
        )
        deadline = time.monotonic() + 180.0
        ready = False
        while time.monotonic() < deadline:
            if server.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"{base_url}/api/v1/health", timeout=2) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)
        if not ready:
            _stop_server(server)
            stderr_file.flush()
            stderr_file.seek(0)
            err = stderr_file.read().strip()[-400:]
            for ctx, _ in prompts:
                snap = sample_host_memory()
                results.append(
                    ArmResult(
                        engine="basalt-serve",
                        model=model_id,
                        target_context=ctx,
                        prompt_tokens=ctx,
                        ttft_seconds=0.0,
                        prefill_tok_s=0.0,
                        decode_tok_s=0.0,
                        peak_gpu_gb=None,
                        active_gpu_gb=None,
                        swap_before_mb=snap.swap_used_mb,
                        swap_after_mb=snap.swap_used_mb,
                        pressure_before_pct=snap.memory_pressure_free_pct,
                        pressure_after_pct=snap.memory_pressure_free_pct,
                        error=f"server failed to start: {err}",
                    )
                )
            return results

        for ctx, prompt_text in prompts:
            before = sample_host_memory()
            payload = json.dumps(
                {
                    "prompt": prompt_text,
                    "maxTokens": max_tokens,
                    "temperature": 0,
                    "seed": 1,
                    "enableThinking": False,
                    "reasoningEffort": "none",
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{base_url}/api/v1/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=600) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            elapsed = time.perf_counter() - t0
            with urllib.request.urlopen(f"{base_url}/api/v1/stats", timeout=10) as stats_resp:
                stats = json.loads(stats_resp.read().decode("utf-8"))
            after = sample_host_memory()

            prompt_tokens = int(body.get("promptTokens") or ctx)
            completion_tokens = int(body.get("completionTokens") or max_tokens)
            ttft = float(body.get("timeToFirstToken") or 0.0)
            if ttft <= 0.0:
                ttft = elapsed
            decode_tps = float(body.get("tokensPerSecond") or 0.0)
            if decode_tps <= 0.0 and elapsed > ttft and completion_tokens > 1:
                decode_tps = (completion_tokens - 1) / max(elapsed - ttft, 1e-6)
            prefill_tps = round(prompt_tokens / ttft, 1) if ttft > 0 else 0.0
            mem = body.get("memory") or {}
            peak_bytes = mem.get("peakBytes")
            if peak_bytes is None or peak_bytes <= 0:
                peak_bytes = stats.get("gpuPeakBytes")
            active_bytes = mem.get("activeBytes")
            if active_bytes is None or active_bytes <= 0:
                active_bytes = stats.get("gpuActiveBytes")
            peak_gb = round(float(peak_bytes) / (1024**3), 2) if peak_bytes is not None else None
            active_gb = round(float(active_bytes) / (1024**3), 2) if active_bytes is not None else None
            content = (body.get("generatedText") or "").strip().replace("\n", " ")[:120]
            results.append(
                ArmResult(
                    engine="basalt-serve",
                    model=model_id,
                    target_context=ctx,
                    prompt_tokens=prompt_tokens,
                    ttft_seconds=round(ttft, 3),
                    prefill_tok_s=prefill_tps,
                    decode_tok_s=round(decode_tps, 2),
                    peak_gpu_gb=peak_gb,
                    active_gpu_gb=active_gb,
                    swap_before_mb=before.swap_used_mb,
                    swap_after_mb=after.swap_used_mb,
                    pressure_before_pct=before.memory_pressure_free_pct,
                    pressure_after_pct=after.memory_pressure_free_pct,
                    output_preview=content,
                )
            )
    finally:
        if server is not None:
            _stop_server(server)
        stderr_file.close()
    return results


MLX_VLM_WORKER_CODE = r"""
import json, sys, time
import mlx.core as mx

payload = json.loads(sys.stdin.read())
model_dir = payload["model_dir"]
prompts = payload["prompts"]
max_tokens = payload["max_tokens"]
backend = payload["backend"]

def run_mlx_vlm():
    import mlx_vlm
    from mlx_vlm.generate import stream_generate
    model, processor = mlx_vlm.load(model_dir)
    tokenizer = getattr(processor, "tokenizer", processor)
    rows = []
    for item in prompts:
        ctx = item["context"]
        text = item["prompt"]
        if hasattr(tokenizer, "apply_chat_template"):
            formatted = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        else:
            formatted = text
        mx.clear_cache()
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        first_t = None
        prompt_tokens = 0
        gen_tokens = 0
        pieces = []
        last_resp = None
        for resp in stream_generate(model, processor, formatted, max_tokens=max_tokens, temp=0.0):
            if first_t is None:
                first_t = time.perf_counter()
            pieces.append(getattr(resp, "text", ""))
            last_resp = resp
        t1 = time.perf_counter()
        if last_resp is not None:
            prompt_tokens = int(getattr(last_resp, "prompt_tokens", 0) or 0)
            gen_tokens = int(getattr(last_resp, "generation_tokens", len(pieces)) or len(pieces))
            prefill_tps = float(getattr(last_resp, "prompt_tps", 0.0) or 0.0)
            decode_tps = float(getattr(last_resp, "generation_tps", 0.0) or 0.0)
            ttft = (prompt_tokens / prefill_tps) if prefill_tps > 0 and prompt_tokens > 0 else ((first_t - t0) if first_t else (t1 - t0))
        else:
            ttft = t1 - t0
            prefill_tps = 0.0
            decode_tps = 0.0
        rows.append({
            "context": ctx,
            "prompt_tokens": prompt_tokens,
            "ttft_seconds": round(ttft, 3),
            "prefill_tok_s": round(prefill_tps if prefill_tps > 0 else (prompt_tokens / max(ttft, 1e-6)), 1),
            "decode_tok_s": round(decode_tps, 2),
            "peak_gpu_gb": round(mx.get_peak_memory() / (1024**3), 2),
            "active_gpu_gb": round(mx.get_active_memory() / (1024**3), 2),
            "output_preview": "".join(pieces).strip().replace("\n", " ")[:120],
        })
    return rows

def run_mlx_lm():
    import mlx_lm
    from mlx_lm.generate import stream_generate
    model, tokenizer = mlx_lm.load(model_dir)
    rows = []
    for item in prompts:
        ctx = item["context"]
        text = item["prompt"]
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        mx.clear_cache()
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        first_t = None
        pieces = []
        last_resp = None
        for resp in stream_generate(model, tokenizer, formatted, max_tokens=max_tokens):
            if first_t is None:
                first_t = time.perf_counter()
            pieces.append(resp.text)
            last_resp = resp
        t1 = time.perf_counter()
        prompt_tokens = int(getattr(last_resp, "prompt_tokens", 0) or 0)
        prefill_tps = float(getattr(last_resp, "prompt_tps", 0.0) or 0.0)
        decode_tps = float(getattr(last_resp, "generation_tps", 0.0) or 0.0)
        ttft = (prompt_tokens / prefill_tps) if prefill_tps > 0 and prompt_tokens > 0 else ((first_t - t0) if first_t else (t1 - t0))
        rows.append({
            "context": ctx,
            "prompt_tokens": prompt_tokens,
            "ttft_seconds": round(ttft, 3),
            "prefill_tok_s": round(prefill_tps, 1),
            "decode_tok_s": round(decode_tps, 2),
            "peak_gpu_gb": round(mx.get_peak_memory() / (1024**3), 2),
            "active_gpu_gb": round(mx.get_active_memory() / (1024**3), 2),
            "output_preview": "".join(pieces).strip().replace("\n", " ")[:120],
        })
    return rows

try:
    data = run_mlx_vlm() if backend == "mlx_vlm" else run_mlx_lm()
    print(json.dumps({"ok": True, "rows": data}))
except Exception as exc:
    print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
"""


def run_python_mlx_backend(
    backend: str,
    python_cmd: list[str],
    model_dir: Path,
    model_id: str,
    prompts: list[tuple[int, str]],
    max_tokens: int,
) -> list[ArmResult]:
    before = sample_host_memory()
    worker_payload = json.dumps(
        {
            "backend": backend,
            "model_dir": str(model_dir),
            "max_tokens": max_tokens,
            "prompts": [{"context": ctx, "prompt": text} for ctx, text in prompts],
        }
    )
    proc = subprocess.run(
        python_cmd + ["-c", MLX_VLM_WORKER_CODE],
        input=worker_payload,
        text=True,
        capture_output=True,
    )
    after = sample_host_memory()
    stdout_lines = [line for line in proc.stdout.splitlines() if line.strip()]
    parsed: dict[str, Any] | None = None
    for line in reversed(stdout_lines):
        if line.startswith("{"):
            try:
                parsed = json.loads(line)
                break
            except json.JSONDecodeError:
                continue

    if proc.returncode != 0 or not parsed or not parsed.get("ok"):
        err = (parsed.get("error") if parsed else None) or (proc.stderr or proc.stdout).strip()[-400:]
        return [
            ArmResult(
                engine=backend,
                model=model_id,
                target_context=ctx,
                prompt_tokens=ctx,
                ttft_seconds=0.0,
                prefill_tok_s=0.0,
                decode_tok_s=0.0,
                peak_gpu_gb=None,
                active_gpu_gb=None,
                swap_before_mb=before.swap_used_mb,
                swap_after_mb=after.swap_used_mb,
                pressure_before_pct=before.memory_pressure_free_pct,
                pressure_after_pct=after.memory_pressure_free_pct,
                error=err,
            )
            for ctx, _ in prompts
        ]

    results: list[ArmResult] = []
    for row in parsed["rows"]:
        results.append(
            ArmResult(
                engine=backend,
                model=model_id,
                target_context=int(row["context"]),
                prompt_tokens=int(row["prompt_tokens"]),
                ttft_seconds=float(row["ttft_seconds"]),
                prefill_tok_s=float(row["prefill_tok_s"]),
                decode_tok_s=float(row["decode_tok_s"]),
                peak_gpu_gb=row.get("peak_gpu_gb"),
                active_gpu_gb=row.get("active_gpu_gb"),
                swap_before_mb=before.swap_used_mb,
                swap_after_mb=after.swap_used_mb,
                pressure_before_pct=before.memory_pressure_free_pct,
                pressure_after_pct=after.memory_pressure_free_pct,
                output_preview=str(row.get("output_preview", "")),
            )
        )
    return results


def render_markdown(host: dict[str, Any], baseline_host: HostSnapshot, results: list[ArmResult]) -> str:
    lines = [
        "## Gemma 4 12B Unified Text-Only Prefill A/B (#997)",
        "",
        f"- Host: `{host['chip']}` (`{host['hw_model']}`, {host['physical_ram_gb']} GB RAM)",
        f"- Initial swap: `{baseline_host.swap_used_mb:.1f} / {baseline_host.swap_total_mb:.1f} MB` | memory pressure free: `{baseline_host.memory_pressure_free_pct}%`",
        "",
        "| Engine | Model | Context | Prompt tok | TTFT (s) | Prefill tok/s | Decode tok/s | Peak GPU GB | Active GPU GB | Swap (MB) | Pressure free | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for r in results:
        peak = f"{r.peak_gpu_gb:.2f}" if r.peak_gpu_gb is not None else "—"
        active = f"{r.active_gpu_gb:.2f}" if r.active_gpu_gb is not None else "—"
        swap = f"{r.swap_before_mb:.0f}→{r.swap_after_mb:.0f}"
        pres = (
            f"{r.pressure_before_pct:.0f}%→{r.pressure_after_pct:.0f}%"
            if r.pressure_before_pct is not None and r.pressure_after_pct is not None
            else "—"
        )
        status = f"ERR: {r.error[:60]}" if r.error else "ok"
        lines.append(
            f"| `{r.engine}` | `{r.model}` | {r.target_context} | {r.prompt_tokens} | {r.ttft_seconds:.3f} | {r.prefill_tok_s:.1f} | {r.decode_tok_s:.2f} | {peak} | {active} | {swap} | {pres} | {status} |"
        )
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gemma 4 12B unified text-only prefill A/B harness (#997)")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS), help="Comma-separated HF repo IDs or local model dirs")
    parser.add_argument("--contexts", default=",".join(str(c) for c in DEFAULT_CONTEXTS), help="Comma-separated prompt token targets (e.g. 2048,8192,32768)")
    parser.add_argument("--max-tokens", type=int, default=32, help="Completion tokens per run (default: 32)")
    parser.add_argument("--iterations", type=int, default=1, help="Timed iterations per context for PerformanceBenchmark (default: 1)")
    parser.add_argument("--perf-bin", default=None, help="Path to Release PerformanceBenchmark binary")
    parser.add_argument("--basalt-bin", default=None, help="Path to Release Basalt binary (for --include-serve)")
    parser.add_argument("--include-serve", action="store_true", help="Also benchmark Basalt serve /api/v1/generate")
    parser.add_argument("--include-mlx-lm", action="store_true", help="Also probe mlx_lm on the same prompts")
    parser.add_argument("--skip-basalt", action="store_true", help="Skip Basalt arms")
    parser.add_argument("--skip-mlx-vlm", action="store_true", help="Skip mlx_vlm arm")
    parser.add_argument("--uv-mlx-vlm", action="store_true", help="Run mlx_vlm via `uv run --with mlx-vlm python3`")
    parser.add_argument("--python", default=sys.executable, help="Python interpreter for mlx_vlm / mlx_lm")
    parser.add_argument("--allow-busy-ci", action="store_true", help="Allow running while GitHub Actions Runner.Worker is active")
    parser.add_argument("--dry-run", action="store_true", help="Resolve paths, calibrate prompts, and print plan without touching GPU")
    parser.add_argument("--json-out", default=None, help="Write full JSON results to this path")
    parser.add_argument("--md-out", default=None, help="Write Markdown table to this path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    contexts = [int(c.strip()) for c in args.contexts.split(",") if c.strip()]

    host = detect_host_info()
    baseline = sample_host_memory()

    if not args.dry_run and not args.allow_busy_ci and ci_runner_busy():
        print("ERROR: GitHub Actions Runner.Worker is active on this Mac; wait for CI or pass --allow-busy-ci.", file=sys.stderr)
        return 2

    perf_bin = find_basalt_binary(args.perf_bin, "PerformanceBenchmark")
    basalt_bin = find_basalt_binary(args.basalt_bin, "Basalt")

    python_vlm_cmd = ["uv", "run", "--with", "mlx-vlm", "python3"] if args.uv_mlx_vlm else [args.python]
    python_lm_cmd = [args.python]

    resolved_models: list[tuple[str, Path]] = []
    for model_id in models:
        snap = resolve_hf_snapshot(model_id)
        if snap is None:
            print(f"ERROR: Could not find cached HF snapshot for {model_id}", file=sys.stderr)
            return 1
        resolved_models.append((model_id, snap))

    if args.dry_run:
        plan = {
            "host": host,
            "memory": dataclasses.asdict(baseline),
            "perf_bin": str(perf_bin) if perf_bin else None,
            "basalt_bin": str(basalt_bin) if basalt_bin else None,
            "python_vlm_cmd": python_vlm_cmd,
            "contexts": contexts,
            "models": {
                m: {
                    "snapshot": str(p),
                    "calibrated": calibrate_word_counts(p, contexts),
                }
                for m, p in resolved_models
            },
        }
        print(json.dumps(plan, indent=2))
        return 0

    results: list[ArmResult] = []
    for model_id, model_dir in resolved_models:
        calibrated = calibrate_word_counts(model_dir, contexts)
        prompts = [(ctx, make_prompt_text(f"ab997-{ctx}", calibrated[ctx][0])) for ctx in contexts]

        if not args.skip_basalt:
            if perf_bin is None:
                print("ERROR: Release PerformanceBenchmark binary not found; build with `swift build -c release --product PerformanceBenchmark`.", file=sys.stderr)
                return 1
            for ctx, prompt_text in prompts:
                est_tokens = calibrated[ctx][1]
                results.append(
                    run_basalt_perf_bench(
                        perf_bin,
                        model_dir,
                        model_id,
                        ctx,
                        prompt_text,
                        est_tokens,
                        args.max_tokens,
                        args.iterations,
                    )
                )
            if args.include_serve:
                if basalt_bin is None:
                    print("ERROR: Release Basalt binary not found for --include-serve.", file=sys.stderr)
                    return 1
                results.extend(run_basalt_serve(basalt_bin, model_dir, model_id, prompts, args.max_tokens))

        if not args.skip_mlx_vlm:
            results.extend(
                run_python_mlx_backend("mlx_vlm", python_vlm_cmd, model_dir, model_id, prompts, args.max_tokens)
            )

        if args.include_mlx_lm:
            results.extend(
                run_python_mlx_backend("mlx_lm", python_lm_cmd, model_dir, model_id, prompts, args.max_tokens)
            )

    markdown = render_markdown(host, baseline, results)
    print(markdown)

    if args.md_out:
        Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md_out).write_text(markdown, encoding="utf-8")
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(
            json.dumps(
                {
                    "host": host,
                    "baseline_memory": dataclasses.asdict(baseline),
                    "results": [dataclasses.asdict(r) for r in results],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
