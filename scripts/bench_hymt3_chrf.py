#!/usr/bin/env python3
"""Reproducible chrF++ evaluation harness for Hy-MT3 (1.8B, 7B, 30B-A3B) (#920).

Evaluates en->ru, ru->en, and zh->en against a live `Basalt serve` endpoint using
the Hy-MT3 model card prompt and computes both exact chrF++ (matching
`TranslationMetrics.chrfPP` in `BasaltBench`) and `sacrebleu` chrF++ if installed.
Also computes the 8-bit 30B-A3B fit arithmetic from cached safetensors headers.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import re
import signal
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter, defaultdict
from typing import Any

DEFAULT_DATASET = pathlib.Path(__file__).resolve().parent / "fixtures" / "hymt3_chrf_eval.jsonl"
DEFAULT_PAIRS = ("en-ru", "ru-en", "zh-en")

MODEL_CARD_CHRF = {
    "Xylolabs/Hy-MT3-30B-A3B-MLX-4bit": {"zh-en": 52.27, "overall_6dir": 43.77},
    "Xylolabs/Hy-MT3-30B-A3B-MLX-8bit": {"zh-en": 52.40, "overall_6dir": 43.91},
    "tencent/Hy-MT3-30B-A3B": {"zh-en": 52.45, "overall_6dir": 43.80},
}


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
    p = overlap / max(1, len(hyp) - n + 1)
    r = overlap / max(1, len(ref) - n + 1)
    return p, r


def chrf_pp_sentence(hypothesis: str, reference: str, char_order: int = 6, word_order: int = 2, beta: float = 2.0) -> float:
    hyp_norm = collapse_whitespace(hypothesis)
    ref_norm = collapse_whitespace(reference)
    if not hyp_norm or not ref_norm:
        return 0.0
    hyp_chars = list(hyp_norm)
    ref_chars = list(ref_norm)
    hyp_words = tokenize_words(hyp_norm)
    ref_words = tokenize_words(ref_norm)

    precision_sum = 0.0
    recall_sum = 0.0
    orders = 0
    for n in range(1, max(1, char_order) + 1):
        p, r = ngram_pr(hyp_chars, ref_chars, n)
        precision_sum += p
        recall_sum += r
        orders += 1
    for n in range(1, max(0, word_order) + 1):
        p, r = ngram_pr(hyp_words, ref_words, n)
        precision_sum += p
        recall_sum += r
        orders += 1
    avg_p = precision_sum / max(1, orders)
    avg_r = recall_sum / max(1, orders)
    if avg_p + avg_r <= 0:
        return 0.0
    b2 = beta * beta
    return 100.0 * (1.0 + b2) * avg_p * avg_r / (b2 * avg_p + avg_r)


def score_sacrebleu_chrf(hyps: list[str], refs: list[str]) -> tuple[float | None, str]:
    try:
        import sacrebleu  # type: ignore

        metric = sacrebleu.metrics.CHRF(word_order=2)
        corpus = metric.corpus_score(hyps, [refs])
        return float(corpus.score), str(metric.get_signature())
    except ImportError:
        return None, "sacrebleu-not-installed"


def build_hymt3_prompt(source: str, target_name: str) -> str:
    return (
        f"Translate the following text into {target_name}. "
        f"Note that you should only output the translated result without any additional explanation:\n\n"
        f"{source}"
    )


def load_dataset(path: pathlib.Path, pairs: tuple[str, ...], limit_per_pair: int | None) -> list[dict[str, Any]]:
    allowed = {p.lower() for p in pairs}
    counts: dict[str, int] = defaultdict(int)
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            item = json.loads(raw)
            src_lang = item.get("source_lang", "en")
            tgt_lang = item["target_lang"]
            pair = f"{src_lang}-{tgt_lang}".lower()
            if allowed and pair not in allowed:
                continue
            if limit_per_pair is not None and counts[pair] >= limit_per_pair:
                continue
            item["lang_pair"] = pair
            rows.append(item)
            counts[pair] += 1
    return rows


def translate_chat(base_url: str, model: str, source: str, target_name: str, max_tokens: int, timeout: float) -> tuple[str, float, dict[str, Any]]:
    payload = {
        "model": model,
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": build_hymt3_prompt(source, target_name)}],
    }
    url = base_url.rstrip("/") + "/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    content = body["choices"][0]["message"]["content"].strip()
    return content, elapsed_ms, body.get("usage", {})


def wait_for_server(base_url: str, proc: subprocess.Popen[bytes], timeout_s: float = 180.0) -> None:
    deadline = time.monotonic() + timeout_s
    health_url = base_url.rstrip("/") + "/api/v1/stats"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Basalt serve exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"Timed out waiting for Basalt serve at {base_url}")


def compute_8bit_30b_fit() -> dict[str, Any]:
    cache_root = pathlib.Path.home() / ".cache/huggingface/hub/models--Xylolabs--Hy-MT3-30B-A3B-MLX-4bit/snapshots"
    snaps = sorted(glob.glob(str(cache_root / "*")))
    if not snaps:
        return {"cached_4bit_found": False}
    snap = snaps[-1]
    expert_4bit = 0
    non_expert = 0
    for sf in sorted(glob.glob(os.path.join(snap, "*.safetensors"))):
        with open(sf, "rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hdr_len))
            for key, meta in hdr.items():
                if key == "__metadata__":
                    continue
                size = meta["data_offsets"][1] - meta["data_offsets"][0]
                if "switch_mlp" in key:
                    expert_4bit += size
                else:
                    non_expert += size
    gib = 1024.0 ** 3
    non_exp_gib = non_expert / gib
    exp_4bit_gib = expert_4bit / gib
    est_8bit_total_gib = 31.96 * (1e9 / gib)
    est_8bit_exp_gib = max(0.0, est_8bit_total_gib - non_exp_gib)
    resident_plus_arena_24gb = non_exp_gib + 10.5 + 2.5
    return {
        "cached_4bit_found": True,
        "non_expert_gib": round(non_exp_gib, 3),
        "experts_4bit_gib": round(exp_4bit_gib, 3),
        "total_4bit_gib": round(non_exp_gib + exp_4bit_gib, 3),
        "estimated_8bit_total_gib": round(est_8bit_total_gib, 3),
        "estimated_8bit_experts_gib": round(est_8bit_exp_gib, 3),
        "fits_24gb_streamed_non_expert": non_exp_gib < 4.0 and resident_plus_arena_24gb < 18.0,
        "estimated_24gb_streamed_peak_gib": round(resident_plus_arena_24gb, 2),
    }


def render_markdown_table(model: str, summary: dict[str, dict[str, Any]]) -> str:
    lines = [
        f"### Hy-MT3 chrF++ (`{model}`)",
        "",
        "| Direction | Segments | Basalt chrF++ | sacreBLEU chrF++ | Card ref (zh-en) | Mean latency (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    card = MODEL_CARD_CHRF.get(model, {})
    for pair in DEFAULT_PAIRS:
        if pair not in summary:
            continue
        row = summary[pair]
        sb = f"{row['sacrebleu_chrf_pp']:.2f}" if row["sacrebleu_chrf_pp"] is not None else "—"
        ref = f"{card[pair]:.2f}" if pair in card else "—"
        lines.append(
            f"| `{pair}` | {row['segments']} | {row['basalt_chrf_pp']:.2f} | {sb} | {ref} | {row['mean_latency_ms']:.1f} |"
        )
    overall = summary.get("_overall")
    if overall:
        sb = f"{overall['sacrebleu_chrf_pp']:.2f}" if overall["sacrebleu_chrf_pp"] is not None else "—"
        lines.append(
            f"| **mean** | {overall['segments']} | **{overall['basalt_chrf_pp']:.2f}** | {sb} | — | {overall['mean_latency_ms']:.1f} |"
        )
    return "\n".join(lines)


def evaluate_rows(
    rows: list[dict[str, Any]],
    model: str,
    translator: Any,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    records: list[dict[str, Any]] = []
    for item in rows:
        hyp, elapsed_ms, usage = translator(item)
        score = chrf_pp_sentence(hyp, item["reference"])
        rec = {
            "id": item["id"],
            "lang_pair": item["lang_pair"],
            "source": item["source"],
            "reference": item["reference"],
            "hypothesis": hyp,
            "basalt_chrf_pp": round(score, 4),
            "latency_ms": round(elapsed_ms, 2),
            "usage": usage,
        }
        records.append(rec)
        by_pair[item["lang_pair"]].append(rec)

    summary: dict[str, dict[str, Any]] = {}
    all_hyps: list[str] = []
    all_refs: list[str] = []
    all_scores: list[float] = []
    all_lat: list[float] = []
    for pair, items in sorted(by_pair.items()):
        hyps = [x["hypothesis"] for x in items]
        refs = [x["reference"] for x in items]
        sb, sig = score_sacrebleu_chrf(hyps, refs)
        scores = [x["basalt_chrf_pp"] for x in items]
        lats = [x["latency_ms"] for x in items]
        summary[pair] = {
            "segments": len(items),
            "basalt_chrf_pp": sum(scores) / max(1, len(scores)),
            "sacrebleu_chrf_pp": sb,
            "sacrebleu_signature": sig,
            "mean_latency_ms": sum(lats) / max(1, len(lats)),
        }
        all_hyps.extend(hyps)
        all_refs.extend(refs)
        all_scores.extend(scores)
        all_lat.extend(lats)

    overall_sb, overall_sig = score_sacrebleu_chrf(all_hyps, all_refs)
    summary["_overall"] = {
        "segments": len(records),
        "basalt_chrf_pp": sum(all_scores) / max(1, len(all_scores)),
        "sacrebleu_chrf_pp": overall_sb,
        "sacrebleu_signature": overall_sig,
        "mean_latency_ms": sum(all_lat) / max(1, len(all_lat)),
    }
    return records, summary


def run_self_test() -> int:
    assert abs(chrf_pp_sentence("The weather is very nice today.", "The weather is very nice today.") - 100.0) < 1e-6
    assert chrf_pp_sentence("zzzz", "Сегодня утром погода ясная.") < 5.0
    assert chrf_pp_sentence("", "hello") == 0.0
    prompt = build_hymt3_prompt("今天天气很好。", "English")
    assert "Translate the following text into English." in prompt and prompt.endswith("今天天气很好。")
    rows = load_dataset(DEFAULT_DATASET, DEFAULT_PAIRS, limit_per_pair=None)
    assert len(rows) == 45, f"expected 45 curated rows, got {len(rows)}"
    by_pair = Counter(r["lang_pair"] for r in rows)
    assert by_pair == {"en-ru": 15, "ru-en": 15, "zh-en": 15}, f"unexpected pair counts: {by_pair}"
    _, summary = evaluate_rows(rows, "Xylolabs/Hy-MT3-30B-A3B-MLX-4bit", lambda item: (item["reference"], 12.5, {}))
    assert summary["en-ru"]["basalt_chrf_pp"] > 99.9
    assert summary["ru-en"]["basalt_chrf_pp"] > 99.9
    assert summary["zh-en"]["basalt_chrf_pp"] > 99.9
    table = render_markdown_table("Xylolabs/Hy-MT3-30B-A3B-MLX-4bit", summary)
    assert "`en-ru`" in table and "`ru-en`" in table and "`zh-en`" in table
    print("bench_hymt3_chrf.py self-test OK (45 curated segments across en-ru, ru-en, zh-en)")
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Hy-MT3 chrF++ on en->ru, ru->en, zh->en (#920)")
    parser.add_argument("--model", default="Xylolabs/Hy-MT3-30B-A3B-MLX-4bit")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--dataset", type=pathlib.Path, default=DEFAULT_DATASET)
    parser.add_argument("--pairs", default=",".join(DEFAULT_PAIRS))
    parser.add_argument("--limit-per-pair", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--spawn-serve", action="store_true", help="Launch Release Basalt serve automatically")
    parser.add_argument("--basalt-bin", default=".build/out/Products/Release/Basalt")
    parser.add_argument("--port", type=int, default=18920)
    parser.add_argument("--expert-cache-gb", type=float, default=None)
    parser.add_argument("--output-json", type=pathlib.Path, default=None)
    parser.add_argument("--fit-8bit-30b", action="store_true", help="Print 8-bit 30B-A3B fit arithmetic and exit")
    parser.add_argument("--self-test", action="store_true", help="Run offline self-test with zero GPU")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if args.fit_8bit_30b:
        print(json.dumps(compute_8bit_30b_fit(), indent=2))
        return 0

    pairs = tuple(p.strip().lower() for p in args.pairs.split(",") if p.strip())
    rows = load_dataset(args.dataset, pairs, args.limit_per_pair)
    if not rows:
        print("No evaluation segments matched requested pairs.", file=sys.stderr)
        return 2

    serve_proc: subprocess.Popen[bytes] | None = None
    serve_stderr: Any = None
    base_url = args.url
    try:
        if args.spawn_serve:
            base_url = f"http://127.0.0.1:{args.port}"
            cmd = [args.basalt_bin, "serve", "--model", args.model, "--rest", "--port", str(args.port)]
            if "30B" in args.model or args.expert_cache_gb is not None:
                cache_gb = args.expert_cache_gb if args.expert_cache_gb is not None else 10.5
                cmd += ["--experimental-expert-streaming", "--expert-cache-gb", str(cache_gb)]
            serve_stderr = tempfile.TemporaryFile()
            serve_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=serve_stderr)
            wait_for_server(base_url, serve_proc)

        records, summary = evaluate_rows(
            rows,
            args.model,
            lambda item: translate_chat(base_url, args.model, item["source"], item["target_name"], args.max_tokens, args.timeout),
        )
        print(render_markdown_table(args.model, summary))
        fit_info = compute_8bit_30b_fit()
        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(
                json.dumps({"model": args.model, "summary": summary, "fit_8bit_30b": fit_info, "samples": records}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    finally:
        try:
            if serve_proc is not None and serve_proc.poll() is None:
                serve_proc.send_signal(signal.SIGTERM)
                try:
                    serve_proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    serve_proc.kill()
                    serve_proc.wait(timeout=5)
        finally:
            if serve_stderr is not None:
                serve_stderr.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
