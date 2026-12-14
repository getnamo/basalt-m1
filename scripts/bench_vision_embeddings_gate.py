#!/usr/bin/env python3
"""Reproducible Gate C benchmark & parity harness for DINOv3 and SigLIP 2 (#827).

Evaluates Basalt's standalone vision embedding models via `/v1/embeddings`:
  1. Resolves or downloads `google/siglip2-base-patch16-224` (and optional DINOv3).
  2. Runs image + text embeddings through Basalt `/v1/embeddings` and compares
     cosine parity (>= 0.999) against PyTorch/transformers reference outputs.
  3. Runs a deterministic zero-shot image-text classification accuracy check
     (both cosine similarity and calibrated SigLIP sigmoid probability) and
     prints a Markdown latency, memory, parity, and accuracy report.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import glob
import http.server
import json
import math
import os
import pathlib
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

DEFAULT_SIGLIP2_MODEL = "google/siglip2-base-patch16-224"
DEFAULT_MIN_COSINE_PARITY = 0.999
GPU_LOCK_PATH = pathlib.Path("/private/tmp/basalt-gpu.lock")
MAX_L2_NORM_ERROR = 1e-3


@dataclass(frozen=True)
class SyntheticSample:
    name: str
    label: str
    prompt: str
    png_bytes: bytes

    @property
    def data_url(self) -> str:
        encoded = base64.b64encode(self.png_bytes).decode("ascii")
        return f"data:image/png;base64,{encoded}"


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_rgb_png(width: int, height: int, rgb_bytes: bytes) -> bytes:
    if len(rgb_bytes) != width * height * 3:
        raise ValueError(f"Expected {width * height * 3} RGB bytes, got {len(rgb_bytes)}")
    stride = width * 3
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        row_start = y * stride
        raw.extend(rgb_bytes[row_start : row_start + stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def _draw_canvas(width: int, height: int, bg: tuple[int, int, int]) -> bytearray:
    buf = bytearray(width * height * 3)
    r, g, b = bg
    for idx in range(0, len(buf), 3):
        buf[idx] = r
        buf[idx + 1] = g
        buf[idx + 2] = b
    return buf


def _set_pixel(buf: bytearray, width: int, x: int, y: int, rgb: tuple[int, int, int]) -> None:
    idx = (y * width + x) * 3
    buf[idx] = rgb[0]
    buf[idx + 1] = rgb[1]
    buf[idx + 2] = rgb[2]


def build_synthetic_dataset(size: int = 224) -> list[SyntheticSample]:
    samples: list[SyntheticSample] = []

    red_circle = _draw_canvas(size, size, (245, 245, 245))
    cx = cy = size / 2.0
    radius2 = (size * 0.32) ** 2
    for y in range(size):
        for x in range(size):
            if (x - cx) ** 2 + (y - cy) ** 2 <= radius2:
                _set_pixel(red_circle, size, x, y, (220, 28, 28))
    samples.append(
        SyntheticSample(
            name="red_circle",
            label="red_circle",
            prompt="a photo of a red circle on a white background",
            png_bytes=encode_rgb_png(size, size, bytes(red_circle)),
        )
    )

    blue_square = _draw_canvas(size, size, (245, 245, 245))
    lo, hi = int(size * 0.22), int(size * 0.78)
    for y in range(lo, hi):
        for x in range(lo, hi):
            _set_pixel(blue_square, size, x, y, (24, 72, 224))
    samples.append(
        SyntheticSample(
            name="blue_square",
            label="blue_square",
            prompt="a photo of a blue square on a white background",
            png_bytes=encode_rgb_png(size, size, bytes(blue_square)),
        )
    )

    green_triangle = _draw_canvas(size, size, (245, 245, 245))
    top_y, bot_y = int(size * 0.18), int(size * 0.82)
    span_y = max(1, bot_y - top_y)
    for y in range(top_y, bot_y):
        frac = (y - top_y) / span_y
        half_w = int(frac * size * 0.34)
        for x in range(max(0, size // 2 - half_w), min(size, size // 2 + half_w + 1)):
            _set_pixel(green_triangle, size, x, y, (28, 172, 56))
    samples.append(
        SyntheticSample(
            name="green_triangle",
            label="green_triangle",
            prompt="a photo of a green triangle on a white background",
            png_bytes=encode_rgb_png(size, size, bytes(green_triangle)),
        )
    )

    checker = _draw_canvas(size, size, (250, 250, 250))
    cell = max(1, size // 8)
    for y in range(size):
        for x in range(size):
            if ((x // cell) + (y // cell)) % 2 == 0:
                _set_pixel(checker, size, x, y, (18, 18, 18))
    samples.append(
        SyntheticSample(
            name="checkerboard",
            label="checkerboard",
            prompt="a black and white checkerboard pattern",
            png_bytes=encode_rgb_png(size, size, bytes(checker)),
        )
    )

    stripes = _draw_canvas(size, size, (0, 0, 0))
    palette = [
        (228, 36, 36),
        (244, 140, 24),
        (246, 222, 34),
        (42, 184, 72),
        (36, 112, 232),
        (132, 52, 208),
    ]
    band = max(1, size // len(palette))
    for y in range(size):
        color = palette[min(len(palette) - 1, y // band)]
        for x in range(size):
            _set_pixel(stripes, size, x, y, color)
    samples.append(
        SyntheticSample(
            name="rainbow_stripes",
            label="rainbow_stripes",
            prompt="horizontal rainbow color stripes",
            png_bytes=encode_rgb_png(size, size, bytes(stripes)),
        )
    )

    night_moon = _draw_canvas(size, size, (14, 24, 68))
    mx, my = size * 0.55, size * 0.42
    mr2 = (size * 0.22) ** 2
    for y in range(size):
        for x in range(size):
            if (x - mx) ** 2 + (y - my) ** 2 <= mr2:
                _set_pixel(night_moon, size, x, y, (252, 230, 88))
    samples.append(
        SyntheticSample(
            name="yellow_circle_night",
            label="yellow_circle_night",
            prompt="a bright yellow full moon in a dark blue night sky",
            png_bytes=encode_rgb_png(size, size, bytes(night_moon)),
        )
    )
    return samples


def l2_norm(vec: list[float]) -> float:
    return math.sqrt(sum(float(v) * float(v) for v in vec))


def l2_normalize(vec: list[float]) -> list[float]:
    n = max(1e-12, l2_norm(vec))
    return [float(v) / n for v in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError(f"Mismatched vector dimensions: {len(a)} vs {len(b)}")
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    denom = max(1e-12, l2_norm(a)) * max(1e-12, l2_norm(b))
    return dot / denom


def siglip_probability(cosine: float, logit_scale: float, logit_bias: float) -> tuple[float, float]:
    logit = cosine * math.exp(logit_scale) + logit_bias
    clamped = max(-60.0, min(60.0, logit))
    prob = 1.0 / (1.0 + math.exp(-clamped))
    return logit, prob


def evaluate_zero_shot(
    image_vectors: list[list[float]],
    text_vectors: list[list[float]],
    labels: list[str],
    logit_scale: float = 0.0,
    logit_bias: float = 0.0,
) -> dict[str, Any]:
    correct = 0
    margins: list[float] = []
    per_sample: list[dict[str, Any]] = []
    for idx, img_vec in enumerate(image_vectors):
        cosines = [cosine_similarity(img_vec, txt_vec) for txt_vec in text_vectors]
        calibrated = [siglip_probability(c, logit_scale, logit_bias) for c in cosines]
        probs = [p for _, p in calibrated]
        ranked = sorted(range(len(cosines)), key=lambda j: cosines[j], reverse=True)
        pred_idx = ranked[0]
        hit = pred_idx == idx
        if hit:
            correct += 1
        second = cosines[ranked[1]] if len(ranked) > 1 else cosines[idx]
        margin = cosines[idx] - (second if pred_idx == idx else cosines[pred_idx])
        margins.append(margin)
        per_sample.append(
            {
                "label": labels[idx],
                "predicted": labels[pred_idx],
                "correct": hit,
                "target_cosine": round(cosines[idx], 5),
                "top_cosine": round(cosines[pred_idx], 5),
                "target_prob": round(probs[idx], 5),
                "margin": round(margin, 5),
            }
        )
    total = max(1, len(image_vectors))
    return {
        "top1_accuracy": round(correct / total, 4),
        "correct": correct,
        "total": len(image_vectors),
        "mean_margin": round(sum(margins) / total, 5),
        "samples": per_sample,
    }


def list_safetensor_shards(model_dir: pathlib.Path) -> list[pathlib.Path]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        try:
            weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
        except Exception:
            return []
        if not isinstance(weight_map, dict) or not weight_map:
            return []
        shard_names: set[str] = set()
        for shard in weight_map.values():
            if not isinstance(shard, str) or not shard:
                return []
            shard_names.add(shard)
        shards = sorted(model_dir / shard for shard in shard_names)
        return shards if all(p.is_file() for p in shards) else []
    return sorted(p for p in model_dir.glob("*.safetensors") if p.is_file())


def read_safetensors_scalars(model_dir: pathlib.Path, names: tuple[str, ...]) -> dict[str, float]:
    out: dict[str, float] = {}
    for sf_path in list_safetensor_shards(model_dir):
        with open(sf_path, "rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(hdr_len))
            data_base = 8 + hdr_len
            for key in names:
                if key in out or key not in header:
                    continue
                meta = header[key]
                start, end = meta["data_offsets"]
                fh.seek(data_base + start)
                raw = fh.read(end - start)
                dtype = meta["dtype"]
                if dtype == "F32" and len(raw) >= 4:
                    out[key] = struct.unpack("<f", raw[:4])[0]
                elif dtype == "F16" and len(raw) >= 2:
                    out[key] = float(struct.unpack("<e", raw[:2])[0])
                elif dtype == "BF16" and len(raw) >= 2:
                    bits = struct.unpack("<H", raw[:2])[0] << 16
                    out[key] = struct.unpack("<f", struct.pack("<I", bits))[0]
    return out


def has_weight_files(model_dir: pathlib.Path) -> bool:
    return bool(list_safetensor_shards(model_dir))


def resolve_model_directory(model_spec: str, allow_download: bool) -> pathlib.Path:
    local = pathlib.Path(model_spec).expanduser()
    if local.exists():
        return local.resolve()
    slug = "models--" + model_spec.replace("/", "--")
    cache_snaps = sorted(glob.glob(str(pathlib.Path.home() / ".cache/huggingface/hub" / slug / "snapshots" / "*")))
    for snap_str in reversed(cache_snaps):
        snap = pathlib.Path(snap_str).resolve()
        if has_weight_files(snap):
            return snap
    if not allow_download:
        raise FileNotFoundError(
            f"Complete checkpoint with .safetensors weights for '{model_spec}' not found locally or in ~/.cache/huggingface/hub (pass --download to fetch)"
        )
    from huggingface_hub import snapshot_download  # type: ignore

    return pathlib.Path(snapshot_download(repo_id=model_spec)).resolve()


def inspect_checkpoint(model_dir: pathlib.Path) -> dict[str, Any]:
    config_path = model_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.json in {model_dir}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    preproc_path = model_dir / "preprocessor_config.json"
    preproc = json.loads(preproc_path.read_text(encoding="utf-8")) if preproc_path.exists() else {}
    shards = list_safetensor_shards(model_dir)
    total_bytes = sum(os.path.getsize(os.path.realpath(p)) for p in shards)
    scalars = read_safetensors_scalars(model_dir, ("logit_scale", "logit_bias"))
    return {
        "directory": str(model_dir),
        "model_type": config.get("model_type", ""),
        "shard_count": len(shards),
        "weight_mib": round(total_bytes / (1024.0 * 1024.0), 2),
        "image_processor_type": preproc.get("image_processor_type"),
        "logit_scale": scalars.get("logit_scale"),
        "logit_bias": scalars.get("logit_bias"),
    }


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _read_lock_owner(lock_dir: pathlib.Path) -> str:
    try:
        return (lock_dir / "owner").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


@contextlib.contextmanager
def acquire_gpu_lock(
    lock_dir: pathlib.Path = GPU_LOCK_PATH,
    poll_interval_s: float = 0.5,
    timeout_s: float = 3600.0,
) -> Iterator[None]:
    pid_str = str(os.getpid())
    owner_path = lock_dir / "owner"
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            os.mkdir(lock_dir)
            try:
                owner_path.write_text(pid_str, encoding="utf-8")
            except OSError:
                try:
                    os.rmdir(lock_dir)
                except OSError:
                    pass
                raise
            break
        except FileExistsError:
            owner = _read_lock_owner(lock_dir)
            if owner.isdigit() and not _pid_is_alive(int(owner)):
                try:
                    if _read_lock_owner(lock_dir) == owner:
                        owner_path.unlink(missing_ok=True)
                        os.rmdir(lock_dir)
                except OSError:
                    pass
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for GPU lock at {lock_dir} (owner={owner or 'unknown'})"
                )
            time.sleep(poll_interval_s)
    try:
        yield
    finally:
        if _read_lock_owner(lock_dir) == pid_str:
            try:
                owner_path.unlink(missing_ok=True)
            except OSError:
                pass
            try:
                os.rmdir(lock_dir)
            except OSError:
                pass


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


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
        time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for Basalt serve at {base_url}")


def stop_server(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)


def post_embeddings(
    base_url: str,
    inputs: list[Any],
    timeout_s: float = 120.0,
) -> tuple[list[list[float]], float, dict[str, Any]]:
    payload = {"input": inputs}
    url = base_url.rstrip("/") + "/v1/embeddings"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    items = sorted(body["data"], key=lambda item: item["index"])
    vectors = [[float(v) for v in item["embedding"]] for item in items]
    return vectors, elapsed_ms, body.get("usage", {})


def fetch_server_stats(base_url: str) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/api/v1/stats", timeout=5.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {}


def compute_torch_reference(
    model_dir: pathlib.Path,
    samples: list[SyntheticSample],
    is_dinov3: bool,
) -> dict[str, Any]:
    import io
    import torch  # type: ignore
    from PIL import Image  # type: ignore
    from transformers import AutoImageProcessor, AutoModel, AutoProcessor  # type: ignore

    pil_images = [Image.open(io.BytesIO(s.png_bytes)).convert("RGB") for s in samples]
    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True)
    model.eval()
    with torch.no_grad():
        if is_dinov3:
            processor = AutoImageProcessor.from_pretrained(str(model_dir), local_files_only=True)
            inputs = processor(images=pil_images, return_tensors="pt")
            outputs = model(**inputs)
            pooled = outputs.pooler_output.float()
            img_vecs = torch.nn.functional.normalize(pooled, p=2, dim=-1).cpu().tolist()
            return {"image_vectors": img_vecs, "text_vectors": []}
        processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
        img_inputs = processor(images=pil_images, return_tensors="pt")
        img_feats = model.get_image_features(**img_inputs)
        if hasattr(img_feats, "pooler_output"):
            img_feats = img_feats.pooler_output
        img_vecs = torch.nn.functional.normalize(img_feats.float(), p=2, dim=-1).cpu().tolist()

        text_max_length = int(
            getattr(getattr(model.config, "text_config", None), "max_position_embeddings", 64) or 64
        )
        txt_inputs = processor(
            text=[s.prompt for s in samples],
            padding="max_length",
            max_length=text_max_length,
            truncation=True,
            return_tensors="pt",
        )
        txt_feats = model.get_text_features(**txt_inputs)
        if hasattr(txt_feats, "pooler_output"):
            txt_feats = txt_feats.pooler_output
        txt_vecs = torch.nn.functional.normalize(txt_feats.float(), p=2, dim=-1).cpu().tolist()
        return {"image_vectors": img_vecs, "text_vectors": txt_vecs}


def summarize_parity(basalt_vecs: list[list[float]], ref_vecs: list[list[float]]) -> dict[str, Any]:
    cosines = [cosine_similarity(a, b) for a, b in zip(basalt_vecs, ref_vecs)]
    max_abs = [
        max(abs(float(x) - float(y)) for x, y in zip(a, b))
        for a, b in zip(basalt_vecs, ref_vecs)
    ]
    return {
        "count": len(cosines),
        "min_cosine": round(min(cosines), 6) if cosines else None,
        "mean_cosine": round(sum(cosines) / len(cosines), 6) if cosines else None,
        "max_abs_diff": round(max(max_abs), 6) if max_abs else None,
    }


def evaluate_live_endpoint(
    base_url: str,
    model_name: str,
    model_dir: pathlib.Path,
    samples: list[SyntheticSample],
    is_dinov3: bool,
    run_reference: bool,
    min_cosine_parity: float,
) -> dict[str, Any]:
    info = inspect_checkpoint(model_dir)
    image_inputs = [{"type": "image_url", "image_url": {"url": s.data_url}} for s in samples]
    img_vecs, img_batch_ms, img_usage = post_embeddings(base_url, image_inputs)
    single_latencies_ms: list[float] = []
    for inp in image_inputs:
        _, dt_ms, _ = post_embeddings(base_url, [inp])
        single_latencies_ms.append(dt_ms)
    repeat_vec, _, _ = post_embeddings(base_url, [image_inputs[0]])
    det_diff = max(abs(a - b) for a, b in zip(img_vecs[0], repeat_vec[0]))

    txt_vecs: list[list[float]] = []
    txt_batch_ms: float | None = None
    zero_shot: dict[str, Any] | None = None
    if not is_dinov3:
        txt_vecs, txt_batch_ms, _ = post_embeddings(base_url, [s.prompt for s in samples])
        scale = float(info["logit_scale"]) if info["logit_scale"] is not None else 0.0
        bias = float(info["logit_bias"]) if info["logit_bias"] is not None else 0.0
        zero_shot = evaluate_zero_shot(
            image_vectors=img_vecs,
            text_vectors=txt_vecs,
            labels=[s.label for s in samples],
            logit_scale=scale,
            logit_bias=bias,
        )
    all_vecs = img_vecs + txt_vecs
    norm_err = max((abs(l2_norm(v) - 1.0) for v in all_vecs), default=0.0)

    parity: dict[str, Any] = {"status": "skipped"}
    if run_reference:
        ref = compute_torch_reference(model_dir, samples, is_dinov3=is_dinov3)
        img_parity = summarize_parity(img_vecs, ref["image_vectors"])
        txt_parity = summarize_parity(txt_vecs, ref["text_vectors"]) if txt_vecs else None
        passed_img = (img_parity["min_cosine"] or 0.0) >= min_cosine_parity
        passed_txt = True if txt_parity is None else (txt_parity["min_cosine"] or 0.0) >= min_cosine_parity
        parity = {
            "status": "pass" if (passed_img and passed_txt) else "fail",
            "threshold": min_cosine_parity,
            "image": img_parity,
            "text": txt_parity,
        }

    stats = fetch_server_stats(base_url)
    return {
        "model": model_name,
        "kind": "dinov3" if is_dinov3 else "siglip2",
        "checkpoint": info,
        "embedding_dim": len(img_vecs[0]) if img_vecs else 0,
        "prompt_tokens": img_usage.get("prompt_tokens", 0),
        "max_l2_norm_error": round(norm_err, 6),
        "determinism_max_abs_diff": round(det_diff, 7),
        "image_batch_ms": round(img_batch_ms, 2),
        "image_mean_ms": round(sum(single_latencies_ms) / max(1, len(single_latencies_ms)), 2),
        "text_batch_ms": round(txt_batch_ms, 2) if txt_batch_ms is not None else None,
        "zero_shot": zero_shot,
        "parity": parity,
        "server_stats": stats,
    }


def run_with_spawned_server(
    basalt_bin: str,
    model_name: str,
    model_dir: pathlib.Path,
    port: int,
    samples: list[SyntheticSample],
    is_dinov3: bool,
    run_reference: bool,
    min_cosine_parity: float,
) -> dict[str, Any]:
    base_url = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory(prefix="basalt-vision-gate-") as tmpdir:
        log_path = pathlib.Path(tmpdir) / "basalt_serve.log"
        stub_model_path = pathlib.Path(tmpdir) / "no_chat_model_stub"
        cmd = [
            basalt_bin,
            "serve",
            "--model-path",
            str(stub_model_path),
            "--embedding-model",
            str(model_dir),
            "--port",
            str(port),
            "--no-model-probe",
        ]
        with log_path.open("wb") as log_file:
            proc = subprocess.Popen(cmd, stdout=log_file, stderr=log_file)
            try:
                wait_for_server(base_url, proc)
                return evaluate_live_endpoint(
                    base_url=base_url,
                    model_name=model_name,
                    model_dir=model_dir,
                    samples=samples,
                    is_dinov3=is_dinov3,
                    run_reference=run_reference,
                    min_cosine_parity=min_cosine_parity,
                )
            except Exception as exc:
                stop_server(proc)
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                raise RuntimeError(f"{exc}\n--- Basalt serve log tail ---\n{tail}") from exc
            finally:
                stop_server(proc)


def render_markdown_table(results: list[dict[str, Any]]) -> str:
    lines = [
        "### Standalone Vision Embeddings Gate C (#827)",
        "",
        "| Model | Kind | Dim | Weights (MiB) | Img Mean (ms) | Txt Batch (ms) | Img Cos Parity | Txt Cos Parity | Zero-Shot Top-1 | Max Norm Err |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for res in results:
        parity = res.get("parity", {})
        img_cos = parity.get("image", {}).get("min_cosine") if isinstance(parity.get("image"), dict) else None
        txt_cos = parity.get("text", {}).get("min_cosine") if isinstance(parity.get("text"), dict) else None
        zs = res.get("zero_shot")
        zs_str = f"{zs['correct']}/{zs['total']} ({zs['top1_accuracy'] * 100:.1f}%)" if zs else "—"
        txt_ms = f"{res['text_batch_ms']:.1f}" if res.get("text_batch_ms") is not None else "—"
        img_cos_str = f"{img_cos:.5f}" if img_cos is not None else parity.get("status", "—")
        txt_cos_str = f"{txt_cos:.5f}" if txt_cos is not None else ("—" if res["kind"] == "dinov3" else parity.get("status", "—"))
        lines.append(
            f"| `{res['model']}` | `{res['kind']}` | {res['embedding_dim']} | "
            f"{res['checkpoint']['weight_mib']:.1f} | {res['image_mean_ms']:.1f} | {txt_ms} | "
            f"{img_cos_str} | {txt_cos_str} | {zs_str} | {res['max_l2_norm_error']:.2e} |"
        )
    return "\n".join(lines)


def result_failures(res: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if res.get("parity", {}).get("status") == "fail":
        reasons.append("parity_fail")
    non_finite = res.get("server_stats", {}).get("total_non_finite_count", 0)
    if isinstance(non_finite, (int, float)) and non_finite > 0:
        reasons.append(f"total_non_finite_count={non_finite}")
    norm_err = res.get("max_l2_norm_error", 0.0)
    if not isinstance(norm_err, (int, float)) or not math.isfinite(norm_err) or norm_err > MAX_L2_NORM_ERROR:
        reasons.append(f"max_l2_norm_error={norm_err}")
    return reasons


def run_self_test() -> int:
    samples = build_synthetic_dataset(size=32)
    assert len(samples) == 6
    for s in samples:
        assert s.png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        assert s.data_url.startswith("data:image/png;base64,")

    eye = [[1.0 if i == j else 0.0 for j in range(6)] for i in range(6)]
    zs = evaluate_zero_shot(eye, eye, [s.label for s in samples], logit_scale=math.log(10.0), logit_bias=-1.0)
    assert zs["top1_accuracy"] == 1.0
    assert zs["correct"] == 6
    assert zs["samples"][0]["target_prob"] > 0.999

    with tempfile.TemporaryDirectory(prefix="basalt-vision-selftest-") as tmpdir:
        model_dir = pathlib.Path(tmpdir)
        (model_dir / "config.json").write_text(json.dumps({"model_type": "siglip"}), encoding="utf-8")
        (model_dir / "preprocessor_config.json").write_text(
            json.dumps({"image_processor_type": "SiglipImageProcessor"}), encoding="utf-8"
        )
        hdr = json.dumps(
            {
                "logit_scale": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
                "logit_bias": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]},
            }
        ).encode("utf-8")
        sf_bytes = struct.pack("<Q", len(hdr)) + hdr + struct.pack("<ff", 2.5, -10.0)
        shards_dir = model_dir / "shards"
        shards_dir.mkdir(parents=True, exist_ok=True)
        (shards_dir / "part-00001.safetensors").write_bytes(sf_bytes)
        (model_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"logit_scale": "shards/part-00001.safetensors", "logit_bias": "shards/part-00001.safetensors"}}),
            encoding="utf-8",
        )
        assert has_weight_files(model_dir)
        scalars = read_safetensors_scalars(model_dir, ("logit_scale", "logit_bias"))
        assert abs(scalars["logit_scale"] - 2.5) < 1e-5
        assert abs(scalars["logit_bias"] - (-10.0)) < 1e-5
        info = inspect_checkpoint(model_dir)
        assert info["shard_count"] == 1
        assert info["weight_mib"] >= 0.0

        incomplete_dir = pathlib.Path(tmpdir) / "incomplete"
        incomplete_dir.mkdir()
        (incomplete_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"a": "shards/missing.safetensors"}}),
            encoding="utf-8",
        )
        assert not has_weight_files(incomplete_dir)

        dead_proc = subprocess.Popen([sys.executable, "-c", "pass"])
        dead_proc.wait()
        stale_lock = pathlib.Path(tmpdir) / "gpu.lock"
        stale_lock.mkdir()
        (stale_lock / "owner").write_text(str(dead_proc.pid), encoding="utf-8")
        with acquire_gpu_lock(lock_dir=stale_lock, poll_interval_s=0.05, timeout_s=2.0):
            assert _read_lock_owner(stale_lock) == str(os.getpid())
        assert not stale_lock.exists()

        label_by_url = {s.data_url: idx for idx, s in enumerate(samples)}
        label_by_prompt = {s.prompt: idx for idx, s in enumerate(samples)}

        class MockHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/api/v1/stats":
                    body = json.dumps({"active_requests": 0, "total_non_finite_count": 0}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                data = []
                for idx, item in enumerate(req["input"]):
                    if isinstance(item, dict):
                        cls_idx = label_by_url[item["image_url"]["url"]]
                    else:
                        cls_idx = label_by_prompt[item]
                    vec = l2_normalize([1.0 if j == cls_idx else 0.05 for j in range(6)])
                    data.append({"object": "embedding", "index": idx, "embedding": vec})
                body = json.dumps({"object": "list", "data": data, "model": "mock-siglip2", "usage": {"prompt_tokens": 12}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            res = evaluate_live_endpoint(
                base_url=f"http://127.0.0.1:{port}",
                model_name="mock/siglip2-self-test",
                model_dir=model_dir,
                samples=samples,
                is_dinov3=False,
                run_reference=False,
                min_cosine_parity=DEFAULT_MIN_COSINE_PARITY,
            )
        finally:
            server.shutdown()
            server.server_close()

        assert res["zero_shot"]["top1_accuracy"] == 1.0
        assert res["max_l2_norm_error"] < 1e-5
        assert res["determinism_max_abs_diff"] == 0.0
        assert result_failures(res) == []
        assert result_failures({**res, "server_stats": {"total_non_finite_count": 2}})
        assert result_failures({**res, "max_l2_norm_error": 2e-3})
        table = render_markdown_table([res])
        assert "mock/siglip2-self-test" in table
        assert "6/6 (100.0%)" in table

    print("SELF-TEST PASS: PNG encoder, safetensors subdir shards/scalars, GPU lock, failure gates, zero-shot math, mock /v1/embeddings flow, and Markdown report verified.")
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate C benchmark & parity harness for DINOv3 and SigLIP 2 (#827)")
    parser.add_argument("--model", default=DEFAULT_SIGLIP2_MODEL, help="SigLIP 2 HF repo ID or local path")
    parser.add_argument("--dinov3-model", default=None, help="Optional DINOv3 HF repo ID or local path")
    parser.add_argument("--basalt-bin", default=".build/release/Basalt", help="Path to Basalt binary")
    parser.add_argument("--base-url", default=None, help="Attach to an already running Basalt server URL")
    parser.add_argument("--port", type=int, default=0, help="Port for spawned Basalt serve (0 = auto free port)")
    parser.add_argument("--download", action="store_true", help="Download missing HF checkpoints via huggingface_hub")
    parser.add_argument("--no-reference", action="store_true", help="Skip PyTorch/transformers cosine parity check")
    parser.add_argument("--min-cosine-parity", type=float, default=DEFAULT_MIN_COSINE_PARITY, help="Minimum cosine parity vs reference")
    parser.add_argument("--image-size", type=int, default=224, help="Synthetic probe image edge length")
    parser.add_argument("--output-json", default=None, help="Optional path to write JSON benchmark report")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved plan without starting server or GPU")
    parser.add_argument("--self-test", action="store_true", help="Run offline self-test of all harness components")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.self_test:
        return run_self_test()

    samples = build_synthetic_dataset(size=args.image_size)
    targets: list[tuple[str, bool]] = [(args.model, False)]
    if args.dinov3_model:
        targets.append((args.dinov3_model, True))

    if args.dry_run:
        plan: list[dict[str, Any]] = []
        for spec, is_dino in targets:
            entry: dict[str, Any] = {"model": spec, "kind": "dinov3" if is_dino else "siglip2"}
            try:
                resolved = resolve_model_directory(spec, allow_download=False)
                entry["cached"] = True
                entry["checkpoint"] = inspect_checkpoint(resolved)
            except FileNotFoundError as exc:
                entry["cached"] = False
                entry["note"] = str(exc)
            plan.append(entry)
        payload = {
            "dry_run": True,
            "samples": [s.label for s in samples],
            "min_cosine_parity": args.min_cosine_parity,
            "run_reference": not args.no_reference,
            "targets": plan,
        }
        print(json.dumps(payload, indent=2))
        return 0

    results: list[dict[str, Any]] = []
    for spec, is_dino in targets:
        model_dir = resolve_model_directory(spec, allow_download=args.download)
        with acquire_gpu_lock():
            if args.base_url:
                res = evaluate_live_endpoint(
                    base_url=args.base_url,
                    model_name=spec,
                    model_dir=model_dir,
                    samples=samples,
                    is_dinov3=is_dino,
                    run_reference=not args.no_reference,
                    min_cosine_parity=args.min_cosine_parity,
                )
            else:
                port = args.port or pick_free_port()
                res = run_with_spawned_server(
                    basalt_bin=args.basalt_bin,
                    model_name=spec,
                    model_dir=model_dir,
                    port=port,
                    samples=samples,
                    is_dinov3=is_dino,
                    run_reference=not args.no_reference,
                    min_cosine_parity=args.min_cosine_parity,
                )
        results.append(res)

    print(render_markdown_table(results))
    if args.output_json:
        out_path = pathlib.Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")

    failed = {r["model"]: reasons for r in results if (reasons := result_failures(r))}
    if failed:
        for model, reasons in failed.items():
            print(f"GATE FAIL [{model}]: {', '.join(reasons)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
