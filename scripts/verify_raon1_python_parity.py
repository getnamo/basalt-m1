#!/usr/bin/env python3
"""Export Raon-1 Python MLX reference inputs, per-layer activations, and logits for Swift parity checks."""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import mlx.core as mx


DEFAULT_MODEL = "KRAFTON/Raon-1-nano-mlx"
DEFAULT_PROMPT_TOKENS = [1, 42, 17, 101, 200, 7, 88, 13]
GREEDY_DECODE_COUNT = 8


def warn_if_legacy_mlx() -> None:
    parts = []
    for piece in mx.__version__.split(".")[:3]:
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    if tuple(parts) < (0, 32, 4):
        print(
            f"warning: mlx {mx.__version__} has a bfloat16 load_vector accumulation bug in qmv_quad (fixed in mlx>=0.32.4 / mlx-swift 0.33.0)",
            file=sys.stderr,
        )


def resolve_snapshot(model_ref: str, local_only: bool) -> Path:
    direct = Path(model_ref).expanduser()
    if direct.is_dir():
        return direct.resolve()
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / ("models--" + model_ref.replace("/", "--"))
    ref_main = hub_dir / "refs" / "main"
    if ref_main.is_file():
        rev = ref_main.read_text(encoding="utf-8").strip()
        snap = hub_dir / "snapshots" / rev
        if snap.is_dir():
            return snap.resolve()
    if local_only:
        raise FileNotFoundError(f"Local snapshot for {model_ref!r} not found in {hub_dir}")
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_ref)).resolve()


def import_raon_module(snapshot_dir: Path):
    model_file = snapshot_dir / "raon_mlx_model.py"
    if not model_file.is_file():
        raise FileNotFoundError(f"Expected raon_mlx_model.py in {snapshot_dir}")
    spec = importlib.util.spec_from_file_location("raon_mlx_model_ref", model_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {model_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_synthetic_config(base_config: dict) -> dict:
    model_type = base_config.get("model_type", "raon1_nano")
    is_nano = model_type == "raon1_nano"
    cfg = {
        "model_type": model_type,
        "vocab_size": 256,
        "hidden_size": 64,
        "num_hidden_layers": 2 if is_nano else 3,
        "num_attention_heads": 4,
        "head_dim": 16,
        "intermediate_size": 128,
        "rms_norm_eps": base_config.get("rms_norm_eps", 1e-6 if is_nano else 1e-5),
        "tie_word_embeddings": bool(base_config.get("tie_word_embeddings", is_nano)),
        "max_position_embeddings": 256,
        "q_lora_rank": 32,
        "kv_lora_rank": 32,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 8,
        "v_head_dim": 16,
        "mla_use_nope": True,
        "mla_use_output_gate": True,
        "raon_mhc_streams": 4,
        "rda_decay_rank": 16,
        "num_nextn_predict_layers": 0,
        "rda_config": {
            "num_heads": 2,
            "head_dim": 32,
            "conv_kernel_size": 4,
            "full_rank_gate": True,
            "gate_lower_bound": -5.0,
            "rda_layers": [1] if is_nano else [1, 2],
            "mla_layers": [2] if is_nano else [3],
        },
    }
    if is_nano:
        cfg.update(
            {
                "hidden_act": "silu",
                "per_layer_embedding_dim": 32,
                "per_layer_embedding_layout_version": 2,
                "ple_norm_backend": "eager",
            }
        )
    else:
        cfg.update(
            {
                "hidden_act": "situ",
                "activation_situ_beta": 4.0,
                "activation_situ_linear_beta": 25.0,
                "first_k_dense_replace": 1,
                "moe_layer_freq": 1,
                "num_experts": 4,
                "num_experts_per_token": 2,
                "moe_intermediate_size": 32,
                "num_shared_experts": 1,
                "moe_router_activation_func": "sigmoid",
                "moe_renormalize": True,
                "routed_scaling_factor": 1.0,
                "raon_merged_gate_up": True,
                "reasoning_effort_steering": {
                    "alpha": {"none": 0, "low": 0.3, "medium": 0.1, "high": 0.05, "xhigh": 0.02, "max": 0},
                    "default": "high",
                    "layers": [2],
                },
            }
        )
    return cfg


def seed_zero_params(model, seed: int) -> None:
    from mlx.utils import tree_flatten, tree_unflatten

    mx.random.seed(seed)
    suffixes = (
        "phi_pre",
        "phi_post",
        "res.phi_z",
        "res.b_z",
        "res.eta",
        "b_pre",
        "b_post",
        "A_log",
        "dt_bias",
        "qkv_conv1d.weight",
        "gate.weight",
        "e_score_correction_bias",
        "reasoning_effort_steering",
    )
    updated = []
    for k, v in tree_flatten(model.parameters()):
        if any(k.endswith(s) for s in suffixes):
            updated.append((k, (mx.random.normal(v.shape) * 0.25).astype(v.dtype)))
    if updated:
        model.update(tree_unflatten(updated))
        mx.eval(model.parameters())


def load_real_model(snapshot_dir: Path, mod):
    shards = sorted(snapshot_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(
            f"No .safetensors weight shards in {snapshot_dir}; download weights or pass --synthetic-tiny"
        )
    config = json.loads((snapshot_dir / "config.json").read_text(encoding="utf-8"))
    if hasattr(mod, "load_model") and config.get("model_type") == "raon1_nano":
        model = mod.load_model(snapshot_dir)
    else:
        import mlx_lm

        model, _ = mlx_lm.load(str(snapshot_dir), trust_remote_code=True)
    model.eval()
    return model, config


def load_synthetic_model(snapshot_dir: Path, mod, seed: int):
    base_config = json.loads((snapshot_dir / "config.json").read_text(encoding="utf-8"))
    config = make_synthetic_config(base_config)
    mx.random.seed(seed)
    args = mod.ModelArgs.from_hf(config) if hasattr(mod.ModelArgs, "from_hf") else mod.ModelArgs.from_dict(config)
    model = mod.Model(args)
    seed_zero_params(model, seed + 1)
    model.eval()
    mx.eval(model.parameters())
    return model, config


def topk_desc(logits_2d: mx.array, k: int = 10):
    f32 = logits_2d.astype(mx.float32)
    idx = mx.argsort(-f32, axis=-1)[..., :k].astype(mx.int32)
    vals = mx.take_along_axis(f32, idx, axis=-1)
    return idx, vals


def install_layer_taps(model, bucket: dict, prefix: str):
    restorers = []
    is_nano = hasattr(model.model, "per_layer_inputs")
    for idx, layer in enumerate(model.layers):
        if is_nano:
            gate = layer.per_layer_input_gate
            orig_cls = gate.__class__

            def make_nano_cls(base_cls, layer_idx):
                class TapGate(base_cls):
                    def __call__(self, streams, layer_input):
                        out = super().__call__(streams, layer_input)
                        bucket[f"layer.{layer_idx}.{prefix}_hidden"] = out.astype(mx.float32).mean(axis=2)
                        return out

                return TapGate

            gate.__class__ = make_nano_cls(orig_cls, idx)
            restorers.append((gate, orig_cls))
        else:
            orig_cls = layer.__class__

            def make_mini_cls(base_cls, layer_idx):
                class TapLayer(base_cls):
                    def __call__(self, stream, mask=None, cache=None, alpha=None):
                        out = super().__call__(stream, mask, cache, alpha)
                        bucket[f"layer.{layer_idx}.{prefix}_hidden"] = out.astype(mx.float32).mean(axis=2)
                        return out

                return TapLayer

            layer.__class__ = make_mini_cls(orig_cls, idx)
            restorers.append((layer, orig_cls))

    norm = model.model.norm
    orig_norm_cls = norm.__class__

    class TapNorm(orig_norm_cls):
        def __call__(self, x):
            out = super().__call__(x)
            bucket[f"final_norm.{prefix}_hidden"] = out.astype(mx.float32)
            return out

    norm.__class__ = TapNorm
    restorers.append((norm, orig_norm_cls))
    return restorers


def restore_classes(restorers) -> None:
    for obj, orig_cls in restorers:
        obj.__class__ = orig_cls


def capture_hidden_taps(model, x_prompt: mx.array, x_decode1: mx.array, reasoning_effort: str | None) -> dict:
    activations = {}
    prev_fused = getattr(model.args, "raon_fused_mhc_decode", False)
    if hasattr(model.args, "raon_fused_mhc_decode"):
        model.args.raon_fused_mhc_decode = False
    try:
        tap_cache = model.make_cache()
        if reasoning_effort is not None and hasattr(model, "set_reasoning_effort"):
            model.set_reasoning_effort(tap_cache, reasoning_effort)
        r1 = install_layer_taps(model, activations, "prefill")
        try:
            tap_prefill = model(x_prompt, cache=tap_cache).astype(mx.float32)
            mx.eval(tap_prefill, *activations.values())
        finally:
            restore_classes(r1)

        r2 = install_layer_taps(model, activations, "decode1")
        try:
            tap_decode1 = model(x_decode1, cache=tap_cache).astype(mx.float32)[:, -1, :]
            mx.eval(tap_decode1, *activations.values())
        finally:
            restore_classes(r2)
    finally:
        if hasattr(model.args, "raon_fused_mhc_decode"):
            model.args.raon_fused_mhc_decode = prev_fused
    return activations


def run_capture(
    model,
    prompt_ids: list[int],
    greedy_steps: int,
    reasoning_effort: str | None = None,
    dump_hidden: bool = False,
):
    if greedy_steps < 0:
        raise ValueError(f"--decode-steps must be non-negative, got {greedy_steps}")
    x_prompt = mx.array([prompt_ids], dtype=mx.int32)
    cache = model.make_cache()
    if reasoning_effort is not None and hasattr(model, "set_reasoning_effort"):
        model.set_reasoning_effort(cache, reasoning_effort)
    prefill_logits = model(x_prompt, cache=cache).astype(mx.float32)
    mx.eval(prefill_logits, *[c.state for c in cache])

    prefill_last = prefill_logits[:, -1, :]
    prefill_last_top10_idx, prefill_last_top10_val = topk_desc(prefill_last, 10)
    first_tok = int(mx.argmax(prefill_last, axis=-1).item())

    x_decode1 = mx.array([[first_tok]], dtype=mx.int32)
    decode1_logits = model(x_decode1, cache=cache).astype(mx.float32)[:, -1, :]
    mx.eval(decode1_logits, *[c.state for c in cache])
    decode1_top10_idx, decode1_top10_val = topk_desc(decode1_logits, 10)

    greedy_tokens: list[int] = []
    if greedy_steps >= 1:
        greedy_tokens.append(first_tok)
    if greedy_steps >= 2:
        tok = int(mx.argmax(decode1_logits, axis=-1).item())
        greedy_tokens.append(tok)
        for _ in range(greedy_steps - 2):
            step_logits = model(mx.array([[tok]], dtype=mx.int32), cache=cache).astype(mx.float32)[:, -1, :]
            mx.eval(step_logits, *[c.state for c in cache])
            tok = int(mx.argmax(step_logits, axis=-1).item())
            greedy_tokens.append(tok)

    activations = capture_hidden_taps(model, x_prompt, x_decode1, reasoning_effort) if dump_hidden else {}

    inputs_dict = {
        "prompt_tokens": x_prompt,
        "decode_token": x_decode1,
    }
    first_alpha = next((c.alpha for c in cache if getattr(c, "alpha", None) is not None), None)
    if first_alpha is None and hasattr(model, "reasoning_effort_alpha"):
        first_alpha = mx.array([model.reasoning_effort_alpha(reasoning_effort)], dtype=mx.float32)
    if first_alpha is not None:
        inputs_dict["reasoning_effort_alpha"] = first_alpha.astype(mx.float32)
    greedy_arr = mx.array(greedy_tokens, dtype=mx.int32) if greedy_tokens else mx.zeros((0,), dtype=mx.int32)
    expected_dict = {
        "prefill_last_logits": prefill_last,
        "decode1_logits": decode1_logits,
        "prefill_last_top10_indices": prefill_last_top10_idx,
        "prefill_last_top10_values": prefill_last_top10_val,
        "decode1_top10_indices": decode1_top10_idx,
        "decode1_top10_values": decode1_top10_val,
        "greedy_next_tokens": greedy_arr,
        **activations,
    }
    mx.eval(*inputs_dict.values(), *expected_dict.values())
    return inputs_dict, expected_dict, greedy_tokens


def write_synthetic_tokenizer(out_dir: Path, vocab_size: int) -> None:
    eos_id = max(vocab_size - 1, 1)
    vocab = {"<unk>": 0}
    for idx in range(1, eos_id):
        token = chr(32 + idx) if idx < 96 else f"tok{idx}"
        if token in vocab:
            token = f"tok{idx}"
        vocab[token] = idx
    vocab["</s>"] = eos_id
    tokenizer = {
        "version": "1.0",
        "model": {"type": "BPE", "vocab": vocab, "merges": [], "unk_token": "<unk>"},
        "added_tokens": [
            {
                "id": eos_id,
                "content": "</s>",
                "special": True,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
            }
        ],
    }
    tokenizer_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}",
    }
    (out_dir / "tokenizer.json").write_text(json.dumps(tokenizer) + "\n", encoding="utf-8")
    (out_dir / "tokenizer_config.json").write_text(json.dumps(tokenizer_config, indent=2) + "\n", encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser(description="Generate Raon-1 Python MLX parity safetensors")
    p.add_argument("--model", default=DEFAULT_MODEL, help="HF repo ID or local snapshot path")
    p.add_argument("--output-dir", default="logs/raon1-python-parity", help="Directory for safetensors outputs")
    p.add_argument("--prompt", default=None, help="Optional text prompt (requires tokenizer in snapshot)")
    p.add_argument("--prompt-tokens", default=None, help="Comma-separated prompt token IDs")
    p.add_argument("--decode-steps", type=int, default=GREEDY_DECODE_COUNT, help="Greedy next tokens to record")
    p.add_argument("--reasoning-effort", default=None, help="Optional reasoning effort override for Raon-1-mini")
    p.add_argument("--local-only", action="store_true", help="Fail instead of downloading from HF Hub")
    p.add_argument("--synthetic-tiny", action="store_true", help="Build tiny synthetic model from raon_mlx_model.py")
    p.add_argument("--dump-hidden", action="store_true", help="Export per-layer prefill and decode1 hidden states")
    p.add_argument("--ops-reference", action="store_true", help="Disable custom fused decode kernels and merged decode projections to capture canonical MLX-ops reference")
    p.add_argument("--seed", type=int, default=42, help="PRNG seed for --synthetic-tiny")
    return p.parse_args()


def resolve_prompt_tokens(args, snapshot_dir: Path, vocab_size: int) -> list[int]:
    if args.prompt_tokens:
        tokens = [int(t.strip()) for t in args.prompt_tokens.split(",") if t.strip()]
    elif args.prompt:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(snapshot_dir), local_files_only=args.local_only)
        tokens = tok.encode(args.prompt)
    else:
        tokens = list(DEFAULT_PROMPT_TOKENS)
    if not tokens:
        raise ValueError("Prompt token list must not be empty")
    if any(t < 0 or t >= vocab_size for t in tokens):
        raise ValueError(f"Prompt tokens {tokens} out of bounds for vocab_size={vocab_size}")
    return tokens


def main() -> int:
    warn_if_legacy_mlx()
    args = parse_args()
    if args.ops_reference:
        os.environ["RAON_EXACT_KERNELS"] = "0"
    snapshot_dir = resolve_snapshot(args.model, args.local_only)
    mod = import_raon_module(snapshot_dir)
    if args.synthetic_tiny:
        model, config = load_synthetic_model(snapshot_dir, mod, args.seed)
    else:
        model, config = load_real_model(snapshot_dir, mod)

    if args.ops_reference:
        if hasattr(model, "args") and hasattr(model.args, "raon_fused_mhc_decode"):
            model.args.raon_fused_mhc_decode = False
        mod_globals = type(model).__init__.__globals__
        if "_DECODE_ROWS" in mod_globals:
            mod_globals["_DECODE_ROWS"] = 0
        if isinstance(mod_globals.get("_EXACT"), dict):
            mod_globals["_EXACT"]["on"] = False

    prompt_ids = resolve_prompt_tokens(args, snapshot_dir, int(config["vocab_size"]))
    inputs_dict, expected_dict, greedy = run_capture(
        model, prompt_ids, args.decode_steps, args.reasoning_effort, dump_hidden=args.dump_hidden
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs_path = out_dir / "inputs.safetensors"
    expected_path = out_dir / "expected_logits.safetensors"
    meta = {
        "model": args.model,
        "model_type": str(config.get("model_type", "")),
        "num_hidden_layers": str(config["num_hidden_layers"]),
        "mlx_version": mx.__version__,
        "ops_reference": "true" if args.ops_reference else "false",
    }
    mx.save_safetensors(str(inputs_path), inputs_dict, metadata=meta)
    mx.save_safetensors(str(expected_path), expected_dict, metadata=meta)

    if args.synthetic_tiny:
        from mlx.utils import tree_flatten

        vocab_size = int(config["vocab_size"])
        (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        mx.save_safetensors(str(out_dir / "model.safetensors"), dict(tree_flatten(model.parameters())))
        write_synthetic_tokenizer(out_dir, vocab_size)

    print(f"Saved {inputs_path} and {expected_path}")
    print(f"model_type={config.get('model_type')} layers={config['num_hidden_layers']} greedy_next_tokens={greedy}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
