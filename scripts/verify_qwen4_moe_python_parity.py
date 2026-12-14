#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path
import sys

try:
    import torch
    import torch.nn.functional as F
    from safetensors.torch import save_file
except ImportError as exc:
    sys.stderr.write(f"Missing dependency ({exc}); install torch and safetensors.\n")
    sys.exit(2)

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _build_layer_multipliers(unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int) -> torch.Tensor:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return torch.tensor(multipliers, dtype=torch.long)


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def _qwen4_rms_norm(x: torch.Tensor, weight: torch.Tensor, group_size: int | None, eps: float) -> torch.Tensor:
    fp = x.float()
    if group_size is not None:
        prefix = list(fp.shape[:-1])
        groups = fp.shape[-1] // group_size
        fp = fp.reshape(*prefix, groups, group_size)
        inv = torch.rsqrt((fp * fp).mean(dim=-1, keepdim=True) + eps)
        fp = (fp * inv).reshape(x.shape)
    else:
        inv = torch.rsqrt((fp * fp).mean(dim=-1, keepdim=True) + eps)
        fp = fp * inv
    return (fp * (1.0 + weight.float())).to(x.dtype)


def _shift_right_ignore_eos(token_ids: torch.Tensor, shift: int, eos_id: int) -> torch.Tensor:
    if shift == 0:
        return token_ids
    batch_size, seq_len = token_ids.shape
    positions = torch.arange(seq_len, dtype=torch.long)
    eos_positions = torch.where(token_ids == eos_id, positions, -1)
    prev_eos_incl = torch.cummax(eos_positions, dim=1).values
    prev_eos = torch.cat([torch.full((batch_size, 1), -1, dtype=torch.long), prev_eos_incl[:, :-1]], dim=1)
    segment_start = prev_eos + 1
    pos_in_seg = positions.unsqueeze(0) - segment_start
    src_pos = positions - shift
    gather_pos = src_pos.clamp_min(0).unsqueeze(0).expand(batch_size, -1)
    shifted = token_ids.gather(dim=1, index=gather_pos)
    valid = (pos_in_seg >= shift) & (src_pos.unsqueeze(0) >= 0)
    return torch.where(valid, shifted, torch.full_like(shifted, eos_id))


def generate_fixture(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1205)

    cfg = {
        "model_type": "qwen4_moe_text",
        "vocab_size": 256,
        "eos_token_id": 255,
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "output_gate_type": "sigmoid",
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "hc_count": 4,
        "hc_lowrank": 64,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 32,
        "indexer_budget": 8,
        "indexer_compress_ratio": 2,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "norm_topk_prob": True,
        "decoder_sparse_step": 1,
        "ple_layer_ids": [2],
        "ple_embed_dim": 256,
        "ngram_vocab_size_base": 31,
        "make_ngram_vocab_size_divisible_by": 16,
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "split_ngram_parts": 4,
        "ple_conv_kernel_size": 4,
        "seed": 1234,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 2],
            "mrope_interleaved": True,
        },
    }
    (output_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    hidden = cfg["hidden_size"]
    hc_count = cfg["hc_count"]
    hc_hidden = hc_count * hidden
    ple_dim = cfg["ple_embed_dim"]
    ngram_size = cfg["ngram_size"]
    heads_per_ngram = cfg["heads_per_ngram"]
    total_heads = (ngram_size - 1) * heads_per_ngram
    head_dim = ple_dim // total_heads
    eos_id = cfg["eos_token_id"]

    head_sizes = [_find_nth_prime_after(cfg["ngram_vocab_size_base"] - 1, i + 1) for i in range(total_heads)]
    head_offsets = []
    running = 0
    for s in head_sizes:
        head_offsets.append(running)
        running += s
    padded_vocab = math.ceil(running / cfg["make_ngram_vocab_size_divisible_by"]) * cfg["make_ngram_vocab_size_divisible_by"]
    multipliers = _build_layer_multipliers(cfg["vocab_size"], ngram_size, 0, cfg["seed"])

    ngram_table = torch.randn(padded_vocab, head_dim, dtype=torch.float32) * 0.1
    key_proj_w = torch.randn(hc_hidden, ple_dim, dtype=torch.float32) * 0.05
    value_proj_w = torch.randn(hidden, ple_dim, dtype=torch.float32) * 0.05
    norm_key_w = torch.randn(hc_hidden, dtype=torch.float32) * 0.1
    norm_query_w = torch.randn(hc_hidden, dtype=torch.float32) * 0.1
    norm_conv_w = torch.randn(hc_hidden, dtype=torch.float32) * 0.1
    conv1d_w = torch.randn(hc_hidden, 1, cfg["ple_conv_kernel_size"], dtype=torch.float32) * 0.1

    input_ids = torch.tensor([[5, 19, eos_id, 41, 7, 128, 3, eos_id, 22]], dtype=torch.long)
    hyper_in = torch.randn(1, input_ids.shape[1], hc_hidden, dtype=torch.float32) * 0.2

    context_len = ngram_size - 1
    prev_ctx = torch.full((1, context_len), eos_id, dtype=torch.long)
    token_history = torch.cat([prev_ctx, input_ids], dim=-1)
    shifted = [_shift_right_ignore_eos(token_history, s, eos_id) for s in range(ngram_size)]
    blocks = []
    for ngram in range(2, ngram_size + 1):
        start_idx = (ngram - 2) * heads_per_ngram
        end_idx = start_idx + heads_per_ngram
        mixed = shifted[0] * multipliers[0]
        for pos in range(1, ngram):
            mixed = torch.bitwise_xor(mixed, shifted[pos] * multipliers[pos])
        sizes_t = torch.tensor(head_sizes[start_idx:end_idx], dtype=torch.long).view(1, 1, -1)
        offsets_t = torch.tensor(head_offsets[start_idx:end_idx], dtype=torch.long).view(1, 1, -1)
        blocks.append(torch.remainder(mixed.unsqueeze(-1), sizes_t) + offsets_t)
    ngram_ids = torch.cat(blocks, dim=-1)[:, -input_ids.shape[1] :]
    embeds = F.embedding(ngram_ids, ngram_table).flatten(-2)

    key = _qwen4_rms_norm(F.linear(embeds, key_proj_w), norm_key_w, hidden, cfg["rms_norm_eps"]).unflatten(-1, (hc_count, hidden))
    value = F.linear(embeds, value_proj_w)
    query = _qwen4_rms_norm(hyper_in, norm_query_w, hidden, cfg["rms_norm_eps"]).unflatten(-1, (hc_count, hidden))
    gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(hidden)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gated = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
    conv_in = _qwen4_rms_norm(gated, norm_conv_w, hidden, cfg["rms_norm_eps"]).transpose(1, 2)
    pad_len = (cfg["ple_conv_kernel_size"] - 1) * ngram_size
    conv_padded = F.pad(conv_in, (pad_len, 0))
    conv_out = F.silu(F.conv1d(conv_padded, conv1d_w, dilation=ngram_size, groups=hc_hidden)).transpose(1, 2)
    ple_output = gated + conv_out

    weights = {
        "model.language_model.embed_tokens.weight": torch.zeros(cfg["vocab_size"], hidden, dtype=torch.float32),
        "lm_head.weight": torch.zeros(cfg["vocab_size"], hidden, dtype=torch.float32),
        "model.language_model.hyper_connection_mixer.hc_norm.weight": torch.zeros(hc_hidden, dtype=torch.float32),
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": torch.zeros(cfg["hc_lowrank"], hc_hidden, dtype=torch.float32),
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": torch.zeros(hc_hidden, cfg["hc_lowrank"], dtype=torch.float32),
        "model.language_model.layers.1.ple.key_proj.weight": key_proj_w,
        "model.language_model.layers.1.ple.value_proj.weight": value_proj_w,
        "model.language_model.layers.1.ple.norm_key.weight": norm_key_w,
        "model.language_model.layers.1.ple.norm_query.weight": norm_query_w,
        "model.language_model.layers.1.ple.norm_conv.weight": norm_conv_w,
        "model.language_model.layers.1.ple.conv1d.weight": conv1d_w,
        "model.language_model.layers.1.ple.ple_embedding.layer_multipliers": multipliers,
    }
    shard_rows = padded_vocab // cfg["split_ngram_parts"]
    for idx in range(cfg["split_ngram_parts"]):
        start = idx * shard_rows
        end = padded_vocab if idx == cfg["split_ngram_parts"] - 1 else start + shard_rows
        weights[f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{idx}.weight"] = ngram_table[start:end].contiguous()

    save_file(weights, str(output_dir / "model.safetensors"))
    save_file(
        {
            "input_ids": input_ids.to(torch.int32),
            "hyper_in": hyper_in.contiguous(),
            "ple_output": ple_output.contiguous(),
        },
        str(output_dir / "golden.safetensors"),
    )
    print(f"Wrote Qwen4-MoE PyTorch parity fixture to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Qwen4-MoE PyTorch PLE parity fixture for BASALT_QWEN4_MOE_PARITY_DIR")
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    generate_fixture(args.output_dir)


if __name__ == "__main__":
    main()
