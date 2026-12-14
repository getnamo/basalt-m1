#!/usr/bin/env python3
"""Generate deterministic PyTorch Qwen4 reference fixtures for BASALT_QWEN4_PARITY_DIR."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers.models.qwen4 import Qwen4ForCausalLM, Qwen4TextConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PyTorch Qwen4 reference logits for Basalt parity testing.")
    parser.add_argument("output_dir", type=Path, help="Directory to write config.json, weights.safetensors, inputs.json, expected_logits.safetensors")
    parser.add_argument("--seed", type=int, default=1084)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    config = Qwen4TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
        hc_count=4,
        hc_lowrank=64,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=8,
        indexer_compress_ratio=2,
        tie_word_embeddings=False,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 2],
            "mrope_interleaved": True,
        },
    )
    model = Qwen4ForCausalLM(config).eval().to(torch.float32)

    input_ids = torch.tensor([[1, 5, 19, 42, 7, 13, 99, 21, 8, 64, 3, 17, 55, 11]], dtype=torch.long)
    with torch.no_grad():
        logits = model(input_ids=input_ids, use_cache=False).logits

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config.to_json_file(args.output_dir / "config.json")
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(args.output_dir / "weights.safetensors"))
    save_file({"logits": logits.detach().cpu().contiguous()}, str(args.output_dir / "expected_logits.safetensors"))
    (args.output_dir / "inputs.json").write_text(json.dumps(input_ids[0].tolist()))
    print(f"Wrote PyTorch Qwen4 parity fixture to {args.output_dir} (logits shape {list(logits.shape)})")


if __name__ == "__main__":
    main()
