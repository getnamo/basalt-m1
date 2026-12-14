"""Count packed bytes and useful matrix-vector work for one short-context Qwen4 token."""
import argparse
import collections
import json
import math
from pathlib import Path


def census(path):
    config = json.loads((path / "config.json").read_text())
    text = config.get("text_config", config)
    top_k = text["num_experts_per_tok"]
    modules = config["macaq_quantization"]["modules"]
    byte_counts = collections.Counter()
    macs = collections.Counter()
    for shard in sorted(path.glob("*.safetensors")):
        with shard.open("rb") as handle:
            header = json.loads(handle.read(int.from_bytes(handle.read(8), "little")))
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            start, end = tensor["data_offsets"]
            shape = tensor["shape"]
            module, _, part = name.rpartition(".")
            if ".switch_mlp." in name:
                assert shape[0] == text["num_experts"]
                group, rows, count = "routed", shape[0], top_k
            elif ".ngram_embedding." in name or ".embed_tokens." in name:
                group, rows, count = "lookup", shape[0], 1
            elif module == "lm_head":
                group, rows, count = "head", 1, 1
            else:
                group, rows, count = "dense", 1, 1
            assert (end - start) % rows == 0
            byte_counts[group] += (end - start) // rows * count
            if part != "weight" or group == "lookup" or len(shape) < 2:
                continue
            elements = math.prod(shape) // rows * count
            if tensor["dtype"] == "U32":
                bits = modules[module]["bits"] if module in modules else config["quantization"][module]["bits"]
                assert elements * 32 % bits == 0
                elements = elements * 32 // bits
            macs[group] += elements
    assert set(byte_counts) == {"dense", "head", "routed", "lookup"}
    return byte_counts, macs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--gbps", type=float, default=68)
    parser.add_argument("--tflops", type=float, default=5.2)
    parser.add_argument("--tps", type=float, nargs="*", default=[])
    args = parser.parse_args()
    sizes, macs = census(args.snapshot)
    for key in sorted(sizes):
        print(f"{key:8s} {sizes[key]:13,d} B  {macs[key]:13,d} MACs")
    gb = sum(sizes.values()) / 1e9
    gflop = 2 * sum(macs.values()) / 1e9
    print(f"{gb:.6f} GB, {gflop:.4f} GFLOP, {gflop/gb:.2f} FLOP/B")
    print(f"Weight read model {1000*gb/args.gbps:.2f} ms, {args.gbps/gb:.2f} tok/s")
    print(f"Arithmetic model {gflop/args.tflops:.2f} ms, {1000*args.tflops/gflop:.1f} tok/s")
    for rate in args.tps:
        print(f"{rate:.3f} tok/s = {1000/rate:.2f} ms, {gb*rate:.2f} logical GB/s, "
              f"{gb*rate/args.gbps:.1%} of weight read model")


if __name__ == "__main__":
    main()
