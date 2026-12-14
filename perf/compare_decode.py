"""Compare two saved single-request Basalt runs. Uses only the Python standard library."""

import argparse
import hashlib
import json
import re
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(folder, name):
    return json.loads((folder / (name + ".json")).read_text())


def swapouts(folder, when):
    match = re.search(r"^Swapouts:\s+(\d+)", (folder / ("vm." + when)).read_text(), re.M)
    require(match, f"Missing swap counter for {folder} {when}")
    return int(match[1])


def context(stats):
    total = stats["experts"]["layers"][0]["routed"]
    require(total % 8 == 0, "Expected top-eight routing")
    return total // 8


def read(folder):
    response = load(folder, "0")
    final = load(folder, "0.stats")
    times = response["times"]
    usage = response["usage"]
    n = usage["completion_tokens"]
    require(n == 8192 and usage["total_tokens"] == context(final), "Incomplete 8K generation")
    require(usage["prompt_tokens_details"]["cached_tokens"] == 0, "Prompt reuse")
    require(final["stateHealth"]["total_non_finite_count"] == 0, "Nonfinite state")
    require(not final["health"]["degenerateOutputs"], "Degenerate output")
    require(swapouts(folder, "before") == swapouts(folder, "after"), "New system swap-outs")
    require(7936 < len(times) <= 8192, "Unexpected chunk count")
    points = [(times[0], usage["prompt_tokens"])]
    for step in range(256, 8192, 256):
        stats = load(folder, f"step{step}")
        require(stats["memory"]["pressure"] == "normal", f"Memory pressure at {step}")
        require(stats["thermal"]["level"] == "nominal", f"Thermal warning at {step}")
        if step % 1024 == 0:
            points.append((times[step - 1], context(stats)))
    points.append((times[-1], context(final)))
    windows = [(y - x) / (b - a) for (a, x), (b, y) in zip(points, points[1:])]
    mean = final["tokensPerSecond"]
    traffic = final["experts"]["cache"]["bytesRead"] / n / 1e6
    print(folder.name, "mean", round(mean, 4), "estimated windows", *(round(v, 4) for v in windows))
    print("peak GPU bytes", final["gpuPeakBytes"], "expert MB/token", round(traffic, 4),
          "logical GB/s", round(mean * 1.918327, 3))
    return response, final, (mean, windows[-1], min(windows))


def compare(control, candidate):
    old, base, before = read(control)
    new, current, after = read(candidate)
    for key in ("request", "text", "usage"):
        require(old[key] == new[key], f"Different {key}")
    require(base["stateHealth"] == current["stateHealth"], "Different state summaries")
    require(base["experts"]["layers"] == current["experts"]["layers"], "Different routing summaries")
    for key, value in base["experts"]["cache"].items():
        if key != "bytesRead":
            require(current["experts"]["cache"][key] == value, f"Different logical cache count {key}")
    print("UTF-8 SHA-256", hashlib.sha256(new["text"].encode()).hexdigest())
    for name, a, b in zip(("mean", "last", "slowest"), before, after):
        print(name, "gain %", round(100 * (b / a - 1), 3),
              "saved ms/token", round(1000 / a - 1000 / b, 4),
              "gap to 15 ms/token", round(1000 / b - 1000 / 15, 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    compare(args.control, args.candidate)
