"""Search a fixed number of equal-sized expert slots for each possible host read count."""

import argparse
import json
from pathlib import Path


def choices(samples, full, batch_cost):
    """Smooth adjacent replay costs while keeping the full layer an exact zero."""
    widths = [w for w, _, _ in samples]
    if widths != sorted(set(widths)) or not widths or widths[0] < 1 or widths[-1] > full:
        raise ValueError("Expected increasing slot counts up to the expert count")
    partial = [(w, misses + batch_cost * batches) for w, misses, batches in samples if w < full]
    for left, center, right in zip(partial, partial[1:], partial[2:]):
        yield center[0], (left[1] + 2 * center[1] + right[1]) / 4
    if widths[-1] == full:
        yield full, 0


def search(curves, slots, full=256, batch_cost=0.5, limit=10):
    """Return the cheapest layout at every feasible full-layer count using exactly slots."""
    if not curves or batch_cost < 0 or any(sample[0] == full for sample in curves[-1]):
        raise ValueError("Use nonnegative costs and reserve the final layer for readback")
    states = {(0, 0): (0, [])}
    for samples in curves:
        options = list(choices(samples, full, batch_cost))
        following = {}
        for (used, banks), (prior, widths) in states.items():
            for width, cost in options:
                total = used + width
                count = banks + (width == full)
                if total > slots or count > limit:
                    continue
                key = total, count
                if key not in following or prior + cost < following[key][0]:
                    following[key] = prior + cost, widths + [width]
        states = following
    return {k: states[slots, k] for k in range(limit + 1) if (slots, k) in states}


def weighted(profile, slots, count, full):
    """Recenter the earlier weighted widths around a fixed set of promoted layers."""
    banks = set(profile["order"][:count])
    low, high = profile["bounds"]
    base = profile["widths"]
    if len(banks) != count or not banks.issubset(range(len(base) - 1)) or not 0 < low <= high < full:
        raise ValueError("Invalid promotion list or bounds")
    raw = [profile["scale"] * (w - profile["center"]) + profile["center"] for w in base]
    partial = [i for i in range(len(base)) if i not in banks]
    if not low * len(partial) <= slots - count * full <= high * len(partial):
        raise ValueError("Budget incompatible with the selected layer count")

    def layout(offset):
        return [full if i in banks else min(high, max(low, w + offset)) for i, w in enumerate(raw)]

    left, right = low - max(raw), high - min(raw)
    for _ in range(40):
        mid = (left + right) / 2
        if sum(layout(mid)) < slots:
            left = mid
        else:
            right = mid
    target = layout(left)
    rows = list(map(round, target))
    while sum(rows) != slots:
        step = 1 if sum(rows) < slots else -1
        viable = [i for i in partial if low <= rows[i] + step <= high]
        rows[max(viable, key=lambda i: step * (target[i] - rows[i]))] += step
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curves", nargs="?", type=Path, default=Path(__file__).with_name("m1_route_costs.json"))
    parser.add_argument("--slots", type=int, default=5097)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--batch-cost", type=float, default=0.5)
    parser.add_argument("--max-full", type=int, default=10)
    parser.add_argument("--weighted", type=int, metavar="BANKS", help="Reproduce the earlier weighted policy")
    args = parser.parse_args()
    data = json.loads(args.curves.read_text())
    layers = data["layers"]
    if args.weighted is not None:
        rows = weighted(data["weighted"], args.slots, args.weighted, args.experts)
        print(json.dumps(dict(full=args.weighted, reads=len(rows) - args.weighted, widths=rows)))
        raise SystemExit
    if f"last_{args.slots}" in data:
        layers[-1] = data[f"last_{args.slots}"]
    plans = search(layers, args.slots, args.experts, args.batch_cost, args.max_full)
    if not plans:
        parser.error("No exact fit. Check the sampled widths, layer count and budget.")
    for k, (cost, widths) in plans.items():
        print(json.dumps(dict(full=k, reads=len(layers) - k, score=cost, widths=widths)))
