#!/usr/bin/env python3
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize xtajit/cross86 JSONL benchmark results")
    parser.add_argument("results", type=Path)
    args = parser.parse_args()

    samples: dict[tuple[str, str], list[float]] = defaultdict(list)
    with args.results.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            samples[(row["scenario"], row["engine"])].append(float(row["ns_per_op"]))

    print(f"{'scenario':<14} {'xtajit median':>14} {'cross86 median':>15} {'cross86/xtajit':>16} {'cross86 p95':>13}")
    scenarios = sorted({scenario for scenario, _ in samples})
    for scenario in scenarios:
        xtajit = samples.get((scenario, "xtajit"), [])
        cross86 = samples.get((scenario, "cross86"), [])
        if not xtajit or not cross86:
            continue
        xtajit_median = statistics.median(xtajit)
        cross86_median = statistics.median(cross86)
        ratio = cross86_median / xtajit_median if xtajit_median else float("inf")
        print(
            f"{scenario:<14} {xtajit_median:14.3f} {cross86_median:15.3f} "
            f"{ratio:16.3f} {percentile(cross86, 0.95):13.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
