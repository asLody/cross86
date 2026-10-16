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
    parser = argparse.ArgumentParser(description="Summarize translator benchmark JSONL results")
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--baseline", default="xtajit", help="engine the others are divided by")
    args = parser.parse_args()

    samples: dict[tuple[str, str], list[float]] = defaultdict(list)
    for path in args.results:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("calibration"):
                    continue
                samples[(row["scenario"], row["engine"])].append(float(row["ns_per_op"]))

    engines = sorted({engine for _, engine in samples}, key=lambda e: (e != args.baseline, e))
    header = f"{'scenario':<22}" + "".join(f"{e + ' ns':>18}" for e in engines)
    header += "".join(f"{e + '/' + args.baseline:>22}" for e in engines if e != args.baseline)
    print(header)
    for scenario in sorted({scenario for scenario, _ in samples}):
        medians = {e: statistics.median(samples[(scenario, e)]) for e in engines if samples.get((scenario, e))}
        line = f"{scenario:<22}" + "".join(
            f"{medians[e]:18.3f}" if e in medians else f"{'-':>18}" for e in engines
        )
        base = medians.get(args.baseline)
        for e in engines:
            if e == args.baseline:
                continue
            ratio = medians[e] / base if base and e in medians else None
            line += f"{ratio:22.2f}" if ratio is not None else f"{'-':>22}"
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
