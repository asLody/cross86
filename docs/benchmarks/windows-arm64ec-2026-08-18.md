# Windows ARM64EC Translator Baseline (2026-08-18)

This baseline uses the x64 payload and matched-workload runner in
`benchmarks/windows-arm64ec`. Lower time and a lower cross86/xtajit ratio are
better.

## Environment

- Windows build: `26200`
- Logical processors: 8
- Benchmark workers: 4
- Calibration target: 250 ms per translator and scenario
- Samples: 5 measured processes after 1 fixed-workload warmup
- xtajit64se SHA-256:
  `D294928B0C9810C38B72316F9507CB18B590607E6D8FBF5858CB9BD4D9106329`
- cross86jit64se SHA-256:
  `84664B723F71AE91695842836031A3E9D4F5513819A191061FD2818FB53A3F13`

Both translators execute the smaller of their two calibrated iteration counts
for each scenario. Ratios therefore compare equal work, including scenarios
with substantial fixed overhead.

## Results

| Scenario | xtajit median ns/op | cross86 median ns/op | Ratio |
| --- | ---: | ---: | ---: |
| atomic | 1.760 | 1.758 | 0.999 |
| branch | 2.809 | 3.104 | 1.105 |
| callret | 9.083 | 12.234 | 1.347 |
| coldcode | 3675.729 | 6084.435 | 1.655 |
| cpuid | 19.007 | 124.274 | 6.538 |
| dispatch-wide | 22.758 | 23.408 | 1.029 |
| division | 4.162 | 4.530 | 1.088 |
| flush-data | 1519.509 | 1654.328 | 1.089 |
| indirect | 8.793 | 9.864 | 1.122 |
| integer | 2.295 | 2.383 | 1.038 |
| map | 6427.692 | 11667.787 | 1.815 |
| memory | 4.573 | 4.144 | 0.906 |
| noop | 0.292 | 0.427 | 1.462 |
| protect | 11367.379 | 16608.447 | 1.461 |
| readfile | 5710.869 | 6804.983 | 1.192 |
| readfile-code | 48532.938 | 99052.042 | 2.041 |
| smc | 15888.631 | 67698.547 | 4.261 |
| string | 1438.012 | 1298.400 | 0.903 |
| threads | 6.195 | 6.517 | 1.052 |
| tsc | 0.730 | 0.345 | 0.473 |
| vector | 1.037 | 1.048 | 1.011 |
| winapi | 24.170 | 123.136 | 5.095 |

Targeted native-boundary runs used the same 250 ms calibration, five process
samples, and an ARM64EC helper DLL shared by both translators:

| Scenario | xtajit median ns/op | cross86 median ns/op | Ratio |
| --- | ---: | ---: | ---: |
| native-leaf | 4.014 | 110.408 | 27.506 |
| native-args | 4.969 | 110.864 | 22.311 |
| native-roundtrip | 17.455 | 232.508 | 13.320 |

The near-identical cross86 leaf and eight-argument costs rule out stack
argument marshalling as the dominant expense. The round trip includes a native
call back into one x64 function and therefore measures both transfer
directions.

## Interpretation

The hot generated 4096-target dispatch test is within 3%, so a wholesale hot
dispatch rewrite is not the first priority. The stable gaps are concentrated
in helper/API boundaries, repeated SMC, code-page file-read invalidation,
mapping/protection notifications, and cold translation/publication.

The TSC result is not evidence of equivalent behavior: cross86 and xtajit may
expose different counter semantics. It remains a regression detector, not a
standalone optimization target. CPUID leaves also expose translator-specific
feature data; this scenario measures repeated handling cost, while correctness
must be checked separately.

Raw host results from this run were written under the ignored target directory:

- `target/benchmarks/windows-arm64ec/20260818T142855Z.jsonl`
- `target/benchmarks/windows-arm64ec/20260818T142855Z.calibration.jsonl`
- `target/benchmarks/windows-arm64ec/20260818T142855Z.meta.json`
- `target/benchmarks/windows-arm64ec/20260818T144840Z.jsonl`
- `target/benchmarks/windows-arm64ec/20260818T144902Z.jsonl`
- `target/benchmarks/windows-arm64ec/20260818T144923Z.jsonl`
