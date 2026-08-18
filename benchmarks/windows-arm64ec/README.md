# Windows ARM64EC Translator Benchmarks

This harness runs the same x64 PE payload under the Windows system translator
(`xtajit`) and the per-image cross86 mapping. Results are JSONL so statistical
analysis and ETW attribution can be added without changing the payload format.

```sh
LLVM_MINGW_ROOT=/Users/me/Documents/llvm-mingw-20260728-ucrt-macos-universal \
  scripts/windows-arm64ec/benchmark-translators.sh all
```

Use a short targeted comparison while developing:

```sh
CROSS86_BENCH_DURATION_MS=250 CROSS86_BENCH_SAMPLES=3 \
  scripts/windows-arm64ec/benchmark-translators.sh run both indirect
```

The runner restores the benchmark image to the system translator after a full
matrix, including failed runs. It does not change mappings for Steam, GTA, or
other applications. Each matrix writes raw JSONL, VM/DLL metadata, and a median
plus p95 comparison table.

## Scenario Coverage

- `noop`: harness/timer floor.
- `integer`, `division`: ALU and expensive integer lowering.
- `callret`, `indirect`: direct call/return and multi-target indirect dispatch.
- `memory`: randomized reads and writes over a 32 MiB working set.
- `atomic`, `threads`: single-thread atomics and multi-thread translation/runtime pressure.
- `tsc`, `cpuid`: system/helper-heavy instructions.
- `readfile`: repeated file reads into data-only guest pages.
- `protect`, `map`: virtual-memory notification churn.
- `smc`: rewrite, flush, protect, and execute generated x64 code every iteration.

Compare medians and tail latency from multiple process samples. Do not compare a
warm cross86 run with a cold xtajit run, or change VM CPU count between engines.
