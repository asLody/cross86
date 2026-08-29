# Windows ARM64EC Translator Benchmarks

This harness runs the same x64 PE payload under an exact xtajit reference DLL
and an exact cross86 candidate DLL. Results are JSONL so statistical analysis
and ETW attribution can be added without changing the payload format. By
default the reference is `/Users/me/Documents/xtajit/xtajit64se.dll`; override
it with `XTAJIT64SE_REFERENCE` when analyzing another build in IDA.

```sh
LLVM_MINGW_ROOT=/Users/me/Documents/llvm-mingw-20260728-ucrt-macos-universal \
  scripts/windows-arm64ec/benchmark-translators.sh all
```

Use a short targeted comparison while developing:

```sh
CROSS86_BENCH_DURATION_MS=250 CROSS86_BENCH_SAMPLES=3 \
  scripts/windows-arm64ec/benchmark-translators.sh run both indirect
```

The runner copies each selected DLL into the dedicated `cross86jit64se.dll`
slot before starting a sample and maps only `translator-bench.exe` to that
slot. It restores the cross86 candidate and removes the benchmark mapping after
a full matrix, including failed runs. It does not change mappings for Steam,
GTA, or other applications. Metadata records hashes for both exact candidates,
the system translator, and the active slot. Each scenario is calibrated once
per translator; both translators then run the smaller common iteration count
for every measured sample. Calibration rows are retained separately.

## Scenario Coverage

- `noop`: harness/timer floor.
- `integer`, `division`: ALU and expensive integer lowering.
- `callret`, `indirect`, `branch`: direct call/return, multi-target indirect
  dispatch, and unpredictable conditional branches.
- `memory`, `vector`, `string`: randomized 32 MiB memory traffic, SSE2 integer
  work, and repeated 64 KiB copies.
- `atomic`, `threads`: single-thread atomics and multi-thread translation/runtime pressure.
- `tsc`, `cpuid`: system-instruction pressure.
- `winapi`, `winapi-qpc`, `winapi-threadid`: combined and isolated native API
  boundary costs, separating timer work from a lightweight thread-ID call.
- `native-leaf`, `native-indirect`, `native-args`, `native-roundtrip`: calls into
  the same ARM64EC helper DLL under both translators, covering fixed transition
  cost, alternating native targets, x64 stack argument marshalling, and an
  ARM64EC-to-x64 callback round trip.
- `native-fp-control`, `native-fp-status`: preserve MXCSR nonvolatile control
  bits and track sticky status across native boundaries.
- `native-threaded`: drives the native boundary concurrently from the configured
  worker count.
- `coldcode`: create and execute many unique x64 blocks once.
- `dispatch-wide`: hot random dispatch across 4096 generated x64 targets.
- `readfile`, `readfile-code`: file reads into data-only pages versus pages
  containing previously executed x64 code.
- `flush-data`: instruction-cache flush notifications over data-only pages.
- `protect`, `map`: virtual-memory notification churn.
- `smc`: rewrite, flush, protect, and execute generated x64 code every iteration.

Compare medians and tail latency from multiple process samples. Do not compare a
warm cross86 run with a cold xtajit run, or change VM CPU count between engines.
