# Rockstar renderer IPC path repros

These repros use instruction bytes copied from `SocialClubHelper.exe` with
SHA-256
`e12f437786fe259aafb664754701aa61c554e46a368a1a4f2bc03ca3f6b58068`.
They do not contain or load the PE image and do not require Wine.

The covered RVAs are:

- `0x451c0..0x451e7`: signed multiply/divide sequence and the ADD-produced ZF
- `0x46a20..0x46a30`: payload pointer selection and r32 zero-extension
- `0x47271..0x47288`: renderer IPC object/flag gate
- `0x45174..0x45189` and `0x46ace..0x46ae3`: MOVSXD object adjustment
- `0x45198..0x451a1`: TEST/Jcc and `and esi,-9`

## Native cross86 regression

The same paths are part of the existing handwritten ISA suite in
`crates/isa-tests/cases/multiblock/rockstar_renderer_ipc_path.asm`. Run only
this case with:

```bash
CROSS86_ISA_CASE_FILTER=rockstar \
  cargo test -p isa-tests --test isa_cases -- --nocapture
```

This is the normal cross86 regression layer. The two repros below add FEX as
an external oracle and exercise a complete hot x86-64 process respectively.

## Reuse the existing ISA corpus with FEX

`isa_fex_diff` assembles the existing files under `crates/isa-tests/cases`
without copying or translating their instruction bodies. For each compatible
case it sends the same bytes and initial state to cross86 and FEX, then checks
both results against the case's existing `[expect.reg]` and `[expect.mem]`
sections:

```bash
export FEX_BIN=/path/to/FEX
export CROSSCHECK_X64_HARNESS=/path/to/current/harness-x64-linux

cargo run -p crosscheck --bin isa_fex_diff -- \
  --filter rflags/ \
  --harness crates/crosscheck/harness/harness-fex-x64 \
  --show-skips
```

The x86-64 harness must report the current protocol (its `--protocol` output
ends in `16 512 1`). On an AArch64 Linux host it can be built outside the
worktree with:

```bash
x86_64-linux-gnu-gcc -O2 -static \
  -o /tmp/crosscheck-harness-x64 \
  crates/crosscheck/harness/harness.c
```

Use `--filter`, `--limit`, and `--stop-on-first` to keep a run focused. Add
`--full-state` to compare all protocol-visible state in addition to the
handwritten expectations. The bridge currently skips 32-bit cases, expected
faults, profile-gated cases, non-HLT exit assertions, selector state, and code
larger than the 512-byte crosscheck window. It also skips initial TF state because
the native reference harness cannot install TF atomically at the guest-code
boundary: `popfq` would single-step the harness preamble first. Skips are
categorized in the final summary and are never counted as passes.

## Hot-path ELF

`rockstar_ipc_path_hot.asm` embeds those bytes directly, checks both sides of
their branches, and repeats the sequence 10,000 times. It exercises normal JIT
translation, block linking, translated-block reuse, and flags crossing block exits.

Run it against both translators:

```bash
FEX_BIN=/path/to/FEX \
  crates/crosscheck/repros/run_rockstar_ipc_path_hot.sh
```

FEX block boundaries can be stressed without changing the test:

```bash
FEX_BIN=/path/to/FEX FEX_MAXINST=1 FEX_MULTIBLOCK=1 \
  crates/crosscheck/repros/run_rockstar_ipc_path_hot.sh
```

Both executions must print `rockstar-ipc-path: ok` and exit with status zero.

## Full-state differential requests

The `rockstar_ipc_path_repro` binary emits 14 deterministic requests covering
zero/non-zero, null/non-null, positive/negative, and enabled/disabled inputs:

```bash
cargo run -p crosscheck --bin rockstar_ipc_path_repro -- \
  target/rockstar-ipc-path-requests
```

Use a current x86-64 harness whose `--protocol` result ends in `16 512 1`.
Then replay each request with cross86 as the primary engine and FEX as the
reference engine:

```bash
export FEX_BIN=/path/to/FEX
export CROSSCHECK_X64_HARNESS=/path/to/current/harness-x64-linux

for request in target/rockstar-ipc-path-requests/*.request; do
  cargo run -p crosscheck -- \
    --no-x86-runner \
    --harness crates/crosscheck/harness/harness-fex-x64 \
    --replay-request "$request"
done
```

Every request must end with `replay result: match`; the comparison includes
GPRs, RFLAGS, SIMD/FPU state, observed memory, and the guest stack window.
