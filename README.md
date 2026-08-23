# cross86

cross86 is a Rust dynamic binary translation project for running x86-family
code on AArch64 systems.

The project is not limited to a single operating-system frontend. Its core
translator and runtime are shared by Linux user-space translation work and by
Windows compatibility work around ARM64EC/WOW64. The goal is to provide a fast,
inspectable, and correct execution layer for x86 and x86-64 guest code on
AArch64 hosts.

## Features

- Dynamic translation from x86 and x86-64 guest code to AArch64 host code.
- A JIT runtime with block caching, direct linking, fault metadata, and
  self-modifying-code invalidation.
- A Linux ELF loader frontend for running x86-64 Linux user-space programs.
- ARM64EC/WOW64-oriented frontend work for Windows compatibility experiments.
- Inspection, cross-checking, ISA testing, and opcode coverage tools for low-level
  correctness and performance work.
- A lightweight AArch64 code emission layer used by the backend.

## Status

cross86 is under active development. It can run non-trivial translated
workloads, but the instruction surface, frontend behavior, and internal
optimization pipeline are still evolving.

Current work focuses on correctness, precise process-state recovery, signal and
fault handling, self-modifying-code support, and translation quality on hot
paths.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `crates/backend-aarch64` | x86-family lowering and AArch64 code generation backend. |
| `crates/runtime` | JIT runtime, code cache, dispatch state, guest context, and SMC tracking. |
| `crates/aarch64-asm` | AArch64 instruction emission utilities. |
| `crates/decoder` | Shared decode support built around `iced-x86`. |
| `frontends/frontend-linux` | Linux user-space frontend and freestanding AArch64 loader executable. |
| `frontends/frontend-arm64ec` | ARM64EC-oriented frontend work. |
| `frontends/frontend-wow64` | WOW64-oriented frontend work. |
| `crates/inspect` | Tools for inspecting generated code. |
| `crates/crosscheck` | Differential cross-checking tools. |
| `crates/isa-tests` | ISA-focused test support. |
| `crates/opscan` | Guest opcode coverage scanner. |

## Building

Build the Linux loader:

```sh
cargo build --release -p frontend-linux
```

Build common development crates:

```sh
cargo build -p backend-aarch64
cargo build -p runtime
cargo build -p inspect
cargo build -p crosscheck
```

## Running

With an x86-64 Linux guest binary available:

```sh
target/release/loader-linux /path/to/x86_64-linux-program arg1 arg2
```

For example:

```sh
target/release/loader-linux /usr/bin/python3 -c 'print("hello from cross86")'
```

When the guest executable lives outside its Linux rootfs, set
`CROSS86_ROOTFS` so the loader resolves `PT_INTERP` and guest absolute paths
from the same filesystem as the guest libraries:

```sh
CROSS86_ROOTFS=/path/to/x86_64-rootfs \
  target/release/loader-linux /path/to/external-x86_64-program
```

## Development

Useful developer commands:

```sh
cargo test -p runtime
cargo test -p backend-aarch64
cargo run -p inspect -- --help
cargo run -p crosscheck -- --help
cargo run -p opscan -- --help
```
