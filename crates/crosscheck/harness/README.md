# crosscheck Harnesses

## Naming

- `harness-orb-x64` runs the Linux x86_64 harness inside Orb and is the default local x64 provider.
- `harness-x64-linux` is the explicit Linux x86_64 reference harness binary.
- `harness-x86` / `harness-x86-linux` are the Linux/i386 reference harness binaries.

## Current State

- The crosscheck protocol carries `guest_mode`.
- The cross86 side can execute both `GuestMode::X86_64` and `GuestMode::X86`.
- The native reference side now has distinct binaries for x86_64 and x86 instead of multiplexing both modes through one process.
- `LocalRunner` / `RemoteRunner` already have mode-specific harness path plumbing (`--harness-x86`, `--remote-harness-x86`).
- Mach-O local runners are intentionally not tracked or selected by default; run the Linux harnesses through Orb instead.

## Why Separate Binaries

A 32-bit x86 reference executor must run in real 32-bit user-mode semantics. Reusing the x86_64 harness would silently execute long-mode semantics and miscompare stack, address-size, and control-flow behavior.

## Build

```bash
./build.sh linux      # Linux x86_64 harness
./build.sh linux-x86  # Linux x86 harness
./build.sh orb-linux  # Build Linux x86_64 harness inside Orb
```

`linux-x86` requires either `i686-linux-gnu-gcc` or a working `gcc -m32` multilib toolchain.
`linux-x86` is built as non-PIE (`-fno-pie -no-pie`) because the i386 harness repurposes `EBX` as guest state; a PIE build would let GCC reuse `EBX` as the GOT base and self-corrupt the resume path.

## Native x86 Runner

For the common remote x86_64 oracle workflow, keep a private repo-root
`x86-runner.txt`:

```text
host[:port]
user
password
```

The password line can be omitted when key-based SSH works.

Then run `cargo run -p crosscheck -- --iterations 1000`. The CLI auto-detects
the file, copies `harness.c` to `/tmp/cross86-crosscheck/harness.c`, builds
`/tmp/cross86-crosscheck/harness-x64` on the remote host, and uses it as the
native reference. The file is intentionally Git-ignored.
