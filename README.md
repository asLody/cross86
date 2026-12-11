<p align="center">
  <img src="assets/logo.svg" alt="cross86" width="380">
</p>

<p align="center">
  <strong>Fast x86 and x86-64 to ARM64 dynamic binary translation in pure Rust.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-Pure%20Rust-F97316?style=flat-square&logo=rust&logoColor=white" alt="Pure Rust">
  <img src="https://img.shields.io/badge/Host-ARM64-14B8A6?style=flat-square" alt="ARM64">
  <img src="https://img.shields.io/badge/Runs-Linux%20%C2%B7%20Windows%20x64%20%C2%B7%20Windows%20x86-1F2328?style=flat-square" alt="Platforms">
  <img src="https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-F97316?style=flat-square" alt="License">
</p>

---

**cross86** runs x86 and x86-64 apps and games on ARM64, on both Linux and Windows/Wine.

### Highlights

- **Fast:** Native ARM64 code with a shared code cache.
- **Accurate:** x87, AVX2, x86 memory ordering, self-modifying code.
- **Pure Rust:** Tested against real x86-64 CPUs.

### Supported Targets

| Target | Artifact | What it runs |
| :--- | :--- | :--- |
| **Linux x86-64** | `loader-linux` | x86-64 Linux binaries, toolchains, browsers, and full rootfses |
| **Windows / Wine 64-bit** | `cross86-arm64ec.dll` | 64-bit Windows apps and PC games on ARM64 (with shared code cache) |
| **Windows / Wine 32-bit** | `cross86-wow64.dll` | 32-bit Windows apps and PC games on ARM64 |

### Quick Start

Build and run on ARM64 Linux:

```sh
cargo build --release -p frontend-linux
target/release/loader-linux /path/to/x86_64-binary
```

Build Windows / Wine translator DLLs:

```sh
LLVM_MINGW_ROOT=/path/to/llvm-mingw PROFILE=release bash scripts/package-winemu-tzst.sh
```

### License

Dual-licensed under **MIT** or **Apache-2.0**.
