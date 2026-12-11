#!/usr/bin/env bash
set -euo pipefail

loader=${1:?pass the path to loader-linux}
sources=$(dirname "$0")/guest
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
linker=$(rustc --print sysroot)/lib/rustlib/aarch64-unknown-linux-gnu/bin/rust-lld

run_guest() {
    local name=$1
    shift
    echo "Running $name $*"
    nasm -f elf64 "$@" "$sources/$name.asm" -o "$work/program.o"
    "$linker" -flavor gnu -m elf_x86_64 "$work/program.o" -o "$work/program"
    timeout -s KILL 10s "$loader" "$work/program"
}

run_guest split
run_guest alarm -DOFFSET=0
run_guest alarm -DOFFSET=12
run_guest clone3
