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
(
    ulimit -Sn 64
    run_guest dup_low 3>&- 4>&-
    # More execs than descriptors would exhaust the table if each kept a new fd.
    ulimit -Sn 32
    run_guest reexec
)

# Replacing either timer must not force a translation on every iteration.
CROSS86_DUMP_COMPILES=1 run_guest rearm 2>"$work/rearm"
if ! awk '/^@@ cross86-compile / { n++ } END { exit !(n > 0 && n < 32) }' "$work/rearm"; then
    echo "unexpected compile count while rearming timers" >&2
    grep "^@@ cross86-compile " "$work/rearm" >&2
    exit 1
fi

# Compile the loop and its exit separately to observe the context after sigreturn.
for adaptive in 0 1; do
    CROSS86_USE_HARDWARE_TSO=0 CROSS86_TSO_MODE=AcqRel CROSS86_ADAPTIVE_TSO=$adaptive \
        CROSS86_BLOCK_LIMIT=1 CROSS86_DUMP_COMPILES=1 \
        run_guest alarm -DSHARE 2>"$work/trace"
    awk -v adaptive="$adaptive" '
        /^@@ cross86-compile / {
            for (i = 1; i <= NF; i++) {
                if ($i ~ /^context=/) {
                    if (count++ == 0) first = $i
                    last = $i
                }
            }
        }
        END { exit !(count >= 2 && (first != last) == adaptive) }
    ' "$work/trace" || {
        echo "unexpected translation context after sigreturn (adaptive=$adaptive)" >&2
        grep "^@@ cross86-compile " "$work/trace" >&2
        exit 1
    }
done
