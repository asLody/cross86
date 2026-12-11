#!/bin/bash
# Build the crosscheck x86_64 reference harness.
#
# Usage:
#   ./build.sh              # Build the default Linux x86_64 harness
#   ./build.sh linux        # Build Linux x86_64 harness
#   ./build.sh linux-x86    # Build Linux x86 harness
#   ./build.sh orb-linux    # Build Linux x86_64 harness inside Orb
#   ./build.sh orb-linux-x86 # Build Linux x86 harness inside Orb

set -euo pipefail
cd "$(dirname "$0")"

TARGET="${1:-auto}"

case "$TARGET" in
    auto)
        case "$(uname -s)" in
            Darwin) TARGET=orb-linux ;;
            Linux)  TARGET=linux ;;
            *)      echo "Unknown OS: $(uname -s)"; exit 1 ;;
        esac
        ;;
esac

case "$TARGET" in
    linux)
        echo "Building harness for Linux x86-64..."
        if command -v x86_64-linux-gnu-gcc &>/dev/null; then
            x86_64-linux-gnu-gcc -O2 -static -o harness-x64-linux harness.c
        elif command -v gcc &>/dev/null && [ "$(uname -m)" = "x86_64" ]; then
            gcc -O2 -static -o harness-x64-linux harness.c
        else
            echo "No suitable compiler found for Linux x86-64"
            exit 1
        fi
        echo "Built: harness-x64-linux (Linux x86-64, static)"
        ;;
    linux-x86)
        echo "Building harness for Linux x86..."
        if command -v i686-linux-gnu-gcc &>/dev/null; then
            i686-linux-gnu-gcc -O2 -msse2 -static -fno-pie -no-pie -o harness-x86-linux harness-x86.c
        elif command -v gcc &>/dev/null; then
            if gcc -m32 -O2 -msse2 -static -fno-pie -no-pie -o harness-x86-linux harness-x86.c; then
                :
            elif gcc -m32 -O2 -msse2 -fno-pie -no-pie -o harness-x86-linux harness-x86.c; then
                :
            else
                echo "gcc is present but could not build Linux x86 harness (need -m32 multilib or i686-linux-gnu-gcc)"
                exit 1
            fi
        else
            echo "No suitable compiler found for Linux x86"
            exit 1
        fi
        cp harness-x86-linux harness-x86
        echo "Built: harness-x86-linux (Linux x86)"
        echo "Updated compatibility path: harness-x86 -> harness-x86-linux"
        ;;
    orb-linux)
        echo "Building harness for Linux x86-64 inside Orb..."
        if ! command -v orb &>/dev/null; then
            echo "orb not found in PATH"
            exit 1
        fi
        orb bash -lc "cd '$PWD' && ./build.sh linux"
        ;;
    orb-linux-x86)
        echo "Building harness for Linux x86 inside Orb..."
        if ! command -v orb &>/dev/null; then
            echo "orb not found in PATH"
            exit 1
        fi
        orb bash -lc "cd '$PWD' && ./build.sh linux-x86"
        ;;
    *)
        echo "Unknown target: $TARGET"
        echo "Usage: $0 [auto|linux|linux-x86|orb-linux|orb-linux-x86]"
        exit 1
        ;;
esac
