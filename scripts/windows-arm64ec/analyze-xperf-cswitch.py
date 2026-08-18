#!/usr/bin/env python3

import argparse
import bisect
import collections
import csv
import re


CSWITCH_PREFIX = "                CSwitch,"
STACK_PREFIX = "                  Stack,"
USER_ADDRESS_LIMIT = 0x0001_0000_0000_0000


def parse_int(value: str) -> int:
    return int(value, 0)


def process_id(value: str) -> int:
    match = re.search(r"\(\s*(-?\d+)\)", value)
    return int(match.group(1)) if match else -1


def load_symbols(path: str):
    preferred_base = None
    symbols = []
    with open(path, encoding="utf-8", errors="replace") as file:
        for line in file:
            if preferred_base is None:
                match = re.search(r"Preferred load address is ([0-9a-fA-F]+)", line)
                if match:
                    preferred_base = int(match.group(1), 16)

            match = re.match(
                r"\s+0001:[0-9a-fA-F]{8}\s+(\S+)\s+([0-9a-fA-F]{16})\s+",
                line,
            )
            if match:
                symbols.append((int(match.group(2), 16), match.group(1)))

    if preferred_base is None:
        raise ValueError(f"preferred load address missing from {path}")

    symbols = sorted(set((address - preferred_base, name) for address, name in symbols))
    return symbols


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Attribute xperf CSwitch runtime to raw user PCs and linker-map symbols."
    )
    parser.add_argument("csv", help="CSV produced by: xperf -i trace.etl -o events.csv")
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--module-base", type=parse_int, required=True)
    parser.add_argument("--module-size", type=parse_int, required=True)
    parser.add_argument("--map", dest="map_path", required=True)
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--stack-depth", type=int, default=5)
    args = parser.parse_args()

    symbols = load_symbols(args.map_path)
    symbol_addresses = [address for address, _ in symbols]
    module_limit = args.module_base + args.module_size

    def symbolize(address: int):
        if not args.module_base <= address < module_limit:
            return None
        rva = address - args.module_base
        index = bisect.bisect_right(symbol_addresses, rva) - 1
        if index < 0:
            return f"RVA+0x{rva:x}"
        symbol_address, name = symbols[index]
        return f"{name}+0x{rva - symbol_address:x}"

    active = {}
    runs = []
    stack_keys = set()
    stacks = {}
    first_timestamp = None
    last_timestamp = 0
    mismatches = 0

    with open(args.csv, encoding="utf-8", errors="replace", newline="") as file:
        for line in file:
            if line.startswith(CSWITCH_PREFIX):
                row = next(csv.reader([line]))
                timestamp_text = row[1].strip()
                if not timestamp_text.isdigit():
                    continue

                timestamp = int(timestamp_text)
                first_timestamp = (
                    timestamp if first_timestamp is None else min(first_timestamp, timestamp)
                )
                last_timestamp = max(last_timestamp, timestamp)
                new_pid = process_id(row[2])
                new_tid = int(row[3])
                old_pid = process_id(row[8])
                old_tid = int(row[9])
                cpu = int(row[16])

                previous = active.pop(cpu, None)
                if previous is not None:
                    start, pid, tid = previous
                    mismatches += int(pid != old_pid or tid != old_tid)
                    if pid == args.pid:
                        runs.append((start, tid, max(0, timestamp - start)))

                active[cpu] = (timestamp, new_pid, new_tid)
                if new_pid == args.pid:
                    stack_keys.add((timestamp, new_tid))

            elif line.startswith(STACK_PREFIX):
                row = next(csv.reader([line]))
                timestamp_text = row[1].strip()
                if not timestamp_text.isdigit():
                    continue

                key = (int(timestamp_text), int(row[2]))
                if key not in stack_keys:
                    continue

                try:
                    address = int(row[4], 16)
                except ValueError:
                    continue
                if address >= USER_ADDRESS_LIMIT:
                    continue

                stack = stacks.setdefault(key, [])
                if len(stack) < args.stack_depth:
                    module = row[5].strip().split("!", 1)[0]
                    stack.append((address, module))

    leaf_time = collections.Counter()
    chain_time = collections.Counter()
    module_time = collections.Counter()
    total_time = 0
    matched_runs = 0

    for start, tid, duration in runs:
        total_time += duration
        stack = stacks.get((start, tid))
        if not stack:
            continue

        matched_runs += 1
        address, module = stack[0]
        leaf_time[(address, module)] += duration
        module_time[module] += duration
        chain = tuple(
            symbolize(frame_address) or f"{frame_module}!0x{frame_address:x}"
            for frame_address, frame_module in stack
        )
        chain_time[chain] += duration

    if total_time == 0:
        raise RuntimeError(f"no CSwitch runtime found for PID {args.pid}")

    trace_span = (last_timestamp - first_timestamp) / 1_000_000
    print(
        f"trace_span={trace_span:.3f}s cpu_time={total_time / 1_000_000:.3f}s "
        f"runs={len(runs)} matched={matched_runs} "
        f"({matched_runs / len(runs) * 100:.1f}%) mismatches={mismatches}"
    )

    print("\nTOP_MODULES_BY_RUNTIME")
    for module, duration in module_time.most_common(args.top):
        print(f"{duration / total_time * 100:6.2f}% {duration / 1_000_000:8.3f}s {module}")

    print("\nTOP_LEAF_PC_BY_RUNTIME")
    for (address, module), duration in leaf_time.most_common(args.top):
        symbol = symbolize(address) or ""
        print(
            f"{duration / total_time * 100:6.2f}% {duration / 1_000_000:8.3f}s "
            f"{module} 0x{address:x} {symbol}"
        )

    print("\nTOP_CHAINS_BY_RUNTIME")
    for chain, duration in chain_time.most_common(args.top):
        print(
            f"{duration / total_time * 100:6.2f}% {duration / 1_000_000:8.3f}s "
            + " <- ".join(chain)
        )


if __name__ == "__main__":
    main()
