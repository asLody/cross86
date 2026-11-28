#!/usr/bin/env bash
set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo_root/scripts/lib-loader.sh"
loader="$(resolve_cross86_loader "$repo_root" "${1:-}")"
timeout_seconds="${CROSS86_COMPAT_TIMEOUT:-60}"
run_dir="$(mktemp -d /tmp/cross86-linux-compat.XXXXXX)"
passed=0
failed=0
skipped=0

cleanup() {
    rm -rf "$run_dir"
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

[[ -x "$loader" ]] || { echo "loader is not executable: $loader" >&2; exit 2; }

record() {
    local name="$1"
    shift
    local stdout="$run_dir/$name.out"
    local stderr="$run_dir/$name.err"
    if timeout "${timeout_seconds}s" "$@" >"$stdout" 2>"$stderr"; then
        printf 'PASS  %s\n' "$name"
        passed=$((passed + 1))
    else
        local status=$?
        printf 'FAIL  %-14s status=%s: ' "$name" "$status"
        tail -c 240 "$stderr" | tr '\n' ' '
        printf '\n'
        failed=$((failed + 1))
    fi
}

skip() {
    printf 'SKIP  %s\n' "$1"
    skipped=$((skipped + 1))
}

guest() {
    local name="$1"
    shift
    record "$name" "$loader" "$@"
}

guest elf /usr/bin/true
guest shell /usr/bin/bash -lc \
    'set -e; value=$(printf abc | tr a-z A-Z); test "$value" = ABC; test "$(/bin/echo child)" = child'
guest python /usr/bin/python3 -c '
import hashlib, json, lzma, re, sqlite3, subprocess, threading, zlib
assert hashlib.sha256(b"abc").hexdigest().startswith("ba7816")
assert json.loads("{\"x\": 7}")["x"] == 7
assert re.fullmatch(r"a+b", "aaab")
assert subprocess.check_output(["/bin/echo", "ok"]).strip() == b"ok"
thread = threading.Thread(target=lambda: None)
thread.start()
thread.join()
database = sqlite3.connect(":memory:")
assert database.execute("select 6 * 7").fetchone()[0] == 42
assert lzma.decompress(lzma.compress(b"x" * 1000)) == b"x" * 1000
assert zlib.decompress(zlib.compress(b"y" * 1000)) == b"y" * 1000
'
guest openssl /usr/bin/bash -lc \
    'printf abc | openssl dgst -sha256 | grep -q ba7816bf8f01cfea'
guest codecs /usr/bin/bash -lc '
set -e
directory=$(mktemp -d)
trap "rm -rf $directory" EXIT
dd if=/dev/urandom of="$directory/input" bs=4096 count=8 status=none
for codec in gzip bzip2 xz zstd; do
    "$codec" -c "$directory/input" >"$directory/archive"
    "$codec" -dc "$directory/archive" >"$directory/output"
    cmp "$directory/input" "$directory/output"
done
'
guest git /usr/bin/bash -lc '
set -e
directory=$(mktemp -d)
trap "rm -rf $directory" EXIT
git -C "$directory" init -q
printf data >"$directory/file"
git -C "$directory" add file
git -C "$directory" -c user.name=cross86 -c user.email=cross86@localhost commit -qm one
test "$(git -C "$directory" rev-list --count HEAD)" = 1
'
guest sqlite /usr/bin/bash -lc '
database=$(mktemp)
trap "rm -f $database" EXIT
sqlite3 "$database" "create table t(x); insert into t values(41);"
test "$(sqlite3 "$database" "select x + 1 from t;")" = 42
'
guest perl /usr/bin/perl -Mthreads -MDigest::SHA=sha256_hex -e \
    'my $thread = threads->create(sub { sha256_hex("abc") }); die unless $thread->join =~ /^ba7816/'
guest lua /usr/bin/lua -e \
    'local sum = 0; for index = 1, 100000 do sum = sum + index end; assert(sum == 5000050000)'

node="$(command -v node 2>/dev/null || true)"
if [[ -z "$node" ]]; then
    node="$(compgen -G "$HOME/.nvm/versions/node/*/bin/node" | sort -V | tail -1)"
fi
if [[ -n "$node" && -x "$node" ]]; then
    guest node "$node" -e '
const { Worker } = require("worker_threads");
const digest = require("crypto").createHash("sha256").update("abc").digest("hex");
if (!digest.startsWith("ba7816")) process.exit(1);
const worker = new Worker(
  "let x=0; for(let i=0;i<1e6;i++)x+=i; require(\"worker_threads\").parentPort.postMessage(x)",
  { eval: true },
);
worker.on("message", value => process.exit(value === 499999500000 ? 0 : 2));
'
else
    skip node
fi

if command -v magick >/dev/null && command -v identify >/dev/null; then
    guest imagemagick /usr/bin/bash -lc '
set -e
directory=$(mktemp -d)
trap "rm -rf $directory" EXIT
magick -size 320x200 gradient:red-blue -rotate 17 -blur 0x2 "$directory/image.png"
identify "$directory/image.png" | grep -q PNG
'
else
    skip imagemagick
fi

if command -v gcc >/dev/null; then
    guest gcc /usr/bin/gcc -O2 -pthread "$repo_root/scripts/guests/linux-compat.c" \
        -o "$run_dir/linux-compat"
    if [[ -x "$run_dir/linux-compat" ]]; then
        guest linux-threads "$run_dir/linux-compat" threads
        guest signal-main "$run_dir/linux-compat" signal-main
        guest signal-altstack "$run_dir/linux-compat" signal-altstack
        guest signal-thread "$run_dir/linux-compat" signal-thread
        guest signal-concurrent "$run_dir/linux-compat" signal-concurrent
        guest signal-inherit-altstack "$run_dir/linux-compat" signal-inherit-altstack
        guest linux-memory "$run_dir/linux-compat" memory
        guest linux-process "$run_dir/linux-compat" process
        record smc-native "$run_dir/linux-compat" smc
        guest smc "$run_dir/linux-compat" smc
        guest smc-alias "$run_dir/linux-compat" smc-alias
        record trap-flag-native "$run_dir/linux-compat" trap-flag
        guest trap-flag "$run_dir/linux-compat" trap-flag
    fi
else
    skip gcc
    skip linux-threads
    skip signal-main
    skip signal-altstack
    skip signal-thread
    skip signal-concurrent
    skip signal-inherit-altstack
    skip linux-memory
    skip linux-process
    skip smc-native
    skip smc
    skip smc-alias
    skip trap-flag-native
    skip trap-flag
fi

if command -v mcs >/dev/null && command -v mono >/dev/null; then
    guest mono-compile /usr/bin/mcs -out:"$run_dir/linux-compat.exe" \
        "$repo_root/scripts/guests/linux-compat.cs"
    if [[ -f "$run_dir/linux-compat.exe" ]]; then
        guest mono-runtime /usr/bin/mono "$run_dir/linux-compat.exe"
    fi
else
    skip mono-compile
    skip mono-runtime
fi

if command -v dotnet >/dev/null; then
    guest dotnet /usr/bin/dotnet --info
else
    skip dotnet
fi

wine="$(command -v wine 2>/dev/null || true)"
if [[ -n "$wine" ]] && command -v xvfb-run >/dev/null; then
    record wine xvfb-run -a env WINEDEBUG=-all "$loader" "$wine" cmd /c 'exit /b 0'
    wineserver="$(command -v wineserver 2>/dev/null || true)"
    if [[ -n "$wineserver" ]]; then
        "$loader" "$wineserver" -k >/dev/null 2>&1 || true
    fi
else
    skip wine
fi

printf '\nsummary: %s passed, %s failed, %s skipped\n' "$passed" "$failed" "$skipped"
((failed == 0))
