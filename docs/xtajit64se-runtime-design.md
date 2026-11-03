# xtajit64se Runtime Design Notes

This document records observed design facts from the Windows 11 ARM64EC
`xtajit64se.dll` and maps them to cross86. It is an implementation reference,
not a claim that every inferred field name or policy is final.

Reference binary:

- SHA-256: `5730936b9de1ea8554a071656ec95b4c513a587aee53f8798968be898fb63b6b`
- Image base: `0x180000000`
- IDB: `/Users/me/Documents/xtajit/xtajit64se.dll.i64`

## Confidence Rules

- **Observed**: directly visible in instructions or decompiler output.
- **Strong inference**: repeated call-site behavior fixes the semantic role, but
  the underlying Windows auxiliary import is unnamed or mislabeled.
- **Unknown**: do not copy into cross86 without another static or dynamic probe.

ARM64X auxiliary import labels in the IDB are not authoritative. Several slots
are currently displayed as unrelated `Rtl*` or `DispatchMode*` APIs. Wrapper
semantics must be derived from call sites. For example, the wrappers at
`0x18008c0a4` and `0x18008c084` are paired acquire/release operations whose
return values are ignored; they have been renamed from misleading `Try*` names
to `Runtime::AcquireShared` and `Runtime::ReleaseShared`.

## Dispatch Hierarchy

The hot dispatch path is layered rather than a single process-wide map lookup.

1. `Export::BeginSimulation` (`0x18001efb8`) enters on the emulator stack and
   reaches the same dispatch core as translated block-to-block jumps.
2. `Export::DispatchJump` (`0x18001e7c0`) indexes a thread-local four-way L0
   set with fourteen guest-PC bits. Each entry is a `{guest_pc, host_target}`
   pair. A non-first hit is promoted to the first way.
3. Before transferring to an L0 target, dispatch acquire-loads pending state
   and checks the thread epoch snapshot against the global publication epoch.
4. An L0 miss can probe a second optional four-way IBTC. A hit is inserted into
   L0; the secondary cache uses empty/sentinel entries and a rotating
   replacement counter.
5. `Runtime::IbtcLookupAndDispatch` (`0x180019e00`),
   `Runtime::IbtcDispatchLookup` (`0x180019f24`), and
   `Runtime::DispatchProbeViaIbtc` (`0x18001a034`) handle progressively slower
   probes.
6. Epoch disagreement exits through `Runtime::EpochContendedExit`
   (`0x180021ca0`) or `Runtime::EpochChangedExit` (`0x180021d48`).
7. `GuestThread::UpdatePublishEpoch` (`0x180045258`) publishes the accepted
   epoch into thread state.

The important property is that normal dispatch validates thread-local cached
state. It does not acquire the range-invalidation writer lock on every cached
block lookup.

## Published Code Indexes

xtajit maintains more than one index over published code:

- Guest-PC publication lookup and removal:
  `Runtime::InvalidatePublishedGuestPcBackendEntry` (`0x180037aa8`) and
  `Runtime::InvalidatePublishedGuestPcMap` (`0x180029c40`).
- Guest-PC metadata lookup:
  `Runtime::LookupPublishMetadataWorkItemByGuestPc` (`0x180038318`) and
  `Runtime::UnlinkPublishMetadataWorkItemByGuestPc` (`0x1800375a8`).
- Guest-page hash index:
  `Runtime::InvalidateGuestPageMapEntriesForPage` (`0x180037760`). Its observed
  bucket is `(page ^ (page >> 16)) % 0xc34f`.
- Published range lifetime tracking:
  `Runtime::RetainPublishedRangeForGuestPc` (`0x18008aaf0`),
  `TranslationProcess::RetainCodePages` (`0x180044748`), and
  `TranslationProcess::ReleaseCodePages` (`0x180045ee0`).
- A compact tracked-page state is maintained by the
  `PublishedBlockPageStateHost::*` functions.

The page index stores entries with guest PC, guest mode, coverage metadata, and
an unlinkable published-code record. Tombstoned entries are skipped and removed
from bucket chains during walks.

## Translation And Publication

Cold translation is single-flight per guest PC and guest mode.
`Runtime::FindOrCreatePendingTranslation` (`0x180033f98`) searches an observed
2000-entry pending-translation array. The first thread becomes the owner; later
threads attach event-backed waiter records to the existing entry instead of
compiling the same block concurrently.

Before compiling, `Translate::TryReuseTranslatedBlock` (`0x1800385e0`) probes
the alternate parked cache family selected by guest mode and page compatibility.
A valid candidate is removed from the parked backend, inserted into the main
published backend, retained, and returned. A stale candidate is logically
unlinked.

New publication is split across several stages:

- `Translate::PublishTranslatedBlock` (`0x1800575f0`) reserves a guest-PC cache
  slot with sentinel `0xffe`, allocates aligned host-code storage, and drives
  commit/patching.
- `Translate::CommitPublishedBlockRecord` (`0x180036f30`) wires the raw block,
  callable entry, retain-prefix anchor, callback stub, and page-map metadata.
- `TranslationProcess::InsertPublishedBlockPageMapEntry` (`0x180036838`)
  inserts a 0x28-byte node containing hash link, block header, guest range/key,
  page/protection state, and guest mode.
- `PublishedCodeHost::RegisterBlockEntriesForThread` (`0x180044d10`) registers
  process entries and mirrors usable entries into a thread-local dispatch
  callback cache.
- Publication returns an epoch cookie; the thread accepts it through
  `GuestThread::UpdatePublishEpoch` before executing the target.

The pending table, parked families, and publication sentinel solve three
different races: duplicate compilation, protection-state incompatibility, and
partially visible publication.

## Code Lifetime

Host code is managed in 16 KiB pages. `TranslationProcess::RetainCodePages`
(`0x180044748`) increments a per-page retain count; first retain queues page
state work. `TranslationProcess::ReleaseCodePages` (`0x180045ee0`) decrements
the count and queues zero-count pages for deferred cleanup instead of freeing
them inline with unlink.

`Runtime::PublishedBlockStateReleaseWorker` (`0x180031ce0`) and
`Runtime::RunPublishedBlockStateDeferredReleaseLoop` (`0x180032428`) drain this
work on a runtime worker path. Logical invalidation, dispatch-cache rejection,
and physical code-page reuse are therefore distinct phases.

## Range Invalidation

`Runtime::InvalidateGuestPageMapEntriesForPage` (`0x180037760`) is the clearest
reference for the file-read/page-map invalidation path. It is not the only SMC
algorithm:

1. Select one guest-page bucket.
2. Skip tombstoned entries and reject non-overlapping covered ranges.
3. Append the guest PC and guest mode to a stack-local batch.
4. Flush at 64 entries through `Runtime::DispatchInvalidateBatch`
   (`0x180029e58`).
5. Unlink each published code-page entry with
   `Runtime::UnlinkCodePageEntry` (`0x180037ed8`).
6. Retain backing code pages across the unlink callback, mark the record
   invalid, then release the retained pages.

`DispatchInvalidateBatch` has two observed modes:

- A local mode invalidates the backend guest-PC entry and only calls the active
  thread callback when the guest mode matches.
- A process mode first invalidates backend entries, then walks registered
  thread callbacks under an exclusive list lock. If the batch exceeds a
  runtime threshold, it falls back to a coarser callback instead of continuing
  an unbounded per-entry fanout.

This separates discovery/unlink from notification and amortizes thread fanout.

`TranslationProcess::InvalidateTranslatedBlocks` (`0x1800389e8`) adds another
important behavior: invalidation may park/relink a block instead of destroying
it. The current page protection/tracking state and published-block flag `0x20`
select one of two alternate per-guest-mode cache families. If relinking is not
valid, the function batches notification and unlinks the entry. A precise
retain-prefix state can remain armed while the entry is parked.

## File Read Notifications

`Runtime::NotifyReadFile` (`0x1800211f8`) is not an unconditional whole-cache
invalidation:

- `FastSelfModThreshold` at observed process offset `+0x21324` can disable the
  path entirely.
- Pre-read and post-read notifications maintain page-aligned invalidation
  intervals with attributes/refcounts.
- `FastPageProtection` selects direct translated-block invalidation or the
  guest-page hash walk.
- Work is batched in groups of 64 guest PCs.
- The path coordinates sixteen lock stripes; the decompiler shows 16 acquire
  and release iterations with a 64-byte stride.
- Per-thread `pending_wake_armed`, `pending_flags`, and `invalidation_state`
  prevent missing an invalidation while avoiding permanent global exclusion.
- If a full flush is already pending at observed process offset `+0x212a8`,
  redundant page invalidation is skipped.

This design explains why invalidating every `ReadFile` buffer through one
global cache write gate scales poorly in cross86 even when most buffers do not
contain translated code.

## Instruction Cache Flush

`Runtime::FlushInstructionCache` (`0x180020610`) has three entry modes:

- an active guest thread and a non-empty range call
  `Runtime::TrackFlushInstructionCacheRange` (`0x180029340`);
- an active guest thread and an empty/global range invalidate that thread's
  complete code-cache view;
- no active guest thread queues cross-process flush work instead of mutating
  the cache directly.

The range helper does not simply skip data-only pages before synchronization.
For normal-sized ranges it arms the thread pending protocol, acquires one
coordination lock and all sixteen 64-byte-spaced exclusive stripes, marks
overlapping translation records, walks page-map buckets, batches guest-PC
notifications, and unlinks matching entries. Large ranges select progressively
coarser policies, including virtual-memory-region inspection and full flush.

The lock wrappers at `0x18008bf44`, `0x18008bf24`, `0x18008c0a4`, and
`0x18008c084` take explicit lock addresses. They are auxiliary OS-style lock
thunks, not parameterless global barriers. This matters when comparing them
with cross86's process-wide spinning `CacheInvalidationLock`: xtajit's 17-lock
sequence is striped and wait-capable even though it is conservative.

## Dirty Pages And Full Flush

Explicit dirty-page notification enters `Runtime::MarkGuestPageDirty`
(`0x1800a8ed0`):

1. `PrepareRangeCodeCacheFlush` (`0x180031b58`).
2. Stamp the guest page range before invalidation.
3. `InvalidateDirtyGuestPageRange` (`0x180030c60`).
4. Stamp the range again after invalidation.
5. Clear `pending_wake_armed` and signal when pending flag `0x20` is set.

The access stamp creates a validation window around the invalidation. This is
materially different from assuming that a cache generation sampled once is
sufficient.

`Runtime::InvalidateDirtyGuestPageRange` (`0x180030c60`) uses a different
algorithm from the page-map walker:

- save and set the current thread invalidation state;
- acquire a process coordination lock and all sixteen 64-byte-spaced cache
  stripes;
- scan the active translation-record array and mark records whose conservative
  guest range overlaps the dirty page;
- clear the tracked-page bitmap and invalidate the guest-PC range;
- release all stripes and restore the previous thread state.

The record is marked invalid before reclamation, so execution safety does not
depend on freeing host code while all threads are stopped. The scan is
expensive, but it is reserved for dirty/executable-write handling rather than
every file-read notification.

`Runtime::StampGuestPageRangeAccess` (`0x18004b8b8`) stores one `CNTVCT_EL0`
sample into a hashed stamp table for every covered 4 KiB page. The observed
index is `(page ^ (page >> 16)) % 0x3f37`.

Thread dispatch is invalidated separately by an epoch protocol. The contended
exit at `0x180021ca0` serializes the epoch increment and release-publishes it;
the changed-epoch exit at `0x180021d48` updates the CPU-area snapshot. Dispatch
compares against this snapshot, and `GuestThread::UpdatePublishEpoch`
(`0x180045258`) issues an instruction synchronization barrier when accepting a
new publication epoch.

Full flush is a separate, deliberately expensive protocol:

- `PrepareFullCodeCacheFlush` (`0x180031ac8`) sets the full-flush pending flag,
  propagates pending state to threads, signals cross-process work, and waits for
  armed translation-page probes to drain.
- `CommitFullCodeCacheFlush` (`0x180031c58`) clears the pending flag, propagates
  state again, and releases the extra exclusive depth.

Ordinary range invalidation should therefore not inherit full-flush locking.

## Native Callback Boundary

The reference for this section is the exact IDA image
`xtajit64se.dll` with SHA-256
`5730936b9de1ea8554a071656ec95b4c513a587aee53f8798968be898fb63b6b`.
The VM system copy is a different build and must not be used to correlate
runtime addresses with this database.

xtajit does not route every translated-to-native transfer through one generic
context export. `TranslationProcess::ClassifyDispatchCallbackTarget`
(`0x1800253e0`) validates a target thunk once and selects one of three installed
handlers:

- a relative-target handler when the dword immediately before the target has
  the encoded relative-thunk shape;
- a BLR-X16 handler when that dword is the ARM64 `BLR X16` opcode
  (`0xd63f0200`);
- a frame handler when the configured entry-thunk heuristic accepts the
  otherwise unrecognized aligned target.

Unrecognized targets are also recorded in a 128-entry observation ring. This
is target classification and handler installation, not a full classification
performed on every native call.

`DispatchCallback::HandleBlrX16Target` (`0x18001ee2c`) contains two materially
different paths. With no pending callback work it restores only the required FP
state, clears the in-simulation marker, and branches directly to the already
selected target with the live ABI argument registers. When pending work is
present it materializes the callback frame, including Q0-Q15 and the callback
continuation, calls `Runtime::ClearPendingGuestState`, then resumes through the
saved continuation. Failure handling serializes additional host state only on
the terminal slow path.

`DispatchCallback::InvokeAndReturn` (`0x18001e5b0`) is a fixed 31-instruction
bridge. It preserves Q6-Q15, copies stack arguments for the native call, invokes
the target through `BLR`, maps native X0 back to guest RAX in X8, restores the
preserved vector registers, and jumps directly back into dispatch. The three
mode-specific copies at `0x18001b150`, `0x18001c290`, and `0x18001d3c0` are
instruction-for-instruction identical except for their final return-to-entry
target.

The corresponding mode return thunks share the same four-way L0, secondary
IBTC, pending-work, and epoch checks. Mode0 and Mode1 differ only in the address
form used for one release store. Mode2 additionally reconstructs FPCR from the
packed guest FP state at two resume points. The modes therefore select FP and
return-entry policy around a common dispatch protocol; they are not separate
general-purpose callback ABIs.

`TranslationProcess::InstallDispatchEntryTrampolines` (`0x1800a4be8`) selects
and publishes one complete trampoline family at process initialization. On the
tested Windows 11 installation its selector fields choose the generic family:

- `DispatchCallback::HandleBlrX16Target` at `0x18001ee2c`;
- `DispatchCallback::PrepareCallbackFrame` at `0x18001e62c`;
- `DispatchCallback::InvokeAndReturn` at `0x18001e5b0`;
- `Export::DispatchJump` at `0x18001e7c0`.

The last name is intentional. The exported dispatch body is also the generic
native-return redispatch target. It switches back to the simulator stack and
tries the per-thread L0 entry, four-way IBTC, pending-work bits, and publication
epoch before materializing a callback frame. The mode-specific families patch
that same public entry to a dedicated `RetToEntryThunkMode*`; the generic family
uses the original `DispatchJump` body directly.

The normal BLR-X16 path is entirely thread-local. Its release/acquire pending
checks operate on the current simulator stack/TEB state, and the only process
global read in the direct dispatch path is the publication epoch. No callback
counter, patch-window lock, or handler-classification table is touched for a
previously installed no-pending transfer. Full GPR/SIMD serialization appears
only after a pending check fails.

### Lazy FP State Machine

The high nibble of the packed state in X5 is a state machine, not four
independent dirty flags. The observed transitions are:

- direct dispatch writes X5[59:56] = `8`; hardware remains in native-compatible
  FP state and integer-only translated code does not touch FPCR/FPSR;
- `Emit::SetFpcrFpsrForGuestRounding` (`0x1800164d0`) materializes guest FP
  state on first demand and writes state `4`; from state `8` it first snapshots
  native FPCR, while other source states reuse saved FPCR/FPSR;
- `Runtime::SyncFpcrRoundingMode` (`0x180016554`) performs a narrower guest-FPCR
  materialization and writes state `2`, saving only the registers required by
  the source state;
- callback/context slow paths normalize the snapshot and write state `1` before
  handing it to runtime code.

The no-pending BLR-X16 path consumes this state directly. State `8` branches to
the native target without any FP system-register access. Other states restore
saved FPCR and conditionally FPSR according to bits 59 and 58. Consequently,
xtajit can cross an arbitrary number of integer-only translated blocks and
native leaf calls while FP state remains native-compatible. FP-using generated
code pays the materialization cost once, when it first needs the guest state.

This rules out an unsafe shortcut in cross86: removing its FPCR save/restore from
the native exit without tracking the active hardware state would corrupt MXCSR
control. FPSR is different: MXCSR status is volatile across x64 calls, so the
native exit neither saves nor restores it. A native leaf, an export of known signature
that only computes in volatile registers and accesses memory, skips the exit on
calls and on the jumps of import thunks. A fault in one calls it again through the
exit, where it faults again in the state of a native call. Alignment requires a per-thread lazy state plus compile-time
knowledge of which continuation blocks need guest FP. All externally observable
slow exits must first synchronize the lazy state into `GuestContext`.

A matched 250 ms benchmark with five process samples separates API-specific
cost from the generic boundary. `QueryPerformanceCounter` measured 21.176 ns
per call on xtajit and 123.555 ns on cross86 (5.835x), while
`GetCurrentThreadId` measured 1.021 ns and 1.532 ns (1.500x). Disassembly
confirms both calls remain inside the x64 loop. The large QPC gap must therefore
not be generalized to every native transition until its API-specific thunk and
timer implementation are identified.

## Current cross86 Mismatch

cross86 already has useful pieces:

- sharded guest-PC entries;
- a guest-page coverage index;
- generation validation;
- reusable compiled code;
- an SMC tracker.

The remaining architectural mismatch is that
`BlockCache::detach_selected_guest_ranges` takes a process-wide
`CacheInvalidationLock` writer and `publish_lock` before selecting and removing
units. Cached dispatch also participates in the corresponding read gate.
Read-file and unmap notifications therefore serialize unrelated translated
execution during loading.

The native callback boundary has a separate mismatch. cross86 already records
a native shadow frame and a host continuation, but every native transfer still
runs unconditional guest-FP leave/enter code and serializes arithmetic flags
through `GuestContext`. The generated native-exit stub saves PF/AF in its native
stack frame, yet its continuation reconstructs those values from the context
instead of consuming the saved pair directly. xtajit keeps the ABI-compatible
state live on the fast path and materializes its larger callback frame only for
pending or failure work.

The exact-reference benchmark isolates this mismatch. A direct native leaf is
4.170 ns on xtajit and 110.335 ns on cross86 (26.459x); an indirect native leaf
is 3.821 ns and 110.928 ns (29.031x). Explicit FP-control and FP-status changes
reduce the ratio to 2.440x and 2.680x because both translators then have useful
FP work to perform. At four threads the native-leaf ratio grows to roughly
116x, while a four-thread translated-only workload is 6.696 ns/op on xtajit and
7.734 ns/op on cross86 (1.155x). Fixed-iteration runs exclude process/thread
startup as the cause. The scaling collapse is therefore native-boundary state
traffic, not a general cross86 threading problem.

A seven-second cross86 `native-leaf` CSwitch trace attributed substantial time
to generated code and runtime lookup paths, but ARM64EC stack unwinding retained
stale `cross86_regular_entry` frames. Hardware execute breakpoints did not reach
the regular entry, shadow range/RSP/RIP miss labels, or 1000 return-cache misses
during 1,048,576 measured calls. Those stacks must not be interpreted as one
Rust dispatcher round trip per call. The remaining measured fixed cost is in
the successful generated native-exit/shadow-resume path itself.

## Alignment Plan

Implement and validate these steps independently:

1. Add invalidation request classification and counters: empty page set,
   sparse page set, dense range, and full flush.
2. Split notification policy: page-indexed file-read/map invalidation versus a
   conservative dirty-write path. Do not force both through one algorithm.
3. Make page-index discovery lock only the affected page buckets and return a
   deduplicated retirement batch.
4. Add parked cache families for temporarily incompatible page-protection
   state so reusable translations can be relinked instead of recompiled.
5. Separate logical unlink from code-page reclamation. Keep retired code alive
   until all dispatch epochs that could reference it have quiesced.
6. Replace the normal dispatch read gate with thread-local epoch validation.
7. Batch guest-PC unlink and direct-link disconnection before thread
   notification.
8. Add page access stamps around SMC invalidation and compilation publication.
9. Reserve global stop-the-world coordination for explicit full-cache flush.
10. Model `ReadFile` pre/post intervals so data-only reads can avoid touching the
   code cache after a cheap page-index test.
11. Add a packed native-transition state owned by each ARM64EC thread. Preserve
    live guest state in registers/the native frame and defer `GuestContext`
    flag, MXCSR, and call/return-pointer stores on the no-pending path.
12. Materialize that packed state before every pending, fault, suspend, regular
    dispatcher, or external-context observation path. The fast return must
    validate the native shadow frame and consume the packed state directly.

Each step must have concurrency tests, the Steam gate, and an xtajit/cross86
benchmark result before the next step is committed.

## Open Questions

- Exact bit meanings beyond pending flag `0x20`.
- Exact ownership and memory-order contract of the sixteen lock stripes.
- Whether the page hash modulus is configuration-dependent.
- The threshold and fallback behavior used by large invalidate batches.
- Exact sizing and replacement policy outside the observed four-way L0 and
  secondary IBTC sets.
- How publication epochs compose with page access stamps during simultaneous
  translation and SMC.
- Whether `FastSelfModThreshold` is adaptive or only configuration-driven.
- Whether QPC uses a dedicated xtajit callback/helper instead of the ordinary
  BLR-X16 native boundary.

These must remain explicit unknowns until confirmed by another call-site,
instruction-level analysis, or a controlled benchmark.
