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
   first probes a compact L0 availability bitmap.
2. `Export::DispatchJump` (`0x18001e7c0`) and the begin path use a four-way
   indirect branch target cache associated with the guest thread/CPU area.
3. Cached targets are validated against a publication epoch before transfer.
4. `Runtime::IbtcLookupAndDispatch` (`0x180019e00`),
   `Runtime::IbtcDispatchLookup` (`0x180019f24`), and
   `Runtime::DispatchProbeViaIbtc` (`0x18001a034`) handle progressively slower
   probes.
5. Epoch disagreement exits through `Runtime::EpochContendedExit`
   (`0x180021ca0`) or `Runtime::EpochChangedExit` (`0x180021d48`).
6. `GuestThread::UpdatePublishEpoch` (`0x180045258`) publishes the accepted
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

## Range Invalidation

`Runtime::InvalidateGuestPageMapEntriesForPage` (`0x180037760`) is the clearest
reference for ordinary invalidation:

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

Full flush is a separate, deliberately expensive protocol:

- `PrepareFullCodeCacheFlush` (`0x180031ac8`) sets the full-flush pending flag,
  propagates pending state to threads, signals cross-process work, and waits for
  armed translation-page probes to drain.
- `CommitFullCodeCacheFlush` (`0x180031c58`) clears the pending flag, propagates
  state again, and releases the extra exclusive depth.

Ordinary range invalidation should therefore not inherit full-flush locking.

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

## Alignment Plan

Implement and validate these steps independently:

1. Add invalidation request classification and counters: empty page set,
   sparse page set, dense range, and full flush.
2. Make page-index discovery lock only the affected page buckets and return a
   deduplicated retirement batch.
3. Separate logical unlink from code-page reclamation. Keep retired code alive
   until all dispatch epochs that could reference it have quiesced.
4. Replace the normal dispatch read gate with thread-local epoch validation.
5. Batch guest-PC unlink and direct-link disconnection before thread
   notification.
6. Add page access stamps around SMC invalidation and compilation publication.
7. Reserve global stop-the-world coordination for explicit full-cache flush.
8. Model `ReadFile` pre/post intervals so data-only reads can avoid touching the
   code cache after a cheap page-index test.

Each step must have concurrency tests, the Steam gate, and an xtajit/cross86
benchmark result before the next step is committed.

## Open Questions

- Exact bit meanings beyond pending flag `0x20`.
- Exact ownership and memory-order contract of the sixteen lock stripes.
- Whether the page hash modulus is configuration-dependent.
- The threshold and fallback behavior used by large invalidate batches.
- Exact L0 bitmap and four-way IBTC replacement policy.
- How publication epochs compose with page access stamps during simultaneous
  translation and SMC.
- Whether `FastSelfModThreshold` is adaptive or only configuration-driven.

These must remain explicit unknowns until confirmed by another call-site,
instruction-level analysis, or a controlled benchmark.
