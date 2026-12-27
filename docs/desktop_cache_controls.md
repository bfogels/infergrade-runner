# Explicit managed-download cache controls

Models offers Keep, per-download deletion and Clear unkept Runner downloads. Only a newly verified Runner installation recorded with the exact file identity is managed. Earlier/unowned files, partial downloads, symlinks and external model folders are preserved by these controls; a modified/replaced file loses deletion eligibility. The starter download uses the same pinned core resolver and ownership path. There is no automatic eviction in this slice.

Python readers hold shared OS leases before resolving/verifying/preflighting models, through execution and subprocess cleanup. Worker listeners also hold the local default/host cache lease throughout listening, protecting locally queued work. Parsed custom cache roots, file URIs and canonical targets of local aliases are included. Native work leases the default cache; a selected model in a custom managed cache additionally retains its canonical-parent lease inside the actual blocking diagnostic. Cleanup takes a nonblocking exclusive lease plus serialized metadata lock; Keep/last-use metadata uses the same lock order. Native maintenance fences new work admission. Idle offline Runner does not reserve unknown remote jobs; no such protection is claimed. Explicit legacy CLI partial-prune behavior remains available, now fenced against current leased clients. Older executables do not participate in the new lease protocol.

## Download budget foundation

`infergrade cache --limit-gb 25` persists an owned-download cap; 50, 100 and 200 GB are also supported. `--limit-gb none` removes the cap, which is the default. `--budget-status` reports owned, kept, reserved and physical disk bytes. Unowned files are excluded from the owned-download total; they still consume physical disk space.

Enabled budgets require a verified expected byte size and reserve capacity before network or temporary-file creation. A serialized producer lease prevents concurrent downloads from exceeding the cap; a crash releases its lease and stale reservation metadata cannot consume future capacity. Cached verified models remain readable at the cap. Physical free-space admission remains separate.

`--limit-gb 25 --trim-oldest` explicitly removes the oldest eligible unkept downloads only when necessary to lower the cap. Kept, replaced, unowned and partial files are preserved. An active listener or execution blocks trimming; policy changes are refused during downloads. If eligible files cannot satisfy the requested cap, files and policy remain unchanged. There is no automatic eviction on download admission in this foundation. Desktop controls and durable reservations for offline remote queued jobs remain separate work.

Budget metadata is read through bounded regular-file descriptors, with nonblocking/no-follow flags where supported; FIFO, link replacement and growth regression tests exercise this boundary. This does not extend protection to older executables outside the lease protocol.

## Desktop storage controls

Models shows confirmed owned-download usage, kept bytes, live reservation bytes and physical disk capacity/free space. Units are GiB (1024-based). The meter shows owned downloads as a proportion of a saved cap; it is hidden for no limit or unknown state. Discovery is not a complete disk inventory, so the UI does not invent a total for other applications' models or add reservations to installed usage.

The 25/50/100/200 GiB and no-limit selector changes only after native confirmation. Lowering below owned usage asks before oldest eligible unkept trimming. Cancel preserves the old setting; errors retain the last confirmation and disable further changes until refresh. Active work/listening is never stopped automatically. Offline remote queued jobs are not locally reserved by this slice, and download admission does not automatically evict.

Fixed local IPC status/set commands use a bounded, 45-second supervised helper with a closed scalar projection and an environment allowlist. Read/nontrim updates retain a work guard; trimming retains a maintenance guard instead, avoiding a shared-cache lease that would block deletion. Failed termination or event-channel loss retains the cleanup/exit fence. The helper always uses the native default cache root; renderer paths and command arguments are not accepted. `cache --budget-status --limit-gb 25` likewise returns only the confirmed scalar budget, excluding artifact-list metadata.
