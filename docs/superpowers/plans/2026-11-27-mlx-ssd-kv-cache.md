# SSD-Backed KV Cache for Ollama's MLX Runner Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port magnitude's SSD cold tier to Ollama's MLX runner: spill evicted prefix-cache state to SSD, restore it on a later request or after a runner reload, and cap in-memory snapshots so the runner stops growing to ~145 GB.

**Architecture:** Same shape as magnitude: a hook that fires on every cache eviction before state drops, spills a whole-prefix entry (token path + state) through an async writer; a decision on each request (`PreferDisk`) that restores a deeper disk entry instead of prefilling; and a spill of the newest entries at unload. Entries are flat, keyed by hash of identity + token path + method + position, found by deepest token-prefix lookup. Only the cache plumbing differs, because Ollama's cache is a trie of per-node snapshots rather than a list of checkpoints.

**Tech Stack:** Go, MLX via `github.com/ollama/ollama/mlx`, stdlib (`crypto/sha256`, `encoding/json`, `os`, goroutines and channels).

**Spec:** The magnitude implementation is the spec. Read these before starting:
- `~/repos/magnitude/inference/engine/scheduler/src/cold_tier.rs` (format, index, store, lock, recovery, GC)
- `~/repos/magnitude/inference/engine/scheduler/src/owner.rs` lines ~1583-1660 (spill hook), ~1893 (`spill_on_unload`), ~3431-3570 (`cold_restore`, `resume_cold`)
- `~/repos/magnitude/scripts/ssd-cache-report.py` (the log lines it parses)
- Footprint cause: `mlxrunner/retention.go` `trimSnapshots` sets `limitBytes = math.MaxInt64` whenever the memory monitor works, so paged-out snapshots grow until host pressure (measured 145 GB physical footprint with a 20 GB model).
- Source baseline: upstream tag `v0.40.17` (installed version).

## Magnitude pattern → Ollama mapping

| Magnitude | Ollama port | Deviation? |
|---|---|---|
| `EntryKey` = blake3(identity, tokens, conditioning, method, position), length-prefixed | same fields, length-prefixed, `sha256` | **Yes: sha256.** Ollama has no blake3 dependency; the hash is only for identity and integrity. |
| Entry file: magic, version, header check, table length, JSON table, blobs, per-region hash | same container, magic `OLLCOLD1`, per-region sha256 | Hash only |
| `ColdIndex`: LRU clock, `pending` set, `victims(budget)`, `lookup_deepest(tokens, bound, method)`, JSON persistence | same | No |
| `ColdTier`: writer thread + job/result channels, `can_spill`, `finish()`, reader thread on load, evict-on-error | writer goroutine + channels, same API | No |
| `.lock` file with pid, live lock means restore-only, stale lock taken over | same | No |
| `recover`: delete `.tmp`, index rows without files, files not in index | same | No |
| `atomic_write`: `.tmp`, fsync, rename, fsync dir | same | No |
| `<state dir>/<hex identity>/entries/<key>.bin` + `index.json`; `collect_identity_dirs` GC | same, `.bin` extension | No |
| `restore_worthwhile` / `prefer_disk` with 3 GB/s and 1.5 ms/token | same constants, env-overridable | Task 7 recalibrates |
| `on_evict` hook runs before evicted state drops; skips when conditioning (media) present, draft not spillable, tier not `can_spill`, or export unsupported (`skip_unsupported=true`) | hook in `evictNode` with the same skips | No |
| Entry = one whole checkpoint | Entry = path root→node: each path node's per-layer snapshots as regions in order, plus node boundaries in the meta JSON | **Yes: trie.** KV snapshots only cover their node's edge, and restoring needs continuous history from the root. Entries therefore duplicate shared prefixes, exactly as magnitude's whole checkpoints do. |
| `PointTag` Branch/PromptBoundary/Terminal | not stored; leaf eviction is Terminal-like, interior-node eviction is Branch-like | Simplification |
| `spill_on_unload`: newest 3 checkpoints pinned, `evict_all(3)`, then `finish()` | spill the 3 most recently used nodes holding snapshots, then `Finish()`, before the runner exits | No |
| Memory-pressure unload also spills | falls out of eviction: `trimHistory` → `evictColdHistory` → `evictNode` → hook | No |
| Log lines: `cold-tier decision/restore/spill/write`, `skip_unsupported` | identical message text and field names so `scripts/ssd-cache-report.py` can parse Ollama logs | No |
| "Report prompt tokens restored from SSD in serving usage" | not ported: would change Ollama's public API | Skipped (YAGNI) |
| (none) | `OLLAMA_KV_RAM_BYTES` cap on in-memory snapshots | **Added.** The reason this project exists; magnitude has its own memory heap. |

## Global Constraints

- Base on upstream tag `v0.40.17`, branch `ssd-kv-cache`. Commits stay on that branch; do not push upstream.
- Off by default: no disk I/O unless `OLLAMA_KV_DISK_DIR` is set.
- New env vars via `envconfig`: `OLLAMA_KV_DISK_DIR` (string), `OLLAMA_KV_DISK_BYTES` (int, default 64 GiB), `OLLAMA_KV_RAM_BYTES` (int, default 0 = current behavior), `OLLAMA_KV_DISK_GBPS` (float, default 3), `OLLAMA_KV_PREFILL_MS_PER_TOKEN` (float, default 1.5).
- Entry files are `<64 hex>.bin`, temp files `.bin.tmp`; per-identity directory name is the 64-hex identity.
- A wrong restore corrupts output silently. Any identity mismatch, hash mismatch or decode error drops the entry and falls back to prefill. Decoding never panics or indexes out of range.
- No new module dependencies. `go vet` and `gofmt` clean.

## Review Focus

- Runner killed mid-write: `.tmp` file and an index row without a file are cleaned on next `Open`.
- Same tokens under a different model digest, KV cache type, draft lookahead, method or runner version: cache miss.
- Two `ollama serve` processes (two are running today) opening the same directory: the second is restore-only, never writes.
- Request with media items: nodes covering media never spill.
- Disk full or unwritable directory: one warning, request still succeeds.
- Corrupt or truncated entry: dropped, request prefills normally.
- A disk entry equal to or longer than the request (no decode seed left): not chosen (`bound`).

## File Structure

- Create `mlxrunner/coldtier/key.go`: `EntryKey`, `EntryKeyFor`, `RestoreWorthwhile`, `PreferDisk`.
- Create `mlxrunner/coldtier/entry.go`: `SpillPayload`, `EncodeEntry`, `DecodeEntry`.
- Create `mlxrunner/coldtier/index.go`: `Index`.
- Create `mlxrunner/coldtier/store.go`: `Tier` (open, lock, recover, writer, load, finish), `CollectIdentityDirs`.
- Create `mlxrunner/cache/codec.go`: snapshot ↔ regions.
- Modify `mlx/array.go`: `Bytes` and `FromBytes`.
- Modify `mlxrunner/prefix_cache.go`: eviction hook, restore, `spillOnUnload`.
- Modify `mlxrunner/retention.go`: RAM cap.
- Modify `mlxrunner/runner.go`, `mlxrunner/server.go`, `envconfig/config.go`: wiring and config.

---

### Task 0: Working tree and baseline

**Files:** `~/repos/ollama` (empty git repo, no commits, no remote)

- [ ] **Step 1:** `git remote add origin https://github.com/ollama/ollama.git && git fetch --depth 1 origin tag v0.40.17 && git checkout -b ssd-kv-cache v0.40.17`. The untracked `docs/superpowers/` directory does not collide with upstream paths.
- [ ] **Step 2:** Build MLX per `docs/development.md` (Metal), then `go build .`. Expected: `./ollama --version` prints `0.40.17`.
- [ ] **Step 3:** `go test ./mlxrunner/... -count=1`. Expected: PASS. Note any pre-existing failures in Task 1's commit message.
- [ ] **Step 4:** `git add docs/superpowers && git commit -m "docs: SSD KV cache plan"`.

### Task 1: Snapshot codec and raw array bytes (gating spike)

**Files:**
- Modify: `mlx/array.go`
- Create: `mlxrunner/cache/codec.go`
- Test: `mlx/array_bytes_test.go`, `mlxrunner/cache/codec_test.go`

**Interfaces:**
- Produces:
  - `func (t *Array) Bytes() []byte` (evals, copies out, row-major) and `func FromBytes(b []byte, shape []int, dtype DType) *Array`
  - `type Region struct{ Name string; Bytes []byte }`
  - `func EncodeSnapshot(s Snapshot) (regions []Region, meta map[string]any, ok bool)`: `ok == false` means unsupported (hidden-output snapshots, unknown kinds, drafts that cannot spill); the caller skips the whole entry and logs `skip_unsupported=true`.
  - `func DecodeSnapshot(regions []Region, meta map[string]any) (Snapshot, error)`

- [ ] **Step 1:** Find which cache kinds `inkling2_loop` builds (read `mlxrunner/model/` for inkling and its draft/MTP caches). Record one line per kind atop `codec.go`. If any kind is outside `*KVCache`, `*RotatingKVCache`, `*RecurrentCache`, mark it unsupported for now (spill skips it) and tell the user before continuing.
- [ ] **Step 2:** Write failing tests: `TestArrayBytesRoundTrip` (bf16, f16, uint8, int32), `TestCodecRoundTripKV`, `TestCodecRoundTripRotating`, `TestCodecRoundTripRecurrent` (fill, snapshot, encode, decode, `Restore` into a fresh cache; assert state bytes equal and `Offset()` equal), `TestCodecLazySnapshotMatchesMaterialized`, `TestCodecHiddenNotSpillable`.
- [ ] **Step 3:** `go test ./mlx ./mlxrunner/cache -run 'Bytes|Codec' -v`. Expected: FAIL (undefined).
- [ ] **Step 4:** Implement. `Bytes` goes through `View(DTypeUint8)` and the C `mlx_array_data_uint8` accessor; `FromBytes` reuses the `mlx_array_new_data` path at `mlx/array.go:106`. `EncodeSnapshot` type-switches on the three snapshot structs, calls the existing `copyOut` on lazy ones, and records dtype and shape per region in `meta`.
- [ ] **Step 5:** Re-run. Expected: PASS. **Step 6:** commit `feat(mlx): raw array bytes and snapshot codec`.

### Task 2: Cold tier pure core

**Files:**
- Create: `mlxrunner/coldtier/key.go`, `entry.go`, `index.go`
- Test: `mlxrunner/coldtier/{key,entry,index}_test.go`

**Interfaces:**
- Produces:
  - `type EntryKey [32]byte` with `Hex() string`, `ParseKey(string) (EntryKey, bool)` (exactly 64 chars of `[0-9a-f]`)
  - `func EntryKeyFor(identity []byte, tokens []int32, conditioning []byte, method string, position int) EntryKey`: sha256 over each input prefixed by its length as little-endian uint64, in that order
  - `func RestoreWorthwhile(bytes int64, position int) bool`: `float64(bytes)/(gbps*1e9) < float64(position)*msPerToken/1000`
  - `func PreferDisk(memDepth, diskDepth int, bytes int64) bool`: `diskDepth > memDepth && RestoreWorthwhile(bytes, diskDepth-memDepth)`
  - `type SpillPayload struct{ Key EntryKey; Tokens []int32; Position int; MetaJSON string; Regions []cache.Region }`
  - `func EncodeEntry(p SpillPayload) []byte` and `func DecodeEntry(b []byte) (SpillPayload, error)`: magic `OLLCOLD1`, u32 version `1`, u32 header check (first 4 bytes of sha256 of the table), u64 table length, JSON table (key, tokens, position, meta, regions with name, offset, len, sha256), blobs back to back, all little-endian
  - `type Index` with `Insert(key, tokens, bytes)`, `SetMethod`, `MarkPending`, `ClearPending`, `IsPending`, `Touch`, `Remove`, `TotalBytes`, `Victims(budget) []EntryKey` (LRU first; zero budget names all), `LookupDeepest(tokens []int32, bound int, method string) (key EntryKey, depth int, bytes int64, ok bool)`, `Keys`, `ToJSON`, `FromJSON`
  - `LookupDeepest` semantics copied from magnitude: entry tokens must be a non-empty prefix of the query, strictly shorter than `bound`, not pending, method matches (an entry with no recorded method matches any); ties go to the larger last-use.

- [ ] **Step 1:** Port magnitude's unit tests for these (they live in the `#[cfg(test)]` modules of `cold_tier.rs`) to Go under the same names where possible. At minimum: `TestEntryKeyEachInputMatters`, `TestEntryKeyHexRoundTrip`, `TestPreferDisk` (disk not deeper is false; 3 GB over 100 extra tokens is false; 300 MB over 10 000 extra tokens is true), `TestEncodeDecodeRoundTrip`, `TestDecodeRejectsTruncatedAndFlipped` (every prefix length and every flipped header byte returns an error, never panics), `TestLookupDeepestBoundMethodPending`, `TestVictimsLRUUntilUnderBudget`, `TestIndexJSONRoundTrip`.
- [ ] **Step 2:** `go test ./mlxrunner/coldtier` → FAIL. **Step 3:** implement. **Step 4:** → PASS. **Step 5:** commit `feat(mlxrunner): cold tier key, entry format and index`.

### Task 3: Cold tier store

**Files:**
- Create: `mlxrunner/coldtier/store.go`
- Test: `mlxrunner/coldtier/store_test.go`

**Interfaces:**
- Consumes: Task 2 types.
- Produces:
  - `func Open(dir string, budget int64) (*Tier, error)`: creates `dir/entries`, takes `dir/.lock` (pid; live lock → restore-only; stale → take over), loads `dir/index.json`, runs recovery when allowed to spill, starts the writer goroutine
  - `(*Tier).CanSpill() bool`
  - `(*Tier).Spill(p SpillPayload, method string)`: encode, index, mark pending, queue the write, queue deletes for `Victims(budget)`, queue an index write
  - `(*Tier).DrainResults()`: failed writes are removed from the index and their files deleted
  - `(*Tier).LookupDeepest(tokens []int32, bound int, method string) (EntryKey, int, int64, bool)`
  - `(*Tier).Load(key EntryKey) (SpillPayload, error)`: pending entries return an error without eviction; otherwise read and decode on a reader goroutine and block; verify the decoded key; on any error evict the key, delete its file, requeue the index
  - `(*Tier).Remove(key)`, `(*Tier).Finish()` (close the job channel, wait for the writer; no spills afterward), `(*Tier).Close()` (Finish plus remove `.lock` when held)
  - `func CollectIdentityDirs(stateDir, current string, totalBudget int64) ([]string, error)`: remove 64-hex identity dirs oldest `index.json` mtime first until the sum fits; never `current` and never a dir whose `.lock` names a live pid
  - Write path: `.tmp`, fsync, rename, fsync parent directory. Log `cold-tier write bytes= write_ms=`.

- [ ] **Step 1:** Port magnitude's store tests (same file, test module) using `t.TempDir()`: spill then load round trip; `Open` removes `.tmp` files, drops index rows without a file and removes files not in the index; reopen rebuilds from `index.json`; corrupt file → `Load` errors and the key is gone; live lock → `CanSpill()` false and `Spill` writes nothing; stale lock (dead pid) → taken; budget evicts LRU; `Finish` leaves every queued write on disk; `CollectIdentityDirs` keeps current and locked dirs; unwritable directory → `Spill` logs and does not panic.
- [ ] **Step 2:** → FAIL. **Step 3:** implement. **Step 4:** `go test ./mlxrunner/coldtier -race` → PASS. **Step 5:** commit `feat(mlxrunner): cold tier store`.

### Task 4: Spill on eviction

**Files:**
- Modify: `mlxrunner/prefix_cache.go` (`prefixCache` struct; `evictNode`, around line 908)
- Test: `mlxrunner/prefix_cache_coldtier_test.go`

**Interfaces:**
- Consumes: `coldtier.Tier.Spill`, `EntryKeyFor`, `cache.EncodeSnapshot`.
- Produces: `prefixCache.cold *coldtier.Tier` (nil = disabled), `prefixCache.identity []byte`, `prefixCache.method string`, and `func (c *prefixCache) spillNode(n *trieNode)`.

- [ ] **Step 1:** Write failing tests with the fixtures in `prefix_cache_test.go`:
  - `TestEvictLeafSpillsPathToCold`: evicting a leaf yields an index entry whose tokens are the root→leaf path and whose position is the leaf's `endOffset`.
  - `TestEvictInteriorNodeSpillsItsPath`.
  - `TestEvictMediaNodeNotSpilled`.
  - `TestEvictUnsupportedSnapshotSkippedAndLogged` (log contains `skip_unsupported=true`).
  - `TestEvictWhenTierRestoreOnlyNoSpill`.
  - `TestEvictWithoutTierUnchanged`.
- [ ] **Step 2:** → FAIL. **Step 3:** implement `spillNode`: skip when `cold == nil || !cold.CanSpill()` or the path covers media; `mlx.DefaultStream().Synchronize()`; encode each path node's per-layer snapshots into regions named `n<i>.l<j>.<part>` with node boundaries (`endOffset` list) in the meta JSON; compute the key from the path tokens, `c.method` and the node's `endOffset`; call `Spill`; log `cold-tier spill spill_bytes= spill_ms=`. Call it first thing in `evictNode`, before `removeNode`/`mergeWithChild`. Call `cold.DrainResults()` at the top of `trimSnapshots` in `retention.go`.
- [ ] **Step 4:** `go test ./mlxrunner -run 'Evict|Cold' -v` → PASS. **Step 5:** commit `feat(mlxrunner): spill evicted nodes to the cold tier`.

### Task 5: Restore on request

**Files:**
- Modify: `mlxrunner/prefix_cache.go` (`beginAt`, after the first `findBestMatch`)
- Test: `mlxrunner/prefix_cache_coldtier_test.go`

**Interfaces:**
- Produces: `func (c *prefixCache) restoreCold(effInputs []uint32, keys []trieKey, memMatched, bound int) bool`; true means the trie now holds a restored chain and `beginAt` re-runs `findBestMatch`.

- [ ] **Step 1:** Failing tests:
  - `TestBeginRestoresEvictedPrefix`: fill, evict all (spilled), `begin` with the same tokens; only the decode seed remains to prefill.
  - `TestBeginPrefersMemoryWhenNotShallower`.
  - `TestBeginDecisionLog` (log has `cold-tier decision mem_depth= disk_depth= disk_bytes= resume_bound= chosen=` with `fresh`, `memory` and `disk` cases).
  - `TestBeginSkipsDiskWhenSlowerThanPrefill`.
  - `TestBeginCorruptEntryFallsBack` (entry dropped, normal prefill, no panic).
  - `TestBeginEntryAtBoundNotChosen`.
  - `TestRestoreRespectsWholeStateInvariant` (recurrent/rotating layers).
- [ ] **Step 2:** → FAIL. **Step 3:** implement as `cold_restore` + `resume_cold`: `LookupDeepest(tokens, bound, method)`, `PreferDisk(memDepth, depth, bytes)`, log the decision, `Load`, rebuild the nodes from the stored boundaries, attach as paged-out nodes with `setSnapshots` and update `pagedOutBytes` (this is magnitude's `retain`, so later requests hit memory), on any failure `Remove` the key and return false. Log `cold-tier restore restore_hit=true position= bytes= restore_ms=`.
- [ ] **Step 4:** `go test ./mlxrunner -count=1` → PASS including every pre-existing test. **Step 5:** commit `feat(mlxrunner): restore prefixes from the cold tier`.

### Task 6: Spill on unload, identity, config

**Files:**
- Modify: `envconfig/config.go`, `mlxrunner/runner.go:242` (`Runner.Close`), `mlxrunner/server.go`, `mlxrunner/prefix_cache.go`
- Test: `mlxrunner/prefix_cache_coldtier_test.go`, `envconfig/config_test.go`

**Interfaces:**
- Produces: `func (c *prefixCache) spillOnUnload()` with `const unloadSpillLimit = 3 // ponytail: three newest nodes, as magnitude; raise if the unload deadline allows`. It pages out the active path, spills the 3 most recently used nodes that hold snapshots, then calls `cold.Finish()`.
- Identity (hex of sha256 over length-prefixed): model blob digests, `OLLAMA_KV_CACHE_TYPE`, draft lookahead, cache layout kinds from Task 1, MLX version, Ollama version. The tier directory is `<OLLAMA_KV_DISK_DIR>/<identity hex>`. On open, call `CollectIdentityDirs(dir, identityHex, budget)`.

- [ ] **Step 1:** Failing tests: `TestUnloadSpillsNewestThenFinishes` (after `spillOnUnload` all three entries are on disk without waiting); `TestReopenRestores` (new `prefixCache` + `Tier` over the same dir restores); `TestIdentityChangeMisses` (change each identity input in turn); `TestEnvDefaults` (tier disabled when `OLLAMA_KV_DISK_DIR` is empty; budget default 64 GiB).
- [ ] **Step 2:** → FAIL. **Step 3:** implement. Confirm that an idle unload (`ollama stop <model>`) reaches `Runner.Close` by logging there and trying it; if the runner is signalled without running defers, add a SIGTERM handler in `server.go` that calls `spillOnUnload` then `Close`.
- [ ] **Step 4:** `go test ./envconfig ./mlxrunner -count=1 -race` → PASS. **Step 5:** commit `feat(mlxrunner): spill on unload and wire cold tier config`.

### Task 7: RAM cap, measurement, calibration

**Files:**
- Modify: `mlxrunner/retention.go` (`trimSnapshots`, the `limitBytes = math.MaxInt64` assignments)
- Test: `mlxrunner/retention_test.go`
- Create: `docs/kv-disk-cache.md`

- [ ] **Step 1:** Failing test `TestTrimUsesConfiguredRAMCap`: with `OLLAMA_KV_RAM_BYTES=1<<30` and a monitor reporting plenty of memory, each cache's `limitBytes` is `(1<<30)/max(1, parallel)`; unset keeps `MaxInt64`.
- [ ] **Step 2:** → FAIL. **Step 3:** implement; overshoot is handled by the existing `enforceEvictionPolicy`, which now spills through Task 4. **Step 4:** `go test ./mlxrunner -count=1` → PASS.
- [ ] **Step 5:** Measure on the real model. Run the branch's `ollama serve` with `OLLAMA_KV_DISK_DIR=$HOME/.ollama/kvcache OLLAMA_KV_RAM_BYTES=8589934592`. Send the same ~20k-token prompt twice, `ollama stop inkling-2-mini`, send it a third time. Expected: third request's `prompt_eval_duration` far below the first, a `cold-tier restore` log line, and `vmmap -summary <runner pid> | grep 'Physical footprint'` near weights plus 8 GB, not 145 GB. Point `~/repos/magnitude/scripts/ssd-cache-report.py` at the Ollama logs to check the log lines parse (it hardcodes magnitude's paths and a `worker.pid=` timestamp; adapt via arguments rather than editing magnitude).
- [ ] **Step 6:** Recalibrate `OLLAMA_KV_DISK_GBPS` and `OLLAMA_KV_PREFILL_MS_PER_TOKEN` defaults from the measured read rate and prefill tokens/s; put the numbers in the commit message.
- [ ] **Step 7:** Write `docs/kv-disk-cache.md` (env vars, how to verify). Commit `feat(mlxrunner): RAM cap for snapshots, docs`.

## Self-Review Notes

- **Coverage vs magnitude:** spill hook (4), restore decision (5), unload spill (6), memory-pressure spill (4, via eviction), lock/recovery/atomic write/GC (3), format and index (2), log lines (4, 5). The one thing magnitude has that this plan skips is the serving-usage restored-token field (API change).
- **Review Focus mapping:** `TestOpenRemovesTmpAndOrphans`, `TestIdentityChangeMisses`, `TestLiveLockIsRestoreOnly`, `TestEvictMediaNodeNotSpilled`, `TestUnwritableDirNoPanic`, `TestBeginCorruptEntryFallsBack`, `TestBeginEntryAtBoundNotChosen`.
- **Known risks:**
  - The Ollama trie holds KV only per node edge, so entries duplicate shared prefixes on disk (same trade-off as magnitude's whole checkpoints; the budget bounds it).
  - Async writer holds encoded bytes in RAM until written, including during memory pressure (same as magnitude).
  - Draft caches (MTP/DFlash) may not be spillable; Task 1 decides, and unsupported entries are skipped, not failed.
  - Upstream moves fast; expect rebases.
