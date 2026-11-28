# SSD-backed KV cache (MLX runner)

The MLX runner keeps a prefix cache of KV snapshots in memory. With
`OLLAMA_KV_DISK_DIR` set it adds a cold tier on disk:

- **Spill on eviction.** When a prefix is evicted from memory, its whole
  root-to-node path is written to disk instead of being dropped.
- **Spill on unload.** When the model unloads (`ollama stop`, keep-alive
  expiry, server shutdown) the runner writes its three most recently used
  prefixes before exiting.
- **Restore on request.** A new request whose prompt matches a disk entry
  deeper than the in-memory match restores it, if reading it is expected to
  be faster than prefilling those tokens.
- **Persistence.** Entries survive runner reloads and server restarts, as
  long as the model identity is unchanged.

## Environment variables

Set these in the environment of `ollama serve` (on macOS, the app's server
inherits `launchctl setenv`). The runner inherits them.

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_KV_DISK_DIR` | unset (off) | Base directory of the disk cache. Empty disables the cold tier. |
| `OLLAMA_KV_DISK_BYTES` | `68719476736` (64 GiB) | Disk budget in bytes, enforced **per model directory**: each loaded model evicts its own least recently used entries past it, and stale model directories are removed when the total exceeds it at load. Two loaded models, or an old directory still within its own budget, can together reach about twice this. `0` turns the disk cache off (with a warning). |
| `OLLAMA_KV_RAM_BYTES` | `0` (unchanged behavior) | Cap in bytes on **paged-out snapshot memory**, split evenly across parallel slots (`cap / max(1, OLLAMA_NUM_PARALLEL)` per slot cache). The cap applies per cache, and each slot has a generation cache and a scoring cache, so paged-out memory can reach about twice the cap. Live KV caches and model weights are outside it. Snapshots over the cap are evicted: spilled to disk when the cold tier is on, dropped otherwise. With `0`, retention is bounded only by host memory pressure, which can grow paged-out memory far past the weights. |
| `OLLAMA_KV_DISK_GBPS` | `3` | Assumed read speed of the cache directory, GB/s. |
| `OLLAMA_KV_PREFILL_MS_PER_TOKEN` | `1.5` | Assumed prefill cost, ms per token. |

`OLLAMA_KV_RAM_BYTES` works with or without `OLLAMA_KV_DISK_DIR`.

## Restore decision

For each request the runner compares the in-memory match (`mem_depth`) with
the deepest usable part of the deepest disk entry (`disk_depth`; its bytes
are `disk_bytes`). A restore reads the **whole** entry file (`entry_bytes`),
so that is what the decision prices (`decision_bytes`). It restores from disk
only when `disk_depth > mem_depth` and

```
decision_bytes / (OLLAMA_KV_DISK_GBPS * 1e9)  <  (disk_depth - mem_depth) * OLLAMA_KV_PREFILL_MS_PER_TOKEN / 1000
```

that is, only when reading the entry beats prefilling the extra tokens.
Otherwise it uses the memory match, or prefills from scratch. When memory is
already as deep as the entry (`entry_depth <= mem_depth`) the entry file is
not opened.

### Thresholds are not calibrated

The defaults (3 GB/s, 1.5 ms/token) are magnitude's values. They have **not**
been calibrated for inkling-2-mini on this machine. To calibrate:

1. Measure the read rate of the cache directory, in GB/s. Either take
   `entry_bytes / restore_ms` from `cold-tier restore` log lines (a restore
   reads the whole file; `bytes` is only the restored part), or time a cold
   read of a large entry file (`purge; time cat <dir>/<id>/entries/<x>.bin > /dev/null`).
2. Measure the prefill cost: send a long prompt with no cache hit and divide
   the response's `prompt_eval_duration` (ns) by `prompt_eval_count`. Convert
   to ms per token.
3. Set `OLLAMA_KV_DISK_GBPS` and `OLLAMA_KV_PREFILL_MS_PER_TOKEN` to the
   measured values and restart `ollama serve`.

## Directory layout

```
<OLLAMA_KV_DISK_DIR>/
  <identity hex>/        one directory per model identity
    .lock                held by the runner that owns the directory
    index.json           entry index (tokens, sizes, LRU order)
    entries/*.bin        one file per spilled prefix
```

A second runner that finds `.lock` held (for example a second `ollama serve`
on the same directory) opens it restore-only: it can read entries but writes
nothing. It reads `index.json` once, when it opens, so it never sees entries
the owner writes afterwards.

## What invalidates entries

The identity directory is keyed on a hash of everything that changes the
meaning of stored KV: every manifest layer digest (in order), the KV cache
type, the draft look-ahead, the cache layout (layer kinds and prefill
alignment), the MLX and Ollama versions, the sha256 of the running `ollama`
binary, and the loaded MLX library (its sha256, plus name, size and mtime of
every file beside it, such as `libmlx` and the kernels). Source builds all
report version 0.0.0, so the binary hash is what tells them apart: **any
rebuild or upgrade invalidates every entry.** Any change selects a new
directory; the old one is collected when the disk budget needs the space.
Entries are also keyed on the speculative method (`Plain`, `Mtp`, `DFlash`),
so an entry written without a drafter is not restored with one.

## Unload behavior

With `OLLAMA_KV_DISK_DIR` set, unloading sends the runner SIGTERM and waits
up to 30 seconds for it to spill and exit, then kills it. Without it, the
runner is killed at once, as before.

Ctrl-C on a foreground `ollama serve` reaches the runner as well (it shares
the terminal's process group). With the cold tier on, the runner ignores
SIGINT and leaves shutdown to the server, which unloads it with SIGTERM like
`ollama stop` does, so the spill completes. A second SIGTERM kills the runner
at once. With the cold tier off, SIGINT and SIGTERM end the runner at once,
as before.

Hashing, encoding and writing happen on a writer goroutine, which holds at
most 2 GiB of spilled state waiting to be written (one entry of any size is
always accepted when nothing is waiting).

- **Eviction** never makes the runner wait on the disk: a spill that does
  not fit the queue is skipped and logged with `reason=queue_full`.
- **Unload** waits for queue room instead, since requests have stopped, so
  all three newest prefixes reach disk even when each is larger than the
  queue (at about 2.4 GB/s, three 1.5 GB entries take 2-4 s). The wait is
  bounded by 25 seconds across all slots, under the server's 30-second
  grace; spills still waiting then are skipped and logged with
  `reason=unload_deadline`. Spills are queued newest first (the leaf
  holding the generated tokens, then shallower prefixes such as the
  snapshot 4 tokens before the end of the prompt, which is what an
  identical re-send restores from, since the leaf runs past the prompt).

**Known tradeoff:** a single-runner unload (`ollama stop`, keep-alive expiry)
waits for that grace period while holding the server scheduler's lock, so
other loads and unloads can stall for up to 30 seconds behind a slow spill.
Server shutdown signals every runner first, so it waits about one grace
period in total.

## Log lines

Grep the server log (`~/.ollama/logs/server.log` on macOS):

```
grep -E 'cold-tier (decision|restore|spill|write)|skip_unsupported|skip_incomplete' ~/.ollama/logs/server.log
```

- `cold tier dir=... budget=... can_spill=...`: the tier opened (`can_spill=false` means restore-only).
- `cold-tier decision mem_depth=... disk_depth=... disk_bytes=... entry_depth=... entry_bytes=... decision_bytes=... chosen=fresh|memory|disk`: one per request.
- `cold-tier restore restore_hit=true ... bytes=... restore_ms=...`: a restore happened.
- `cold-tier spill spill_bytes=... spill_ms=...`: a prefix was read off the device and queued.
- `cold-tier spill skipped reason=queue_full`: an evicted prefix was not spilled because the write queue was full.
- `cold-tier spill skipped reason=unload_deadline`: an unload spill was still waiting for queue room at the 25-second unload deadline.
- `cold-tier write bytes=... write_ms=...`: the queued entry reached disk.
- `skip_unsupported=true`: a prefix was not spilled (media in the prompt, a
  draft look-ahead above 1, or a snapshot the codec cannot encode).
- `skip_incomplete=true`: a prefix was not spilled because a layer's state
  was missing on its path.

`~/repos/magnitude/scripts/ssd-cache-report.py` parses the same event names.
It hardcodes magnitude's log path (`LOG_GLOB`) and a `worker.pid=` timestamp
prefix (`TS_RE`) and only takes `--since`/`--watch`, so run a copy with those
two constants pointed at Ollama's log format; do not edit magnitude.

## Behavior changes outside the feature flag

With `OLLAMA_KV_DISK_DIR` and `OLLAMA_KV_RAM_BYTES` unset, nothing above
applies, with one exception: if the runner's batch loop fails, `Run` now
closes its HTTP server so the runner exits instead of lingering with a dead
loop. This applies with the feature off too, and is intended.

## How to verify

1. Start the server with the cache on and a RAM cap, e.g.

   ```
   OLLAMA_KV_DISK_DIR=$HOME/.ollama/kvcache OLLAMA_KV_RAM_BYTES=8589934592 ollama serve
   ```

2. Send the same long prompt (thousands of tokens) twice with
   `/api/generate` and note `prompt_eval_duration`. The second should hit
   the in-memory cache.
3. `ollama stop <model>`. The log should show `cold-tier spill` and
   `cold-tier write` lines, and `<dir>/<identity hex>/entries/` should hold
   `.bin` files.
4. Send the prompt again. Expect a `cold-tier decision ... chosen=disk` and a
   `cold-tier restore` line, and a `prompt_eval_duration` far below the first
   request's.
5. Check the runner's memory:

   ```
   vmmap -summary <runner pid> | grep 'Physical footprint'
   ```

   With `OLLAMA_KV_RAM_BYTES` set, it should stay near the weights plus the
   live KV plus the cap, rather than growing until host memory pressure.
   Find the runner pid with `pgrep -f 'ollama runner'`.
