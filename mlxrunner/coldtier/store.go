package coldtier

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// maxQueuedBytes bounds the region bytes of spills queued for the writer:
// they sit in Go heap until written, so a slow or stalled disk must not let
// them grow without bound. Past it Spill skips (an entry is always accepted
// when nothing is queued, however large).
// ponytail: fixed 2 GiB; derive from free RAM if large hosts skip spills.
const maxQueuedBytes = 2 << 30

// jobQueueLen bounds the writer queue's job count. Sends never wait: a full
// queue skips the spill or drops the delete (its file is then removed at the
// next Open), so the caller (the MLX thread) never blocks on the disk.
const jobQueueLen = 1024

type jobKind int

const (
	jobWrite jobKind = iota
	jobDelete
	jobIndex
)

// writeJob is one unit of work for the writer goroutine. A jobIndex only
// wakes the writer: it writes the latest index JSON (Tier.idxJSON).
type writeJob struct {
	kind    jobKind
	key     EntryKey
	payload *SpillPayload // jobWrite: the entry, encoded by the writer
	size    int64         // jobWrite: payload bytes counted in Tier.queued
}

// writeResult is the writer's report for one jobWrite; err nil means written,
// bytes the file size.
type writeResult struct {
	key   EntryKey
	bytes int64
	err   error
}

// Tier is the SSD cold tier. The Index and the budget live on the caller's
// goroutine (Tier is not safe for concurrent use, except that Finish and
// Close may race each other); every file write and delete goes to one writer
// goroutine.
type Tier struct {
	dir       string
	budget    int64
	index     *Index
	holdsLock bool

	mu   sync.Mutex    // guards jobs; held while sending so Finish cannot close mid-send
	jobs chan writeJob // nil when restore-only or finished
	done chan struct{} // closed when the writer exits; nil if none

	resMu   sync.Mutex // the writer's only lock: it never waits on mu
	results []writeResult

	unlock sync.Once

	queueLimit int64        // maxQueuedBytes; tests lower it
	queued     atomic.Int64 // region bytes of queued writes

	idxMu   sync.Mutex
	idxJSON []byte // the latest index not yet written; nil when written

	roomMu sync.Mutex
	room   *sync.Cond // broadcast whenever queued drops (SpillWait)
}

func lockPid(path string) (int, bool) {
	b, err := os.ReadFile(path)
	if err != nil {
		return 0, false
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(b)))
	return pid, err == nil
}

// acquireLock claims dir/.lock. A fresh or stale lock is taken (true); a live
// one, or a lost retry race, leaves the tier restore-only (false).
func acquireLock(dir string) (bool, error) {
	path := filepath.Join(dir, ".lock")
	claim := func() error {
		f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
		if err != nil {
			return err
		}
		_, err = f.WriteString(strconv.Itoa(os.Getpid()))
		return errors.Join(err, f.Close())
	}
	err := claim()
	if err == nil {
		return true, nil
	}
	if !errors.Is(err, fs.ErrExist) {
		return false, err
	}
	if pid, ok := lockPid(path); !ok || !pidAlive(pid) {
		_ = os.Remove(path)
		err = claim()
		if err == nil {
			return true, nil
		}
		if !errors.Is(err, fs.ErrExist) {
			return false, err
		}
	}
	slog.Warn("cold tier lock held; restore-only", "path", path)
	return false, nil
}

func (t *Tier) binPath(key EntryKey) string {
	return filepath.Join(t.dir, "entries", key.Hex()+".bin")
}

// dropMissing removes index rows whose .bin is missing.
func (t *Tier) dropMissing() {
	for _, k := range t.index.Keys() {
		if _, err := os.Stat(t.binPath(k)); err != nil {
			t.index.Remove(k)
		}
	}
}

// recoverDir removes torn state: .tmp files in dir and dir/entries, index rows
// whose .bin is missing, and .bin files with an invalid or unknown stem.
// Per-file removal failures are ignored; read errors propagate. Never decodes.
func (t *Tier) recoverDir() error {
	entries := filepath.Join(t.dir, "entries")
	for _, loc := range []string{t.dir, entries} {
		des, err := os.ReadDir(loc)
		if err != nil {
			return err
		}
		for _, de := range des {
			if strings.HasSuffix(de.Name(), ".tmp") {
				_ = os.Remove(filepath.Join(loc, de.Name()))
			}
		}
	}
	t.dropMissing()
	des, err := os.ReadDir(entries)
	if err != nil {
		return err
	}
	for _, de := range des {
		stem, ok := strings.CutSuffix(de.Name(), ".bin")
		if !ok {
			continue
		}
		if k, ok := ParseKey(stem); !ok || !slices.Contains(t.index.Keys(), k) {
			_ = os.Remove(filepath.Join(entries, de.Name()))
		}
	}
	return nil
}

// atomicWrite writes b to path via a .tmp sibling, fsync, rename, then an
// fsync of the parent directory. Never creates directories.
func atomicWrite(path string, b []byte) error {
	return atomicWriteFunc(path, func(w io.Writer) error {
		_, err := w.Write(b)
		return err
	})
}

// atomicWriteFunc is atomicWrite with the contents streamed by write.
func atomicWriteFunc(path string, write func(io.Writer) error) error {
	tmp := path + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return err
	}
	err = write(f)
	if err == nil {
		err = f.Sync()
	}
	if err = errors.Join(err, f.Close()); err == nil {
		err = os.Rename(tmp, path)
	}
	if err != nil {
		_ = os.Remove(tmp)
		return err
	}
	d, err := os.Open(filepath.Dir(path))
	if err != nil {
		return err
	}
	return errors.Join(d.Sync(), d.Close())
}

// Open creates dir/entries, takes dir/.lock (a live lock makes the tier
// restore-only), loads dir/index.json, repairs torn state when allowed to
// spill, and starts the writer goroutine. dir is the final per-identity
// directory.
func Open(dir string, budget int64) (*Tier, error) {
	if err := os.MkdirAll(filepath.Join(dir, "entries"), 0o755); err != nil {
		return nil, err
	}
	canSpill, err := acquireLock(dir)
	if err != nil {
		return nil, err
	}
	t := &Tier{dir: dir, budget: budget, index: NewIndex(), holdsLock: canSpill, queueLimit: maxQueuedBytes}
	t.room = sync.NewCond(&t.roomMu)
	if b, err := os.ReadFile(filepath.Join(dir, "index.json")); err == nil {
		if x, err := FromJSON(string(b)); err == nil {
			t.index = x
		} else {
			slog.Warn("cold tier index unreadable; starting empty", "dir", dir, "error", err)
		}
	}
	if !canSpill {
		t.dropMissing()
		return t, nil
	}
	if err := t.recoverDir(); err == nil {
		err = atomicWrite(filepath.Join(dir, "index.json"), []byte(t.index.ToJSON()))
	}
	if err != nil {
		t.Close()
		return nil, err
	}
	t.jobs = make(chan writeJob, jobQueueLen)
	t.done = make(chan struct{})
	go t.writer(t.jobs)
	return t, nil
}

func (t *Tier) writer(jobs <-chan writeJob) {
	defer close(t.done)
	defer t.wakeWaiters()
	for j := range jobs {
		switch j.kind {
		case jobWrite:
			start := time.Now()
			var n int64
			err := atomicWriteFunc(t.binPath(j.key), func(w io.Writer) (err error) {
				n, err = writeEntry(w, *j.payload)
				return err
			})
			t.queued.Add(-j.size)
			t.wakeWaiters()
			if err == nil {
				slog.Info("cold-tier write", "bytes", n, "write_ms", time.Since(start).Milliseconds())
			}
			t.resMu.Lock()
			t.results = append(t.results, writeResult{j.key, n, err})
			t.resMu.Unlock()
		case jobDelete:
			if err := os.Remove(t.binPath(j.key)); err != nil && !errors.Is(err, fs.ErrNotExist) {
				slog.Warn("cold tier delete", "key", j.key.Hex(), "error", err)
			}
		}
		t.flushIndex()
	}
	t.flushIndex()
}

// flushIndex writes the latest index JSON, if any is unwritten. Writing only
// the latest keeps index updates from queueing up; whatever order they land
// in relative to entry writes and deletes, Open repairs (see recoverDir).
func (t *Tier) flushIndex() {
	t.idxMu.Lock()
	b := t.idxJSON
	t.idxJSON = nil
	t.idxMu.Unlock()
	if b == nil {
		return
	}
	if err := atomicWrite(filepath.Join(t.dir, "index.json"), b); err != nil {
		slog.Warn("cold tier index write", "error", err)
	}
}

// send queues a job without waiting; false when the queue is full or the
// tier is restore-only or finished.
func (t *Tier) send(j writeJob) bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.jobs == nil {
		return false
	}
	select {
	case t.jobs <- j:
		return true
	default:
		return false
	}
}

// sendIndex records the index for the writer and wakes it. A full queue
// needs no wake-up: the writer writes the latest index after every job.
func (t *Tier) sendIndex() {
	if !t.CanSpill() {
		return
	}
	b := []byte(t.index.ToJSON())
	t.idxMu.Lock()
	t.idxJSON = b
	t.idxMu.Unlock()
	t.send(writeJob{kind: jobIndex})
}

// sendDelete queues the deletion of key's file. With the queue full it is
// dropped: the key is no longer indexed, so the next Open removes the file.
func (t *Tier) sendDelete(key EntryKey) {
	if !t.send(writeJob{kind: jobDelete, key: key}) && t.CanSpill() {
		slog.Warn("cold tier delete dropped: queue full; the file is removed at the next open", "key", key.Hex())
	}
}

// CanSpill reports whether Spill will write.
func (t *Tier) CanSpill() bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.jobs != nil
}

// wakeWaiters wakes SpillWait callers to re-check the queued bytes.
func (t *Tier) wakeWaiters() {
	t.roomMu.Lock()
	t.room.Broadcast()
	t.roomMu.Unlock()
}

// SetQueueLimit sets the queued-bytes limit (maxQueuedBytes by default).
// For tests; not safe while spills are in flight.
func (t *Tier) SetQueueLimit(n int64) { t.queueLimit = n }

// SpillWait is Spill for the unload path, where requests have stopped and
// blocking is fine: rather than skip when the queued bytes would pass the
// limit, it waits for the writer to make room (an entry is always accepted
// when nothing is queued). Once deadline passes, before or while waiting,
// the spill is skipped and logged as reason=unload_deadline.
func (t *Tier) SpillWait(p SpillPayload, method string, deadline time.Time) bool {
	if !t.CanSpill() {
		return false
	}
	size := regionsLen(p)
	if !t.waitRoom(size, deadline) {
		slog.Warn("cold-tier spill skipped", "reason", "unload_deadline", "queued_bytes", t.queued.Load(), "bytes", size)
		return false
	}
	return t.Spill(p, method)
}

// waitRoom blocks until size fits the queue limit or deadline passes,
// reporting whether it fits in time.
func (t *Tier) waitRoom(size int64, deadline time.Time) bool {
	wake := time.AfterFunc(time.Until(deadline), t.wakeWaiters)
	defer wake.Stop()
	t.roomMu.Lock()
	defer t.roomMu.Unlock()
	for {
		if !time.Now().Before(deadline) {
			return false
		}
		if q := t.queued.Load(); q == 0 || q+size <= t.queueLimit {
			return true
		}
		t.room.Wait()
	}
}

// QueueFull reports whether queued bytes alone would make Spill skip, so a
// caller can skip reading the state off the device.
func (t *Tier) QueueFull() bool {
	q := t.queued.Load()
	return q > 0 && q >= t.queueLimit
}

// Spill queues p's write without waiting and reports whether it did. The
// writer goroutine hashes, encodes and writes p, owning its region bytes from
// here on: the caller must not modify them. A spill that would take the
// queued bytes past the queue limit, or finds the queue full, is skipped and
// logged. A queued spill is indexed at its exact encoded size (EntrySize),
// the tier evicted down to the budget and the index update queued. A
// restore-only or finished tier ignores it.
func (t *Tier) Spill(p SpillPayload, method string) bool {
	if !t.CanSpill() {
		return false
	}
	size := regionsLen(p)
	q := t.queued.Load()
	if q > 0 && q+size > t.queueLimit {
		slog.Warn("cold-tier spill skipped", "reason", "queue_full", "queued_bytes", q, "bytes", size)
		return false
	}
	t.queued.Add(size)
	if !t.send(writeJob{kind: jobWrite, key: p.Key, payload: &p, size: size}) {
		t.queued.Add(-size)
		if t.CanSpill() {
			slog.Warn("cold-tier spill skipped", "reason", "queue_full", "queued_jobs", jobQueueLen)
		}
		return false
	}
	t.index.Insert(p.Key, p.Tokens, EntrySize(p))
	t.index.SetMethod(p.Key, method)
	t.index.MarkPending(p.Key)
	t.evict()
	t.sendIndex()
	return true
}

// evict removes least recently used entries until the rest fit the budget.
func (t *Tier) evict() {
	for _, v := range t.index.Victims(t.budget) {
		t.index.Remove(v)
		t.sendDelete(v)
	}
}

// DrainResults reconciles completed writes: a written entry's row takes the
// file's size, a failed write is dropped from the index, its file deleted and
// the index re-sent.
func (t *Tier) DrainResults() {
	t.resMu.Lock()
	rs := t.results
	t.results = nil
	t.resMu.Unlock()
	resized := false
	for _, r := range rs {
		if r.err == nil {
			t.index.ClearPending(r.key)
			resized = t.index.SetBytes(r.key, r.bytes) || resized
			continue
		}
		t.index.Remove(r.key)
		t.sendDelete(r.key)
		t.sendIndex()
		slog.Warn("cold tier write", "key", r.key.Hex(), "error", r.err)
	}
	if resized { // the row's size was off: correct the budget
		t.evict()
		t.sendIndex()
	}
}

// LookupDeepest returns the deepest indexed prefix of tokens: its key, token
// count and on-disk byte count.
func (t *Tier) LookupDeepest(tokens []int32, bound int, method string) (EntryKey, int, int64, bool) {
	return t.index.LookupDeepest(tokens, bound, method)
}

// Has reports whether key is indexed with its write complete.
func (t *Tier) Has(key EntryKey) bool {
	_, ok := t.index.entries[key]
	return ok && !t.index.IsPending(key)
}

// ErrPending is the error Peek and Load return for an entry whose write has
// not completed; the entry is kept.
var ErrPending = errors.New("entry write still pending")

// checkRead rejects a decoded entry that is not key's.
func checkRead(key, got EntryKey, position int) error {
	switch {
	case got != key:
		return errors.New("entry key mismatch")
	case position < 0:
		return fmt.Errorf("negative position %d", position)
	}
	return nil
}

// drop evicts key after a failed read: its row, its file, the index.
func (t *Tier) drop(key EntryKey) {
	t.index.Remove(key)
	t.sendDelete(key)
	t.sendIndex()
}

// Peek reads key's header and table only, so a caller can decide on an
// entry's contents without reading its blobs. It does not touch the key.
// Errors follow Load: ErrPending keeps the entry, any other error evicts it.
func (t *Tier) Peek(key EntryKey) (Header, error) {
	if t.index.IsPending(key) {
		return Header{}, ErrPending
	}
	h, err := PeekEntry(t.binPath(key))
	if err == nil {
		err = checkRead(key, h.Key, h.Position)
	}
	if err != nil {
		t.drop(key)
		return Header{}, err
	}
	return h, nil
}

// Load reads and decodes key's entry on a reader goroutine and blocks for it.
// A pending entry is ErrPending and is kept. Any other error (read, decode, a
// key mismatch, a negative position) evicts the key and deletes its file; on
// success the key is touched. Either way the index is re-sent.
func (t *Tier) Load(key EntryKey) (SpillPayload, error) {
	if t.index.IsPending(key) {
		return SpillPayload{}, ErrPending
	}
	type outcome struct {
		p   SpillPayload
		err error
	}
	path := t.binPath(key)
	ch := make(chan outcome, 1)
	go func() {
		b, err := os.ReadFile(path)
		if err != nil {
			ch <- outcome{err: err}
			return
		}
		p, err := DecodeEntry(b)
		if err == nil {
			err = checkRead(key, p.Key, p.Position)
		}
		ch <- outcome{p, err}
	}()
	o := <-ch
	if o.err != nil {
		t.drop(key)
		return SpillPayload{}, o.err
	}
	t.index.Touch(key)
	t.sendIndex()
	return o.p, nil
}

// Remove evicts key: drops its row and queues the file delete and the index
// update. A missing key is a no-op.
func (t *Tier) Remove(key EntryKey) {
	if !t.index.Remove(key) {
		return
	}
	t.sendDelete(key)
	t.sendIndex()
}

// Finish waits for every queued write, delete and index update to reach the
// disk; the tier spills nothing afterward. Idempotent; safe to race Close.
func (t *Tier) Finish() {
	t.mu.Lock()
	if t.jobs != nil {
		close(t.jobs)
		t.jobs = nil
	}
	t.mu.Unlock()
	if t.done != nil {
		<-t.done
	}
}

// Close is Finish plus removing dir/.lock when this tier holds it.
func (t *Tier) Close() {
	t.Finish()
	if t.holdsLock {
		t.unlock.Do(func() { _ = os.Remove(filepath.Join(t.dir, ".lock")) })
	}
}

// CollectIdentityDirs removes identity dirs (64 lowercase hex names) under
// stateDir, oldest index.json mtime first, until the sum of all identity dirs
// fits totalBudget. current and any dir whose .lock names a live pid are kept.
// Returns the removed dirs.
func CollectIdentityDirs(stateDir, current string, totalBudget int64) ([]string, error) {
	des, err := os.ReadDir(stateDir)
	if err != nil {
		return nil, err
	}
	type cand struct {
		used time.Time
		name string
		path string
		size int64
	}
	var dirs []cand
	var total int64
	for _, de := range des {
		if _, ok := ParseKey(de.Name()); !ok || !de.IsDir() {
			continue
		}
		c := cand{name: de.Name(), path: filepath.Join(stateDir, de.Name())}
		if fi, err := os.Stat(filepath.Join(c.path, "index.json")); err == nil {
			c.used, c.size = fi.ModTime(), fi.Size()
		}
		es, _ := os.ReadDir(filepath.Join(c.path, "entries"))
		for _, e := range es {
			if fi, err := e.Info(); err == nil {
				c.size += fi.Size()
			}
		}
		total += c.size
		dirs = append(dirs, c)
	}
	slices.SortStableFunc(dirs, func(a, b cand) int { return a.used.Compare(b.used) })
	var removed []string
	for _, c := range dirs {
		if total <= totalBudget {
			break
		}
		if c.name == current {
			continue
		}
		if pid, ok := lockPid(filepath.Join(c.path, ".lock")); ok && pidAlive(pid) {
			continue
		}
		if err := os.RemoveAll(c.path); err != nil {
			slog.Warn("cold-tier gc could not remove", "dir", c.path, "error", err)
			continue
		}
		total -= c.size
		slog.Info("cold-tier gc removed", "dir", c.path, "bytes", c.size, "age_s", int64(time.Since(c.used).Seconds()))
		removed = append(removed, c.path)
	}
	return removed, nil
}
