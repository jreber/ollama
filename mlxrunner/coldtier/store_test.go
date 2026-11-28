package coldtier

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/mlxrunner/cache"
)

func spillSample(n int32, regionBytes int) SpillPayload {
	tokens := []int32{n, n + 1, n + 2}
	return SpillPayload{
		Key:      EntryKeyFor([]byte(fmt.Sprintf("model-%d", n)), tokens, []byte("c"), "Plain", 0),
		Tokens:   tokens,
		Position: 3,
		MetaJSON: "{}",
		Regions:  []cache.Region{{Name: "kv", Bytes: make([]byte, regionBytes)}},
	}
}

func binPath(dir string, key EntryKey) string {
	return filepath.Join(dir, "entries", key.Hex()+".bin")
}

func exists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

func mustOpen(t *testing.T, dir string, budget int64) *Tier {
	t.Helper()
	tier, err := Open(dir, budget)
	if err != nil {
		t.Fatal(err)
	}
	return tier
}

// spillAndClose spills each payload in a fresh tier and closes it.
func spillAndClose(t *testing.T, dir string, budget int64, ps ...SpillPayload) {
	t.Helper()
	tier := mustOpen(t, dir, budget)
	for _, p := range ps {
		tier.Spill(p, "Plain")
	}
	tier.Close()
}

func TestSpillThenLoadRoundTrips(t *testing.T) {
	dir := t.TempDir()
	p := spillSample(1, 16)
	spillAndClose(t, dir, 1<<20, p)
	tier := mustOpen(t, dir, 1<<20)
	defer tier.Close()
	key, depth, _, ok := tier.LookupDeepest([]int32{1, 2, 3}, 1<<30, "")
	if !ok || key != p.Key || depth != 3 {
		t.Fatalf("lookup: %v %d %v", key, depth, ok)
	}
	got, err := tier.Load(key)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, p) {
		t.Fatalf("got %+v want %+v", got, p)
	}
}

func TestBudgetEvictsLeastRecent(t *testing.T) {
	dir := t.TempDir()
	p1, p2, p3 := spillSample(10, 64), spillSample(11, 64), spillSample(12, 64)
	budget := int64(2 * len(EncodeEntry(p1)))
	spillAndClose(t, dir, budget, p1, p2, p3)
	tier := mustOpen(t, dir, budget)
	defer tier.Close()
	if _, _, _, ok := tier.LookupDeepest(p1.Tokens, 1<<30, ""); ok {
		t.Fatal("oldest entry survived")
	}
	for _, p := range []SpillPayload{p2, p3} {
		if _, _, _, ok := tier.LookupDeepest(p.Tokens, 1<<30, ""); !ok {
			t.Fatalf("entry %v evicted", p.Tokens)
		}
	}
	if exists(binPath(dir, p1.Key)) {
		t.Fatal("evicted file still on disk")
	}
}

func TestCorruptEntryFailsLoadAndIsRemoved(t *testing.T) {
	dir := t.TempDir()
	p := spillSample(20, 16)
	spillAndClose(t, dir, 1<<20, p)
	bin := binPath(dir, p.Key)
	b, err := os.ReadFile(bin)
	if err != nil {
		t.Fatal(err)
	}
	b[len(b)-1] ^= 0xff
	if err := os.WriteFile(bin, b, 0o644); err != nil {
		t.Fatal(err)
	}
	tier := mustOpen(t, dir, 1<<20)
	if _, err := tier.Load(p.Key); err == nil {
		t.Fatal("corrupt load succeeded")
	}
	if _, _, _, ok := tier.LookupDeepest(p.Tokens, 1<<30, ""); ok {
		t.Fatal("corrupt key still indexed")
	}
	tier.Close()
	if exists(bin) {
		t.Fatal("corrupt file not deleted")
	}
}

func TestLoadRejectsKeyMismatchAndNegativePosition(t *testing.T) {
	dir := t.TempDir()
	a, b := spillSample(21, 8), spillSample(22, 8)
	neg := spillSample(23, 8)
	neg.Position = -1
	spillAndClose(t, dir, 1<<20, a, b, neg)
	// a's file now holds b's (valid) entry.
	if err := os.WriteFile(binPath(dir, a.Key), EncodeEntry(b), 0o644); err != nil {
		t.Fatal(err)
	}
	tier := mustOpen(t, dir, 1<<20)
	for _, p := range []SpillPayload{a, neg} {
		if _, err := tier.Load(p.Key); err == nil {
			t.Fatalf("load of %v succeeded", p.Tokens)
		}
		if _, _, _, ok := tier.LookupDeepest(p.Tokens, 1<<30, ""); ok {
			t.Fatalf("%v still indexed", p.Tokens)
		}
	}
	if _, err := tier.Load(b.Key); err != nil {
		t.Fatalf("intact entry: %v", err)
	}
	tier.Close()
	if exists(binPath(dir, a.Key)) || exists(binPath(dir, neg.Key)) {
		t.Fatal("rejected files not deleted")
	}
}

func TestOpenRecoversTornState(t *testing.T) {
	dir := t.TempDir()
	entries := filepath.Join(dir, "entries")
	if err := os.MkdirAll(entries, 0o755); err != nil {
		t.Fatal(err)
	}
	orphan := strings.Repeat("ab", 32)
	for name, body := range map[string]string{
		filepath.Join(entries, "x.tmp"):       "torn",
		filepath.Join(dir, "index.json.tmp"):  "torn",
		filepath.Join(entries, orphan+".bin"): "orphan",
		filepath.Join(entries, "garbage.bin"): "junk",
		filepath.Join(entries, "notes.txt"):   "kept",
	} {
		if err := os.WriteFile(name, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	missing, present := spillSample(30, 8), spillSample(31, 8)
	if err := os.WriteFile(binPath(dir, present.Key), EncodeEntry(present), 0o644); err != nil {
		t.Fatal(err)
	}
	x := NewIndex()
	x.Insert(missing.Key, missing.Tokens, 8)
	x.Insert(present.Key, present.Tokens, int64(len(EncodeEntry(present))))
	if err := os.WriteFile(filepath.Join(dir, "index.json"), []byte(x.ToJSON()), 0o644); err != nil {
		t.Fatal(err)
	}

	tier := mustOpen(t, dir, 1<<20)
	defer tier.Close()
	if !tier.CanSpill() {
		t.Fatal("fresh dir is restore-only")
	}
	for _, gone := range []string{"x.tmp", orphan + ".bin", "garbage.bin"} {
		if exists(filepath.Join(entries, gone)) {
			t.Errorf("%s survived", gone)
		}
	}
	if exists(filepath.Join(dir, "index.json.tmp")) {
		t.Error("index.json.tmp survived")
	}
	if !exists(filepath.Join(entries, "notes.txt")) {
		t.Error("non-.bin file removed")
	}
	if _, _, _, ok := tier.LookupDeepest(missing.Tokens, 1<<30, ""); ok {
		t.Error("row without file kept")
	}
	if _, err := tier.Load(present.Key); err != nil {
		t.Errorf("present entry: %v", err)
	}
	// Recovery rewrote index.json without the missing row.
	b, _ := os.ReadFile(filepath.Join(dir, "index.json"))
	y, err := FromJSON(string(b))
	if err != nil || !reflect.DeepEqual(y.Keys(), []EntryKey{present.Key}) {
		t.Errorf("index.json after recovery: %s %v", b, err)
	}
}

func TestReopenRebuildsFromIndexJSON(t *testing.T) {
	dir := t.TempDir()
	ps := []SpillPayload{spillSample(80, 8), spillSample(90, 8)}
	tier := mustOpen(t, dir, 1<<20)
	tier.Spill(ps[0], "Mtp")
	tier.Spill(ps[1], "Plain")
	tier.Close()
	tier = mustOpen(t, dir, 1<<20)
	defer tier.Close()
	if _, _, _, ok := tier.LookupDeepest(ps[0].Tokens, 1<<30, "Plain"); ok {
		t.Fatal("method lost across reopen")
	}
	for i, m := range []string{"Mtp", "Plain"} {
		key, _, size, ok := tier.LookupDeepest(ps[i].Tokens, 1<<30, m)
		if !ok || key != ps[i].Key || size != int64(len(EncodeEntry(ps[i]))) {
			t.Fatalf("entry %d: %v %d %v", i, key, size, ok)
		}
	}
}

func TestSecondOpenIsRestoreOnly(t *testing.T) {
	dir := t.TempDir()
	first := mustOpen(t, dir, 1<<20)
	first.Spill(spillSample(40, 8), "Plain")
	second := mustOpen(t, dir, 1<<20)
	if second.CanSpill() {
		t.Fatal("second open can spill")
	}
	p := spillSample(41, 8)
	second.Spill(p, "Plain")
	second.Close()
	if exists(binPath(dir, p.Key)) {
		t.Fatal("restore-only tier wrote")
	}
	if !exists(filepath.Join(dir, ".lock")) {
		t.Fatal("restore-only close removed the holder's lock")
	}
	first.Close()
	if exists(filepath.Join(dir, ".lock")) {
		t.Fatal("holder's close left the lock")
	}
}

func TestDeadPidLockIsTakenOver(t *testing.T) {
	dir := t.TempDir()
	p := spillSample(50, 8)
	spillAndClose(t, dir, 1<<20, p)
	if pidAlive(999999) {
		t.Skip("pid 999999 is alive")
	}
	if err := os.WriteFile(filepath.Join(dir, ".lock"), []byte("999999"), 0o644); err != nil {
		t.Fatal(err)
	}
	tier := mustOpen(t, dir, 1<<20)
	defer tier.Close()
	if !tier.CanSpill() {
		t.Fatal("stale lock not taken")
	}
	if b, _ := os.ReadFile(filepath.Join(dir, ".lock")); string(b) != strconv.Itoa(os.Getpid()) {
		t.Fatalf("lock holds %q", b)
	}
	if got, err := tier.Load(p.Key); err != nil || !reflect.DeepEqual(got, p) {
		t.Fatalf("load: %v", err)
	}
}

func TestLivePidLockMakesRestoreOnly(t *testing.T) {
	dir := t.TempDir()
	p := spillSample(60, 8)
	spillAndClose(t, dir, 1<<20, p)
	if err := os.WriteFile(filepath.Join(dir, ".lock"), []byte(strconv.Itoa(os.Getpid())), 0o644); err != nil {
		t.Fatal(err)
	}
	tier := mustOpen(t, dir, 1<<20)
	if tier.CanSpill() {
		t.Fatal("live lock ignored")
	}
	q := spillSample(61, 8)
	tier.Spill(q, "Plain")
	if got, err := tier.Load(p.Key); err != nil || !reflect.DeepEqual(got, p) {
		t.Fatalf("restore-only load: %v", err)
	}
	tier.Close()
	if exists(binPath(dir, q.Key)) {
		t.Fatal("restore-only tier wrote")
	}
	if !exists(filepath.Join(dir, ".lock")) {
		t.Fatal("lock not ours, but removed")
	}
}

func TestLoadOfPendingEntryKeepsIt(t *testing.T) {
	tier := mustOpen(t, t.TempDir(), 1<<20)
	defer tier.Close()
	p := spillSample(70, 8)
	tier.Spill(p, "Plain")
	tier.index.MarkPending(p.Key) // pin pending whatever the writer did
	if _, err := tier.Load(p.Key); !errors.Is(err, ErrPending) {
		t.Fatalf("pending load: %v, want ErrPending", err)
	}
	if _, err := tier.Peek(p.Key); !errors.Is(err, ErrPending) {
		t.Fatalf("pending peek: %v, want ErrPending", err)
	}
	if !tier.index.IsPending(p.Key) {
		t.Fatal("pending entry evicted")
	}
}

func TestPeekReadsHeaderOnly(t *testing.T) {
	dir := t.TempDir()
	p := spillSample(80, 16)
	p.MetaJSON = `{"m":1}`
	spillAndClose(t, dir, 1<<20, p)
	bin := binPath(dir, p.Key)
	b, err := os.ReadFile(bin)
	if err != nil {
		t.Fatal(err)
	}
	b[len(b)-1] ^= 0xff // a corrupt blob: Peek does not hash blobs
	if err := os.WriteFile(bin, b, 0o644); err != nil {
		t.Fatal(err)
	}
	tier := mustOpen(t, dir, 1<<20)
	defer tier.Close()
	h, err := tier.Peek(p.Key)
	if err != nil {
		t.Fatal(err)
	}
	if h.Key != p.Key || h.Position != p.Position || h.MetaJSON != p.MetaJSON || !slices.Equal(h.Tokens, p.Tokens) || len(h.Regions) != len(p.Regions) {
		t.Fatalf("header = %+v", h)
	}
	for i, r := range p.Regions {
		if h.Regions[i] != (RegionInfo{r.Name, int64(len(r.Bytes))}) {
			t.Fatalf("region %d = %+v", i, h.Regions[i])
		}
	}
	if _, _, _, ok := tier.LookupDeepest(p.Tokens, 1<<30, ""); !ok {
		t.Fatal("peek evicted a readable header")
	}
}

func TestPeekRejectsTruncatedAndFlippedHeader(t *testing.T) {
	p := spillSample(81, 16)
	good := EncodeEntry(p)
	cases := map[string]func([]byte) []byte{
		"under 24 bytes":  func(b []byte) []byte { return b[:10] },
		"truncated table": func(b []byte) []byte { return b[:headerLen+5] },
		"flipped table":   func(b []byte) []byte { b[headerLen+3] ^= 0xff; return b },
		"flipped check":   func(b []byte) []byte { b[12] ^= 0xff; return b },
		"table past end":  func(b []byte) []byte { b[16] = 0xff; b[17] = 0xff; return b },
		"truncated blobs": func(b []byte) []byte { return b[:len(b)-1] },
		"trailing bytes":  func(b []byte) []byte { return append(b, 0) },
		"wrong magic":     func(b []byte) []byte { b[0] ^= 0xff; return b },
	}
	for name, mutate := range cases {
		dir := t.TempDir()
		spillAndClose(t, dir, 1<<20, p)
		if err := os.WriteFile(binPath(dir, p.Key), mutate(slices.Clone(good)), 0o644); err != nil {
			t.Fatal(err)
		}
		tier := mustOpen(t, dir, 1<<20)
		if _, err := tier.Peek(p.Key); err == nil {
			t.Errorf("%s: peek succeeded", name)
		}
		if _, _, _, ok := tier.LookupDeepest(p.Tokens, 1<<30, ""); ok {
			t.Errorf("%s: bad header kept", name)
		}
		tier.Close()
	}
}

func TestFinishLeavesEveryQueuedWriteOnDisk(t *testing.T) {
	dir := t.TempDir()
	tier := mustOpen(t, dir, 1<<30)
	var ps []SpillPayload
	for i := range int32(20) {
		p := spillSample(100+i*3, 4096)
		ps = append(ps, p)
		tier.Spill(p, "Plain")
	}
	tier.Finish()
	tier.Finish() // idempotent
	for _, p := range ps {
		b, err := os.ReadFile(binPath(dir, p.Key))
		if err != nil || !bytes.Equal(b, EncodeEntry(p)) {
			t.Fatalf("%v not on disk: %v", p.Tokens, err)
		}
	}
	b, _ := os.ReadFile(filepath.Join(dir, "index.json"))
	x, err := FromJSON(string(b))
	if err != nil || len(x.Keys()) != len(ps) {
		t.Fatalf("index.json: %v %d rows", err, len(x.Keys()))
	}
	if tier.CanSpill() {
		t.Fatal("finished tier can spill")
	}
	late := spillSample(1, 8)
	tier.Spill(late, "Plain") // no panic, no write
	if exists(binPath(dir, late.Key)) {
		t.Fatal("spill after Finish wrote")
	}
	tier.DrainResults()
	tier.Close()
}

func TestFinishAndCloseConcurrently(t *testing.T) {
	dir := t.TempDir()
	tier := mustOpen(t, dir, 1<<20)
	tier.Spill(spillSample(1, 8), "Plain")
	done := make(chan struct{})
	go func() { tier.Finish(); close(done) }()
	tier.Close()
	<-done
	tier.Close()
	if exists(filepath.Join(dir, ".lock")) {
		t.Fatal("lock left")
	}
}

func TestRemoveEvictsAndDeletes(t *testing.T) {
	dir := t.TempDir()
	tier := mustOpen(t, dir, 1<<20)
	p := spillSample(5, 8)
	tier.Spill(p, "Plain")
	tier.Remove(p.Key)
	tier.Remove(p.Key) // missing: no-op
	tier.Close()
	if exists(binPath(dir, p.Key)) {
		t.Fatal("removed file on disk")
	}
	tier = mustOpen(t, dir, 1<<20)
	defer tier.Close()
	if len(tier.index.Keys()) != 0 {
		t.Fatal("removed key in index.json")
	}
}

func TestUnwritableDirSpillLogsAndDoesNotPanic(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root ignores permissions")
	}
	dir := t.TempDir()
	tier := mustOpen(t, dir, 1<<20)
	entries := filepath.Join(dir, "entries")
	if err := os.Chmod(entries, 0o500); err != nil {
		t.Fatal(err)
	}
	defer os.Chmod(entries, 0o755)
	p := spillSample(7, 8)
	tier.Spill(p, "Plain")
	// Wait for the writer's failure report, then reconcile.
	deadline := time.Now().Add(5 * time.Second)
	for tier.index.IsPending(p.Key) && time.Now().Before(deadline) {
		tier.DrainResults()
		time.Sleep(time.Millisecond)
	}
	if len(tier.index.Keys()) != 0 {
		t.Fatal("failed write still indexed")
	}
	tier.Close()
	b, _ := os.ReadFile(filepath.Join(dir, "index.json"))
	var snap indexSnapshot
	if err := json.Unmarshal(b, &snap); err != nil || len(snap.Entries) != 0 {
		t.Fatalf("index.json after failure: %s", b)
	}
}

// gcFixture builds stateDir/<c*64>/ dirs with mb MiB of entries, oldest first.
func gcFixture(t *testing.T, names ...rune) string {
	t.Helper()
	state := t.TempDir()
	for i, c := range names {
		dir := filepath.Join(state, strings.Repeat(string(c), 64))
		if err := os.MkdirAll(filepath.Join(dir, "entries"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "entries", "a.bin"), make([]byte, 1<<20), 0o644); err != nil {
			t.Fatal(err)
		}
		index := filepath.Join(dir, "index.json")
		if err := os.WriteFile(index, []byte("{}"), 0o644); err != nil {
			t.Fatal(err)
		}
		when := time.Unix(int64(1000+i), 0)
		if err := os.Chtimes(index, when, when); err != nil {
			t.Fatal(err)
		}
	}
	return state
}

func idDir(state string, c rune) string { return filepath.Join(state, strings.Repeat(string(c), 64)) }

func TestGCRemovesLRUDirsButNeverCurrent(t *testing.T) {
	state := gcFixture(t, 'a', 'b', 'c')
	removed, err := CollectIdentityDirs(state, strings.Repeat("c", 64), 5<<19)
	if err != nil || !reflect.DeepEqual(removed, []string{idDir(state, 'a')}) {
		t.Fatalf("removed %v %v", removed, err)
	}
	if !exists(idDir(state, 'b')) || !exists(idDir(state, 'c')) {
		t.Fatal("kept dirs gone")
	}
	// Current is oldest and the budget is zero: still kept.
	state = gcFixture(t, 'a', 'b')
	removed, _ = CollectIdentityDirs(state, strings.Repeat("a", 64), 0)
	if !reflect.DeepEqual(removed, []string{idDir(state, 'b')}) || !exists(idDir(state, 'a')) {
		t.Fatalf("current removed: %v", removed)
	}
}

func TestGCKeepsDirLockedByLiveProcess(t *testing.T) {
	state := gcFixture(t, 'a', 'b', 'c')
	if err := os.WriteFile(filepath.Join(idDir(state, 'a'), ".lock"), []byte(strconv.Itoa(os.Getpid())), 0o644); err != nil {
		t.Fatal(err)
	}
	removed, err := CollectIdentityDirs(state, strings.Repeat("c", 64), 5<<19)
	if err != nil || !reflect.DeepEqual(removed, []string{idDir(state, 'b')}) {
		t.Fatalf("removed %v %v", removed, err)
	}
}

func TestGCUnderBudgetRemovesNothingAndIgnoresOtherNames(t *testing.T) {
	state := gcFixture(t, 'a', 'b')
	if err := os.MkdirAll(filepath.Join(state, "notes"), 0o755); err != nil {
		t.Fatal(err)
	}
	if removed, err := CollectIdentityDirs(state, strings.Repeat("b", 64), 1<<30); err != nil || len(removed) != 0 {
		t.Fatalf("under budget removed %v %v", removed, err)
	}
	removed, _ := CollectIdentityDirs(state, strings.Repeat("b", 64), 0)
	if !reflect.DeepEqual(removed, []string{idDir(state, 'a')}) || !exists(filepath.Join(state, "notes")) {
		t.Fatalf("removed %v", removed)
	}
}

func TestPidAlive(t *testing.T) {
	if !pidAlive(os.Getpid()) {
		t.Error("own pid reported dead")
	}
	for _, pid := range []int{0, -1} {
		if pidAlive(pid) {
			t.Errorf("pidAlive(%d) = true", pid)
		}
	}
}

// stallWriter blocks the writer goroutine before its next encode until the
// returned func is called.
func stallWriter(t *testing.T) (release func()) {
	t.Helper()
	gate := make(chan struct{})
	beforeEncode = func(EntryKey) { <-gate }
	var once bool
	release = func() {
		if !once {
			once = true
			close(gate)
		}
	}
	t.Cleanup(func() { release(); beforeEncode = func(EntryKey) {} })
	return release
}

// returnsWithin fails t when fn has not returned after d.
func returnsWithin(t *testing.T, d time.Duration, what string, fn func()) {
	t.Helper()
	done := make(chan struct{})
	go func() { fn(); close(done) }()
	select {
	case <-done:
	case <-time.After(d):
		t.Fatalf("%s blocked behind a stalled writer", what)
	}
}

// A stalled disk never blocks the spilling (MLX) thread: once the queued
// bytes reach the limit, spills are skipped with a log line, and the writer
// encodes, so Spill returns before any encoding happens.
func TestSpillSkipsWhenQueueFullWithoutBlocking(t *testing.T) {
	dir := t.TempDir()
	tier := mustOpen(t, dir, 1<<30)
	tier.queueLimit = 3 << 10
	release := stallWriter(t)
	var logBuf bytes.Buffer
	prev := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&logBuf, nil)))
	t.Cleanup(func() { slog.SetDefault(prev) })

	var ps []SpillPayload
	returnsWithin(t, 5*time.Second, "Spill", func() {
		for i := range int32(100) {
			p := spillSample(1000+i*3, 1<<10)
			ps = append(ps, p)
			tier.Spill(p, "Plain")
		}
	})
	if !strings.Contains(logBuf.String(), "cold-tier spill skipped") || !strings.Contains(logBuf.String(), "reason=queue_full") {
		t.Fatalf("no queue_full skip logged: %s", logBuf.String())
	}
	var kept []SpillPayload
	for _, p := range ps {
		if _, _, _, ok := tier.LookupDeepest(p.Tokens, 1<<30, ""); ok || tier.index.IsPending(p.Key) {
			kept = append(kept, p)
		}
	}
	if len(kept) == 0 || len(kept) > 3 {
		t.Fatalf("%d spills queued, want 1 to 3 under a 3 KiB queue", len(kept))
	}
	release()
	tier.Finish()
	tier.DrainResults()
	if q := tier.queued.Load(); q != 0 {
		t.Fatalf("queued bytes %d after Finish, want 0", q)
	}
	for _, p := range kept {
		b, err := os.ReadFile(binPath(dir, p.Key))
		if err != nil || !bytes.Equal(b, EncodeEntry(p)) {
			t.Fatalf("queued spill %v not on disk: %v", p.Tokens, err)
		}
		_, _, size, ok := tier.LookupDeepest(p.Tokens, 1<<30, "")
		if !ok || size != int64(len(b)) {
			t.Fatalf("index size %d, file %d", size, len(b))
		}
	}
	tier.Close()
}

// An entry larger than the whole queue limit still spills when nothing else
// is queued.
func TestSpillOversizedEntryWhenQueueEmpty(t *testing.T) {
	dir := t.TempDir()
	tier := mustOpen(t, dir, 1<<30)
	tier.queueLimit = 16
	p := spillSample(3000, 1<<10)
	tier.Spill(p, "Plain")
	tier.Close()
	if !exists(binPath(dir, p.Key)) {
		t.Fatal("oversized entry not written")
	}
}

// Spill hands encoding to the writer: it returns while the writer is stalled
// before encoding, and the entry is encoded only once the writer runs.
func TestSpillEncodesOnWriter(t *testing.T) {
	dir := t.TempDir()
	tier := mustOpen(t, dir, 1<<30)
	release := stallWriter(t)
	p := spillSample(4000, 1<<10)
	returnsWithin(t, 5*time.Second, "Spill", func() { tier.Spill(p, "Plain") })
	if exists(binPath(dir, p.Key)) {
		t.Fatal("entry written before the writer ran")
	}
	release()
	tier.Close()
	if b, err := os.ReadFile(binPath(dir, p.Key)); err != nil || !bytes.Equal(b, EncodeEntry(p)) {
		t.Fatalf("entry not written by the writer: %v", err)
	}
}

// slowWriter delays the writer goroutine by d before each encode.
func slowWriter(t *testing.T, d time.Duration) {
	t.Helper()
	beforeEncode = func(EntryKey) { time.Sleep(d) }
	t.Cleanup(func() { beforeEncode = func(EntryKey) {} })
}

// The unload path waits for queue room instead of skipping: three entries
// each over half the limit all reach disk, and the byte count returns to 0.
func TestSpillWaitQueuesEveryEntry(t *testing.T) {
	dir := t.TempDir()
	tier := mustOpen(t, dir, 1<<30)
	tier.SetQueueLimit(3 << 10)
	slowWriter(t, 50*time.Millisecond)
	deadline := time.Now().Add(10 * time.Second)
	var ps []SpillPayload
	for i := range int32(3) {
		p := spillSample(5000+i*3, 2<<10)
		ps = append(ps, p)
		if !tier.SpillWait(p, "Plain", deadline) {
			t.Fatalf("spill %d not queued", i)
		}
	}
	tier.Finish()
	tier.DrainResults()
	if q := tier.queued.Load(); q != 0 {
		t.Fatalf("queued bytes %d after Finish, want 0", q)
	}
	for _, p := range ps {
		if b, err := os.ReadFile(binPath(dir, p.Key)); err != nil || !bytes.Equal(b, EncodeEntry(p)) {
			t.Fatalf("%v not on disk: %v", p.Tokens, err)
		}
	}
	tier.Close()
}

// Past the unload deadline the remaining spills are skipped and logged, and
// Finish still returns once the writer drains.
func TestSpillWaitSkipsPastDeadline(t *testing.T) {
	dir := t.TempDir()
	tier := mustOpen(t, dir, 1<<30)
	tier.SetQueueLimit(3 << 10)
	release := stallWriter(t)
	var logBuf bytes.Buffer
	prev := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&logBuf, nil)))
	t.Cleanup(func() { slog.SetDefault(prev) })

	first, waited, late := spillSample(6000, 2<<10), spillSample(6003, 2<<10), spillSample(6006, 8)
	if !tier.SpillWait(first, "Plain", time.Now().Add(10*time.Second)) {
		t.Fatal("first spill not queued")
	}
	begin := time.Now()
	if tier.SpillWait(waited, "Plain", begin.Add(200*time.Millisecond)) {
		t.Fatal("spill queued behind a stalled writer")
	}
	if took := time.Since(begin); took < 200*time.Millisecond || took > 5*time.Second {
		t.Fatalf("waited %v, want about the 200ms deadline", took)
	}
	returnsWithin(t, time.Second, "SpillWait past its deadline", func() {
		if tier.SpillWait(late, "Plain", begin) {
			t.Error("spill queued past the deadline")
		}
	})
	if n := strings.Count(logBuf.String(), "reason=unload_deadline"); n != 2 {
		t.Fatalf("%d unload_deadline skips logged, want 2: %s", n, logBuf.String())
	}
	release()
	returnsWithin(t, 5*time.Second, "Finish", tier.Finish)
	if q := tier.queued.Load(); q != 0 {
		t.Fatalf("queued bytes %d after Finish, want 0", q)
	}
	if !exists(binPath(dir, first.Key)) || exists(binPath(dir, waited.Key)) || exists(binPath(dir, late.Key)) {
		t.Fatal("want only the first entry on disk")
	}
	tier.Close()
}
