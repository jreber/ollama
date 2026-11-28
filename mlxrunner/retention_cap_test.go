package mlxrunner

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/coldtier"
)

func setRAMCap(t *testing.T, bytes int64) {
	t.Setenv("OLLAMA_KV_RAM_BYTES", strconv.FormatInt(bytes, 10))
}

// trimLimits runs one trimSnapshots over a two-cache slot and returns the
// runner's new-slot allowance and each cache's limit.
func trimLimits(t *testing.T, parallel int) (int64, []int64) {
	t.Helper()
	var runner int64
	var limits []int64
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("adaptive host-memory retention requires Metal")
		}
		c, score := nativeRetentionHistory(), nativeRetentionHistory()
		defer c.close()
		defer score.close()
		s := &batchScheduler{r: &Runner{parallel: parallel}, slots: []*batchSlot{{cache: c, scoreCache: score}}}
		s.trimSnapshots(nil, -1)
		if s.snapshotTimer != nil {
			defer s.snapshotTimer.Stop()
		}
		if s.memory != nil {
			defer s.memory.Close()
		}
		runner, limits = s.r.snapshotLimit(), []int64{c.limitBytes, score.limitBytes}
	})
	return runner, limits
}

func entryFiles(t *mlxtest.T, dir string) int {
	files, err := filepath.Glob(filepath.Join(dir, "entries", "*.bin"))
	if err != nil {
		t.Fatal(err)
	}
	return len(files)
}

func failMemoryMonitor(t *testing.T) {
	prev := newMemoryMonitor
	newMemoryMonitor = func() (*discover.MemoryMonitor, error) { return nil, errors.New("no monitor") }
	t.Cleanup(func() { newMemoryMonitor = prev })
}

func TestTrimUsesConfiguredRAMCap(t *testing.T) {
	setRAMCap(t, 1<<30)
	for _, parallel := range []int{1, 2} {
		want := int64(1<<30) / int64(parallel)
		runner, limits := trimLimits(t, parallel)
		if runner != want {
			t.Errorf("parallel %d: new-slot allowance = %d, want %d", parallel, runner, want)
		}
		for i, got := range limits {
			if got != want {
				t.Errorf("parallel %d: cache %d limit = %d, want %d", parallel, i, got, want)
			}
		}
	}
}

func TestTrimCapWithMonitorFailure(t *testing.T) {
	failMemoryMonitor(t)
	for _, tc := range []struct {
		cap      int64
		parallel int
	}{
		{1 << 30, 1},  // cap below the fixed fallback
		{1 << 30, 2},  // cap below the fixed fallback, split
		{64 << 30, 1}, // fixed fallback below the cap
		{64 << 30, 4},
	} {
		setRAMCap(t, tc.cap)
		want := min(maxPagedOutBytes/int64(tc.parallel), tc.cap/int64(tc.parallel))
		runner, limits := trimLimits(t, tc.parallel)
		if runner != want {
			t.Errorf("%+v: new-slot allowance = %d, want %d", tc, runner, want)
		}
		for i, got := range limits {
			if got != want {
				t.Errorf("%+v: cache %d limit = %d, want %d", tc, i, got, want)
			}
		}
	}
}

func TestTrimUnsetCapUnchanged(t *testing.T) {
	for _, v := range []string{"", "0"} {
		t.Setenv("OLLAMA_KV_RAM_BYTES", v)
		if v == "" {
			os.Unsetenv("OLLAMA_KV_RAM_BYTES")
		}
		_, limits := trimLimits(t, 2)
		for i, got := range limits {
			if got != math.MaxInt64 {
				t.Errorf("env %q: cache %d limit = %d, want unlimited", v, i, got)
			}
		}
		failMemoryMonitor(t)
		_, limits = trimLimits(t, 2)
		for i, got := range limits {
			if want := maxPagedOutBytes / 2; got != want {
				t.Errorf("env %q, monitor failed: cache %d limit = %d, want %d", v, i, got, want)
			}
		}
		newMemoryMonitor = discover.NewMemoryMonitor
	}
}

func TestSchedulerInitialLimitHonorsCap(t *testing.T) {
	for _, tc := range []struct {
		cap      int64
		parallel int
		want     int64
	}{
		{0, 1, maxPagedOutBytes},
		{0, 4, maxPagedOutBytes / 4},
		{1 << 30, 1, 1 << 30},
		{1 << 30, 0, 1 << 30},
		{1 << 30, 2, 1 << 29},
		{64 << 30, 2, maxPagedOutBytes / 2},
		{3, 4, 1}, // never 0, which would mean the default budget
	} {
		setRAMCap(t, tc.cap)
		if got := (&Runner{parallel: tc.parallel}).snapshotLimit(); got != tc.want {
			t.Errorf("%+v: initial allowance = %d", tc, got)
		}
	}
}

// addPrefix appends a root child holding a materialized KV snapshot: freeing
// its source cache copies the rows out, so they count as paged out.
func addPrefix(t *mlxtest.T, pc *prefixCache, keys []trieKey, used int64) *trieNode {
	kv := cache.NewKVCache()
	writeKV(kv, len(keys))
	n := pc.root.appendChild(keys, len(keys))
	n.setSnapshots([]cache.Snapshot{kv.Snapshot(0), nil}, &pc.pagedOutBytes)
	kv.Free()
	n.lastUsed = time.Unix(used, 0)
	return n
}

// capEnv holds sibling prefixes root -> old[1,2,3] and root -> recent[7,8,9]
// under an OLLAMA_KV_RAM_BYTES cap that fits one; recent, added last, is the
// frontier.
func capEnv(outer *testing.T, t *mlxtest.T, dir string, withTier bool) (pc *prefixCache, old, recent *trieNode, tier *coldtier.Tier) {
	kv := cache.NewKVCache()
	t.Cleanup(kv.Free)
	pc = &prefixCache{caches: []cache.Cache{kv, nil}, method: "Plain", identity: testIdentity}
	pc.ensureRoot()
	tier, err := coldtier.Open(dir, 1<<30)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(tier.Close)
	if withTier {
		pc.cold = tier
	}
	old = addPrefix(t, pc, []trieKey{1, 2, 3}, 1)
	if pc.pagedOutBytes == 0 {
		t.Fatal("fixture snapshot not materialized")
	}
	setRAMCap(outer, pc.pagedOutBytes)
	pc.limitBytes = (&Runner{parallel: 1}).snapshotLimit()
	recent = addPrefix(t, pc, []trieKey{7, 8, 9}, 2)
	pc.activePath = []*trieNode{pc.root, recent}
	if pc.pagedOutBytes <= pc.limitBytes {
		t.Fatalf("fixture not over cap: %d <= %d", pc.pagedOutBytes, pc.limitBytes)
	}
	return pc, old, recent, tier
}

func TestRAMCapEvictsAndSpillsOlderPrefix(tt *testing.T) {
	dir := tt.TempDir()
	mlxtest.Run(tt, func(t *mlxtest.T) {
		pc, _, recent, tier := capEnv(tt, t, dir, true)
		pc.enforceEvictionPolicy()
		if pc.pagedOutBytes > pc.limitBytes {
			t.Fatalf("paged out %d over limit %d", pc.pagedOutBytes, pc.limitBytes)
		}
		if len(pc.root.children) != 1 || pc.root.children[0] != recent {
			t.Fatal("cap did not evict the older prefix")
		}
		tier.Finish()
		tier.DrainResults()
		if _, depth, _, ok := tier.LookupDeepest([]int32{1, 2, 3}, 4, "Plain"); !ok || depth != 3 {
			t.Fatal("evicted prefix not spilled to the tier")
		}
		if n := entryFiles(t, dir); n != 1 {
			t.Fatalf("%d entries on disk, want 1", n)
		}
	})
}

func TestRAMCapWithoutTierDropsOlderPrefix(tt *testing.T) {
	dir := tt.TempDir()
	mlxtest.Run(tt, func(t *mlxtest.T) {
		pc, _, recent, tier := capEnv(tt, t, dir, false)
		pc.enforceEvictionPolicy()
		if pc.pagedOutBytes > pc.limitBytes {
			t.Fatalf("paged out %d over limit %d", pc.pagedOutBytes, pc.limitBytes)
		}
		if len(pc.root.children) != 1 || pc.root.children[0] != recent {
			t.Fatal("cap did not drop the older prefix")
		}
		tier.Finish()
		if n := entryFiles(t, dir); n != 0 {
			t.Fatalf("no-tier eviction wrote %d entries", n)
		}
	})
}
