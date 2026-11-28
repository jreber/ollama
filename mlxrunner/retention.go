package mlxrunner

import (
	"context"
	"log/slog"
	"math"
	"slices"
	"time"

	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/coldtier"
)

// Check memory at most once per interval during inference or idle time.
// Admission requests an immediate check. Reclamation waits for GPU completion;
// elapsed time never grants permission to free in-flight storage.
const snapshotCheckInterval = time.Second

// newMemoryMonitor is a test seam for host memory observation failures.
var newMemoryMonitor = discover.NewMemoryMonitor

// snapshotCap is each cache's share of OLLAMA_KV_RAM_BYTES, which bounds
// paged-out snapshot memory only (not live caches or weights). Unset is
// unlimited; enforceEvictionPolicy spills or drops what exceeds it. At least
// 1, since a zero limit means the default budget.
func (r *Runner) snapshotCap() int64 {
	if b := envconfig.KvRamBytes(); b > 0 {
		return max(1, b/int64(max(1, r.parallel)))
	}
	return math.MaxInt64
}

// drainColdResults reconciles finished cold-tier writes once per tier.
func (s *batchScheduler) drainColdResults() {
	var drained []*coldtier.Tier
	for _, slot := range s.slots {
		if slot == nil {
			continue
		}
		for _, c := range []*prefixCache{slot.cache, slot.scoreCache} {
			if c != nil && c.cold != nil && !slices.Contains(drained, c.cold) {
				drained = append(drained, c.cold)
				c.cold.DrainResults()
			}
		}
	}
}

// Keep reclamation local to this runner. Revisit cross-runner pruning after
// disk paging, with headroom for each model's active KV and workspace;
// fitting both sets of weights alone need not improve throughput.
func (s *batchScheduler) trimSnapshots(incoming queuedRequest, destination int) {
	s.drainColdResults()
	if !s.hasPrefixCache() || !mlx.MetalIsAvailable() {
		return
	}
	if s.snapshotTimer == nil {
		s.snapshotTimer = time.NewTimer(snapshotCheckInterval)
	} else {
		s.snapshotTimer.Reset(snapshotCheckInterval)
	}
	var caches, idle []*prefixCache
	var working int64
	for _, slot := range s.slots {
		if slot == nil {
			continue
		}
		for _, c := range []*prefixCache{slot.cache, slot.scoreCache} {
			if c == nil {
				continue
			}
			caches = append(caches, c)
			if c == slot.activeCache() {
				working += int64(c.liveBytes())
			} else {
				idle = append(idle, c)
			}
		}
	}
	var observation discover.MemoryHeadroom
	var err error
	if s.memory == nil {
		s.memory, err = newMemoryMonitor()
	}
	if err == nil {
		observation, err = s.memory.Read()
	}
	if err != nil {
		s.r.snapshotLimitBytes = min(maxPagedOutBytes/int64(max(1, s.r.parallel)), s.r.snapshotCap())
		overLimit := false
		for _, c := range caches {
			c.limitBytes = s.r.snapshotLimitBytes
			overLimit = overLimit || c.pagedOutBytes > c.limitBytes
		}
		if overLimit {
			mlx.DefaultStream().Synchronize()
			preferred := s.matchingHistory(incoming, destination)
			for _, c := range caches {
				for c.pagedOutBytes > c.limitBytes && evictColdHistory([]*prefixCache{c}, nil, preferred) {
				}
			}
			mlx.ClearCache()
		}
		return
	}
	s.r.snapshotLimitBytes = s.r.snapshotCap()
	for _, c := range caches {
		c.limitBytes = s.r.snapshotLimitBytes
	}
	// Active rows may need a copy before writing shared buffers. The idle-row
	// allowance is measured during trimming because eviction can release it.
	trimHistory(caches, idle, s.matchingHistory(incoming, destination), observation, s.snapshotWorkspace+working)
}

// Prefer the arriving request's matching paths, including peer-slot donors.
// This is an eviction preference, not a reservation: severe pressure can still
// discard them. Longer matches take precedence over a shared system prefix.
// Only the destination may reuse local state; donors must have complete saved
// checkpoints. Match media identities and draft lookahead just as lookup does.
func (s *batchScheduler) matchingHistory(incoming queuedRequest, destination int) map[*trieNode]int {
	var tokens []int32
	var items []mediaItem
	score := false
	switch req := incoming.(type) {
	case request:
		tokens, items = req.Tokens, req.MediaItems
	case *evaluationRequest:
		tokens, items, score = req.tokens, req.items, true
	default:
		return nil
	}
	keys := effectiveKeyTokens(tokens, items)
	maxReuse := len(tokens)
	if !score {
		maxReuse = max(0, maxReuse-1) // Generation needs a decode seed.
	}
	preferred := make(map[*trieNode]int)
	for i, slot := range s.slots {
		if slot == nil {
			continue
		}
		c := slot.cache
		if score {
			c = slot.scoreCache
		}
		if c == nil || c.root == nil {
			continue
		}
		plan := c.prefillPlan(len(tokens), items)
		cacheKeys := plan.tag(c.key(keys))
		var path []*trieNode
		var matched int
		if i == destination {
			path, matched = findBestMatch(c.root, cacheKeys[:min(maxReuse, len(cacheKeys))])
			reuse := matched
			if item := insideAtomicItem(items, reuse); item != nil {
				reuse = item.pos
			}
			if reuse = plan.restoreOffset(reuse); reuse < matched {
				path, matched = findBestMatch(c.root, cacheKeys[:reuse])
			}
		} else {
			path, matched = c.sharedPrefix(cacheKeys, min(maxReuse, len(cacheKeys)), items, plan)
		}
		for _, n := range path {
			preferred[n] = matched
		}
	}
	return preferred
}

func trimHistory(caches, idle []*prefixCache, preferred map[*trieNode]int, memory discover.MemoryHeadroom, reserve int64) {
	active, pool := int64(mlx.ActiveMemory()), int64(mlx.CacheMemory())
	storageBefore := active + pool
	copyBytes := idleCopyBytes(idle)
	target := physicalHistoryLimit(memory, storageBefore, active, pool, reserve+copyBytes)
	shortfall := memory.FreeMemoryAboveTarget != nil && *memory.FreeMemoryAboveTarget < 0
	if memory.ReclaimBytes == 0 && !shortfall && active+pendingHistoryBytes(caches) <= target {
		return
	}
	// The scheduler serializes host operations, but GPU work can still be in
	// flight. Finish submitted work before dropping storage or reading allocator
	// counters for eviction. Lazy, unsubmitted graphs retain their own array refs.
	mlx.DefaultStream().Synchronize()
	pressure := memory.ReclaimBytes
	pool = int64(mlx.CacheMemory())
	if (pressure > 0 || shortfall) && pool > 0 {
		mlx.ClearCache()
		pressure = max(0, pressure-pool)
	}
	// Rising host compression asks each runner to yield cold owned history.
	// This is bounded feedback, not a prediction of which process caused pressure.
	reclaimed := reclaimColdHistory(caches, idle, pressure, preferred)
	active, pool = int64(mlx.ActiveMemory()), int64(mlx.CacheMemory())
	// Keep this physical-headroom baseline fixed: evicted buffers enter the
	// allocator pool until ClearCache below. Only usage and the copy reserve vary.
	changed := false
	for {
		// Evicting an idle slot's last history also releases its live buffers.
		// Stop reserving room to copy those buffers before choosing another victim.
		copyBytes = idleCopyBytes(idle)
		target = physicalHistoryLimit(memory, storageBefore, active, pool, reserve+copyBytes)
		if int64(mlx.ActiveMemory())+pendingHistoryBytes(caches) <= target || !evictColdHistory(caches, idle, preferred) {
			break
		}
		changed = true
	}
	if changed {
		// Return the evicted buffers from MLX's allocator pool to the OS.
		mlx.ClearCache()
	}
	slog.Log(context.Background(), logutil.LevelTrace, "MLX cache memory", "available", memory.AvailableRAM, "compression_growth", memory.ReclaimBytes, "compression_reclaimed", reclaimed, "reusable", pool, "reserve", reserve+copyBytes, "target", target, "active_before", active, "active_after", mlx.ActiveMemory())
}

// Allow one idle row to restore history or copy shared buffers on admission.
func idleCopyBytes(idle []*prefixCache) int64 {
	var bytes int64
	for _, c := range idle {
		bytes = max(bytes, int64(c.liveBytes()))
	}
	return bytes
}

// physicalHistoryLimit accounts for native storage changes against the same
// host observation, including allocations completed while synchronizing.
// Re-reading Mach counters can return a cached sample
// and charge a physical shortfall twice, unnecessarily discarding the frontier.
func physicalHistoryLimit(memory discover.MemoryHeadroom, before, active, reusable, reserve int64) int64 {
	released := before - active - reusable
	target := max(1, before+memory.AvailableRAM-reserve)
	if memory.FreeMemoryAboveTarget != nil {
		if immediate := *memory.FreeMemoryAboveTarget + released; immediate < 0 {
			target = min(target, max(1, active+immediate))
		}
	}
	return target
}
