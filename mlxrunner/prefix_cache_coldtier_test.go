package mlxrunner

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/coldtier"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/sample"
)

var testIdentity = []byte("model-identity")

// writeKV appends n token rows to kv, each value determined by its head,
// absolute position and lane alone, so any batching writes the same rows.
func writeKV(kv interface {
	cache.Attention
	Offset() int
}, n int) {
	start := kv.Offset()
	ks := make([]float32, 2*n*4)
	for h := range 2 {
		for p := range n {
			for d := range 4 {
				ks[(h*n+p)*4+d] = float32(h<<20 | (start+p)<<2 | d)
			}
		}
	}
	kv.Update(nil, mlx.FromValues(ks, 1, 2, n, 4), mlx.FromValues(ks, 1, 2, n, 4))
}

// coldEnv is a hand-built trie root -> a[1,2,3] -> b[4,5,6] whose snapshots
// are real KV snapshots, with a cold tier attached.
type coldEnv struct {
	pc   *prefixCache
	a, b *trieNode
	tier *coldtier.Tier
}

func newColdEnv(t *mlxtest.T, dir string) *coldEnv {
	kv := cache.NewKVCache()
	t.Cleanup(kv.Free)
	pc := &prefixCache{caches: []cache.Cache{kv, nil}, method: "Plain", identity: testIdentity}
	pc.ensureRoot()
	writeKV(kv, 3)
	a := pc.root.appendChild([]trieKey{1, 2, 3}, 3)
	a.setSnapshots([]cache.Snapshot{kv.Snapshot(0), nil}, &pc.pagedOutBytes)
	writeKV(kv, 3)
	b := a.appendChild([]trieKey{4, 5, 6}, 6)
	b.setSnapshots([]cache.Snapshot{kv.Snapshot(3), nil}, &pc.pagedOutBytes)
	tier, err := coldtier.Open(dir, 1<<30)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(tier.Close)
	pc.cold = tier
	return &coldEnv{pc: pc, a: a, b: b, tier: tier}
}

// spilled waits for queued writes and loads the entry for tokens.
func (e *coldEnv) spilled(t *mlxtest.T, tokens []int32) (coldtier.SpillPayload, bool) {
	t.Helper()
	return e.spilledAt(t, tokens, len(tokens)-e.pc.draftLookahead)
}

// spilledAt is spilled for an entry at position.
func (e *coldEnv) spilledAt(t *mlxtest.T, tokens []int32, position int) (coldtier.SpillPayload, bool) {
	t.Helper()
	e.tier.Finish()
	e.tier.DrainResults()
	key, depth, _, ok := e.tier.LookupDeepest(tokens, len(tokens)+1, "Plain")
	if !ok || depth != len(tokens) {
		return coldtier.SpillPayload{}, false
	}
	p, err := e.tier.Load(key)
	if err != nil {
		t.Fatal(err)
	}
	if want := coldtier.EntryKeyFor(testIdentity, tokens, nil, "Plain", position); p.Key != want {
		t.Fatalf("key = %s, want %s", p.Key.Hex(), want.Hex())
	}
	return p, true
}

func captureLog(t *mlxtest.T) *bytes.Buffer {
	var buf bytes.Buffer
	prev := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelDebug})))
	t.Cleanup(func() { slog.SetDefault(prev) })
	return &buf
}

func TestEvictLeafSpillsPathToCold(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		e := newColdEnv(t, dir)
		log := captureLog(t)
		e.pc.evictNode(e.b)
		if len(e.a.children) != 0 {
			t.Fatal("leaf not removed")
		}
		p, ok := e.spilled(t, []int32{1, 2, 3, 4, 5, 6})
		if !ok {
			t.Fatal("no entry for root->leaf path")
		}
		if p.Position != 6 {
			t.Fatalf("position = %d, want 6", p.Position)
		}
		nodes, err := decodePath(p.Regions, p.MetaJSON, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer closeDecoded(nodes)
		if len(nodes) != 2 || nodes[0].endOffset != 3 || nodes[1].endOffset != 6 {
			t.Fatalf("decoded nodes = %+v", nodes)
		}
		if s := log.String(); !strings.Contains(s, "cold-tier spill") || !strings.Contains(s, "spill_bytes=") || !strings.Contains(s, "spill_ms=") {
			t.Fatalf("missing spill log: %s", s)
		}
	})
}

func TestEvictInteriorNodeSpillsItsPath(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		e := newColdEnv(t, dir)
		e.pc.evictNode(e.a)
		if e.a.endOffset != 6 {
			t.Fatalf("interior node not merged: end %d", e.a.endOffset)
		}
		p, ok := e.spilled(t, []int32{1, 2, 3})
		if !ok {
			t.Fatal("no entry for root->interior path")
		}
		if p.Position != 3 {
			t.Fatalf("position = %d, want 3", p.Position)
		}
	})
}

func TestEvictMediaNodeNotSpilled(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		e := newColdEnv(t, dir)
		log := captureLog(t)
		e.b.tokens[1] = 1<<31 | 7 // a media fold value
		e.pc.evictNode(e.b)
		e.tier.Finish()
		if des, _ := os.ReadDir(filepath.Join(dir, "entries")); len(des) != 0 {
			t.Fatalf("media path spilled %d entries", len(des))
		}
		if !strings.Contains(log.String(), "skip_unsupported=true") {
			t.Fatalf("missing skip_unsupported log: %s", log.String())
		}
	})
}

func TestEvictUnsupportedSnapshotSkippedAndLogged(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		e := newColdEnv(t, dir)
		log := captureLog(t)
		e.b.setSnapshots([]cache.Snapshot{&fakeSnapshot{}, nil}, &e.pc.pagedOutBytes)
		e.pc.evictNode(e.b)
		if len(e.a.children) != 0 {
			t.Fatal("leaf not removed")
		}
		if _, ok := e.spilled(t, []int32{1, 2, 3, 4, 5, 6}); ok {
			t.Fatal("unsupported snapshot spilled")
		}
		if !strings.Contains(log.String(), "skip_unsupported=true") {
			t.Fatalf("missing skip_unsupported log: %s", log.String())
		}
	})
}

func TestEvictWhenTierRestoreOnlyNoSpill(t *testing.T) {
	roDir := t.TempDir()
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		e := newColdEnv(t, dir)
		owner, err := coldtier.Open(roDir, 1<<30)
		if err != nil {
			t.Fatal(err)
		}
		defer owner.Close()
		ro, err := coldtier.Open(roDir, 1<<30)
		if err != nil {
			t.Fatal(err)
		}
		defer ro.Close()
		if ro.CanSpill() {
			t.Fatal("second open can spill")
		}
		e.pc.cold = ro
		e.pc.evictNode(e.b)
		if des, _ := os.ReadDir(filepath.Join(roDir, "entries")); len(des) != 0 {
			t.Fatalf("restore-only tier wrote %d entries", len(des))
		}
		if _, _, _, ok := ro.LookupDeepest([]int32{1, 2, 3, 4, 5, 6}, 7, ""); ok {
			t.Fatal("restore-only tier indexed a spill")
		}
	})
}

func TestEvictWithoutTierUnchanged(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		e := newColdEnv(t, dir)
		e.pc.cold = nil
		e.pc.evictNode(e.b)
		if len(e.a.children) != 0 || e.b.parent != nil || e.b.snapshots != nil {
			t.Fatal("leaf eviction without tier did not remove the leaf")
		}
		e.pc.evictNode(e.a)
		if len(e.pc.root.children) != 0 {
			t.Fatal("second leaf eviction without tier did not remove the leaf")
		}
	})
}

func TestEncodeDecodePathRoundTrip(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		e := newColdEnv(t, dir)
		e.b.tokens[0] |= 5 << 32 // a prefill width tag survives verbatim
		path := []*trieNode{e.a, e.b}
		regions, meta, ok := encodePath(path, 0)
		if !ok {
			t.Fatal("encodePath failed")
		}
		for _, r := range regions {
			if !strings.HasPrefix(r.Name, "n0.l0.") && !strings.HasPrefix(r.Name, "n1.l0.") {
				t.Fatalf("unexpected region %q", r.Name)
			}
		}
		nodes, err := decodePath(regions, meta, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer closeDecoded(nodes)
		if len(nodes) != len(path) {
			t.Fatalf("decoded %d nodes, want %d", len(nodes), len(path))
		}
		for i, n := range path {
			d := nodes[i]
			if d.endOffset != n.endOffset || !slices.Equal(d.tokens, n.tokens) || len(d.snapshots) != len(n.snapshots) {
				t.Fatalf("node %d: got end %d keys %v (%d layers), want end %d keys %v (%d layers)",
					i, d.endOffset, d.tokens, len(d.snapshots), n.endOffset, n.tokens, len(n.snapshots))
			}
			if d.snapshots[1] != nil {
				t.Fatalf("node %d: nil layer decoded as %T", i, d.snapshots[1])
			}
			want, _, _ := cache.EncodeSnapshot(n.snapshots[0])
			got, _, _ := cache.EncodeSnapshot(d.snapshots[0])
			if !slices.EqualFunc(got, want, func(a, b cache.Region) bool { return a.Name == b.Name && bytes.Equal(a.Bytes, b.Bytes) }) {
				t.Fatalf("node %d: layer 0 bytes differ", i)
			}
		}
	})
}

func TestDecodePathRejectsBadMeta(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		e := newColdEnv(t, dir)
		regions, _, ok := encodePath([]*trieNode{e.a}, 0)
		if !ok {
			t.Fatal("encodePath failed")
		}
		for _, meta := range []string{
			"garbage",
			`{"lookahead":0,"nodes":[{"end":2,"keys":[1,2,3],"layers":[null]}]}`, // edge longer than its offset
			`{"lookahead":0,"nodes":[{"end":3,"keys":[1,2,3],"layers":[{"kind":"kv"}]}]}`,
			`{"lookahead":1,"nodes":[{"end":3,"keys":[1,2,3],"layers":[null]}]}`, // look-ahead mismatch
		} {
			if nodes, err := decodePath(regions, meta, 0); err == nil {
				closeDecoded(nodes)
				t.Errorf("decodePath(%q) succeeded", meta)
			}
		}
	})
}

// packLookahead rewrites e's keys as draft look-ahead 1 keys over raw
// tokens 1..7 (see prefixCache.key).
func (e *coldEnv) packLookahead() {
	e.pc.draftLookahead = 1
	for _, n := range []*trieNode{e.a, e.b} {
		for i, k := range n.tokens {
			n.tokens[i] = k<<32 | (k + 1)
		}
	}
}

func TestEvictLeafSpillsPathToColdLookahead(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		e := newColdEnv(t, dir)
		e.packLookahead()
		e.pc.evictNode(e.b)
		p, ok := e.spilledAt(t, []int32{1, 2, 3, 4, 5, 6, 7}, 6)
		if !ok {
			t.Fatal("no entry for root->leaf look-ahead path")
		}
		if p.Position != 6 || len(p.Tokens) != p.Position+1 {
			t.Fatalf("position %d with %d tokens, want 6 with 7", p.Position, len(p.Tokens))
		}
		nodes, err := decodePath(p.Regions, p.MetaJSON, 1)
		if err != nil {
			t.Fatal(err)
		}
		defer closeDecoded(nodes)
		// The stored raw tokens rebuild the stored keys under the same look-ahead.
		var keys []trieKey
		for _, n := range nodes {
			keys = append(keys, n.tokens...)
		}
		if want := e.pc.key(effectiveKeyTokens(p.Tokens, nil)); !slices.Equal(keys, want) {
			t.Fatalf("decoded keys %v, rebuilt %v", keys, want)
		}
		if _, err := decodePath(p.Regions, p.MetaJSON, 0); err == nil {
			t.Fatal("decodePath accepted a look-ahead mismatch")
		}
	})
}

func TestRawTokensInvertsKey(t *testing.T) {
	for _, lookahead := range []int{0, 1} {
		pc := &prefixCache{draftLookahead: lookahead}
		for _, toks := range [][]int32{nil, {9}, {9, 8}, {1, 2, 3, 4, 5}} {
			keys := pc.key(effectiveKeyTokens(toks, nil))
			got, ok := rawTokens(keys, lookahead)
			want := toks
			if len(keys) == 0 {
				want = nil // no key, nothing to recover
			}
			if !ok || !slices.Equal(got, want) {
				t.Errorf("lookahead %d: rawTokens(key(%v)) = %v, %v", lookahead, toks, got, ok)
			}
		}
	}
	if _, ok := rawTokens([]trieKey{5<<32 | 1}, 0); !ok {
		t.Error("lookahead 0: prefill tag rejected")
	}
	if got, _ := rawTokens([]trieKey{5<<32 | 1}, 0); !slices.Equal(got, []int32{1}) {
		t.Errorf("lookahead 0: tagged key = %v, want [1]", got)
	}
	if _, ok := rawTokens([]trieKey{1<<31 | 7}, 0); ok {
		t.Error("lookahead 0: media key accepted")
	}
	for _, k := range []trieKey{1 << 31, -1<<63 | 2, 2<<32 | 1<<31} {
		if _, ok := rawTokens([]trieKey{k}, 1); ok {
			t.Errorf("lookahead 1: media key %#x accepted", uint64(k))
		}
	}
	if _, ok := rawTokens([]trieKey{1}, 2); ok {
		t.Error("lookahead 2 accepted")
	}
}

func TestEvictDraftLookaheadOverOneSkippedAndLogged(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		e := newColdEnv(t, dir)
		log := captureLog(t)
		e.pc.draftLookahead = 2
		e.pc.evictNode(e.b)
		e.tier.Finish()
		e.tier.DrainResults()
		if _, _, _, ok := e.tier.LookupDeepest([]int32{1, 2, 3, 4, 5, 6}, 99, ""); ok {
			t.Fatal("look-ahead 2 path spilled")
		}
		if !strings.Contains(log.String(), "skip_unsupported=true") {
			t.Fatalf("missing skip_unsupported log: %s", log.String())
		}
	})
}

func TestEvictIncompletePathSkippedAndLogged(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		e := newColdEnv(t, dir)
		log := captureLog(t)
		e.a.setSnapshots([]cache.Snapshot{nil, nil}, &e.pc.pagedOutBytes) // ancestor's KV lives only in the live cache
		e.pc.evictNode(e.b)
		if _, ok := e.spilled(t, []int32{1, 2, 3, 4, 5, 6}); ok {
			t.Fatal("incomplete path spilled")
		}
		if !strings.Contains(log.String(), "skip_incomplete=true") {
			t.Fatalf("missing skip_incomplete log: %s", log.String())
		}
	})
}

// TestSpillLeavesLazyAncestorsLazy: spilling reads lazy snapshots from the
// live buffer instead of copying them into owned GPU memory, so eviction
// never grows pagedOutBytes.
func TestSpillLeavesLazyAncestorsLazy(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		e := newColdEnv(t, dir)
		before := e.pc.pagedOutBytes
		e.pc.evictNode(e.b)
		if _, ok := e.spilled(t, []int32{1, 2, 3, 4, 5, 6}); !ok {
			t.Fatal("no entry")
		}
		if e.pc.pagedOutBytes != before || e.a.snapshots[0].Size() != 0 {
			t.Fatalf("pagedOutBytes %d -> %d, ancestor size %d; want unchanged and lazy", before, e.pc.pagedOutBytes, e.a.snapshots[0].Size())
		}
	})
}

var restoreInputs = []int32{1, 2, 3, 4, 5, 6, 7, 8}

func openTier(t *mlxtest.T, dir string) *coldtier.Tier {
	t.Helper()
	tier, err := coldtier.Open(dir, 1<<30)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(tier.Close)
	return tier
}

// newTiered is a prefix cache over caches with tier attached.
func newTiered(t *mlxtest.T, tier *coldtier.Tier, lookahead int, caches ...cache.Cache) *prefixCache {
	for _, c := range caches {
		if c != nil {
			t.Cleanup(c.Free)
		}
	}
	return &prefixCache{caches: caches, draftLookahead: lookahead, cold: tier, identity: testIdentity, method: "Plain"}
}

type attnCache interface {
	cache.Attention
	Offset() int
}

// runRequest is a generation that prefills inputs up to the decode seed and
// stops: begin, write the remaining rows, close.
func runRequest(pc *prefixCache, inputs []int32) *cacheSession {
	s := pc.begin(inputs, nil)
	n := len(inputs) - 1 - pc.minCacheOffset()
	for _, c := range pc.caches {
		if a, ok := c.(attnCache); ok && n > 0 {
			writeKV(a, n)
		}
	}
	s.close()
	return s
}

// evictAll evicts every node, leaf first, spilling each path.
func evictAll(pc *prefixCache) {
	for len(pc.root.children) > 0 {
		n := pc.root
		for len(n.children) > 0 {
			n = n.children[0]
		}
		if i := slices.Index(pc.activePath, n); i >= 0 {
			pc.activePath = pc.activePath[:i]
		}
		pc.evictNode(n)
	}
}

// settle waits for every queued spill; the tier spills nothing afterward.
func settle(tier *coldtier.Tier) {
	tier.Finish()
	tier.DrainResults()
}

func cacheBytes(caches []cache.Cache) [][]byte {
	var out [][]byte
	mlx.Scoped(func() {
		for _, c := range caches {
			if c == nil {
				continue
			}
			for _, a := range c.State() {
				out = append(out, a.Bytes())
			}
		}
	})
	return out
}

// spilledEnv runs restoreInputs through a fresh cache, evicts it all and
// settles the tier, leaving one entry at position 7 (and none shallower).
func spilledEnv(t *mlxtest.T, dir string, lookahead int) (*prefixCache, *coldtier.Tier) {
	tier := openTier(t, dir)
	pc := newTiered(t, tier, lookahead, cache.NewKVCache())
	runRequest(pc, restoreInputs)
	evictAll(pc)
	settle(tier)
	return pc, tier
}

// hasEntry reports whether the tier holds an entry for exactly tokens.
func hasEntry(tier *coldtier.Tier, tokens []int32) bool {
	_, depth, _, ok := tier.LookupDeepest(tokens, len(tokens)+1, "")
	return ok && depth == len(tokens)
}

func TestBeginRestoresEvictedPrefix(tt *testing.T) {
	dir := tt.TempDir()
	mlxtest.Run(tt, func(t *mlxtest.T) {
		pc, _ := spilledEnv(t, dir, 0)
		log := captureLog(t)
		s := pc.begin(restoreInputs, nil)
		if !slices.Equal(s.remaining, restoreInputs[7:]) || pc.minCacheOffset() != 7 {
			t.Fatalf("remaining %v at offset %d, want only the decode seed at 7", s.remaining, pc.minCacheOffset())
		}
		if !strings.Contains(log.String(), "chosen=disk") {
			t.Fatalf("missing disk decision: %s", log)
		}
		checkTrieInvariants(tt, pc.root)
		if pc.pagedOutBytes <= 0 {
			t.Fatalf("pagedOutBytes = %d, want the restored snapshots counted", pc.pagedOutBytes)
		}
	})
}

// The restored chain is retained, so the next identical request hits memory.
func TestBeginPrefersMemoryWhenNotShallower(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		pc, tier := spilledEnv(t, dir, 0)
		pc.begin(restoreInputs, nil).close()
		// Memory is as deep as the entry: its file is not even opened, so
		// garbage there goes unnoticed.
		bins, _ := filepath.Glob(filepath.Join(dir, "entries", "*.bin"))
		for _, b := range bins {
			if err := os.WriteFile(b, []byte("garbage"), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		log := captureLog(t)
		s := pc.begin(restoreInputs, nil)
		if len(s.remaining) != 1 {
			t.Fatalf("remaining %v, want the decode seed", s.remaining)
		}
		if l := log.String(); !strings.Contains(l, "mem_depth=7") || !strings.Contains(l, "entry_depth=7") || !strings.Contains(l, "chosen=memory") || strings.Contains(l, "restore") {
			t.Fatalf("want a memory decision at equal depth: %s", l)
		}
		if !hasEntry(tier, restoreInputs[:7]) {
			t.Fatal("memory hit peeked and dropped the disk entry")
		}
	})
}

func TestBeginDecisionLog(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		tier := openTier(t, dir)
		pc := newTiered(t, tier, 0, cache.NewKVCache())
		log := captureLog(t)
		want := func(chosen string, fields ...string) {
			t.Helper()
			l := log.String()
			log.Reset()
			for _, f := range append(fields, "cold-tier decision", "disk_bytes=", "resume_bound=8", "chosen="+chosen) {
				if !strings.Contains(l, f) {
					t.Fatalf("decision log missing %q: %s", f, l)
				}
			}
		}
		runRequest(pc, restoreInputs)
		want("fresh", "mem_depth=0", "disk_depth=0")
		evictAll(pc)
		settle(tier)
		pc.begin(restoreInputs, nil).close()
		want("disk", "mem_depth=0", "disk_depth=7")
		pc.begin(restoreInputs, nil)
		want("memory", "mem_depth=7", "entry_depth=7")
	})
}

func TestBeginRestoreLog(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		pc, _ := spilledEnv(t, dir, 0)
		log := captureLog(t)
		pc.begin(restoreInputs, nil)
		for _, f := range []string{"cold-tier restore", "restore_hit=true", "position=7", "bytes=", "restore_ms="} {
			if !strings.Contains(log.String(), f) {
				t.Fatalf("restore log missing %q: %s", f, log)
			}
		}
	})
}

func TestBeginSkipsDiskWhenSlowerThanPrefill(t *testing.T) {
	t.Setenv("OLLAMA_KV_DISK_GBPS", "1e-12")
	t.Setenv("OLLAMA_KV_PREFILL_MS_PER_TOKEN", "0.001")
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		pc, tier := spilledEnv(t, dir, 0)
		log := captureLog(t)
		s := pc.begin(restoreInputs, nil)
		if len(s.remaining) != len(restoreInputs) || !strings.Contains(log.String(), "chosen=fresh") {
			t.Fatalf("remaining %v; want a full prefill: %s", s.remaining, log)
		}
		if !hasEntry(tier, restoreInputs[:7]) {
			t.Fatal("a slow entry was dropped")
		}
	})
}

func TestBeginCorruptEntryFallsBack(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		pc, tier := spilledEnv(t, dir, 0)
		bins, _ := filepath.Glob(filepath.Join(dir, "entries", "*.bin"))
		if len(bins) == 0 {
			t.Fatal("no entry on disk")
		}
		for _, b := range bins {
			if err := os.WriteFile(b, []byte("garbage"), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		log := captureLog(t)
		s := pc.begin(restoreInputs, nil)
		if len(s.remaining) != len(restoreInputs) || len(pc.root.children) != 0 {
			t.Fatalf("remaining %v, %d root children; want a full prefill", s.remaining, len(pc.root.children))
		}
		if hasEntry(tier, restoreInputs[:7]) {
			t.Fatal("corrupt entry kept")
		}
		if l := log.String(); !strings.Contains(l, "cold-tier restore failed") || !strings.Contains(l, "dropped") {
			t.Fatalf("missing failure log: %s", l)
		}
	})
}

// An entry is usable iff its position is within the resume bound: generation
// keeps a decode seed, so an entry covering the whole prompt is too deep.
func TestBeginEntryAtBoundNotChosen(t *testing.T) {
	for _, la := range []int{0, 1} {
		t.Run([]string{"lookahead0", "lookahead1"}[la], func(t *testing.T) {
			dir := t.TempDir()
			mlxtest.Run(t, func(t *mlxtest.T) {
				// The entry sits at position 7 = maxReuse for restoreInputs.
				pc, _ := spilledEnv(t, dir, la)
				if s := pc.begin(restoreInputs, nil); pc.minCacheOffset() != 7 || len(s.remaining) != 1 {
					t.Fatalf("entry at the bound not restored: offset %d, remaining %v", pc.minCacheOffset(), s.remaining)
				}
			})
		})
	}
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		// Position 7 with tokens 1..7 is one deeper than maxReuse 6 for 1..7.
		pc, tier := spilledEnv(t, dir, 0)
		log := captureLog(t)
		s := pc.begin(restoreInputs[:7], nil)
		if len(s.remaining) != 7 || !strings.Contains(log.String(), "chosen=fresh") {
			t.Fatalf("entry past the bound restored: remaining %v: %s", s.remaining, log)
		}
		if !hasEntry(tier, restoreInputs[:7]) {
			t.Fatal("out-of-bound entry dropped")
		}
	})
}

// Interior restored nodes may lack whole-state; the final one must hold it.
func TestRestoreRespectsWholeStateInvariant(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		tier := openTier(t, dir)
		kv, rot := cache.NewKVCache(), cache.NewRotatingKVCache(16)
		pc := newTiered(t, tier, 0, kv, rot)
		pc.ensureRoot()
		writeKV(kv, 3)
		writeKV(rot, 3)
		a := pc.root.appendChild([]trieKey{1, 2, 3}, 3)
		a.setSnapshots([]cache.Snapshot{kv.Snapshot(0), nil}, &pc.pagedOutBytes) // no whole-state at 3
		writeKV(kv, 4)
		writeKV(rot, 4)
		b := a.appendChild([]trieKey{4, 5, 6, 7}, 7)
		b.setSnapshots([]cache.Snapshot{kv.Snapshot(3), rot.Snapshot(3)}, &pc.pagedOutBytes)
		pc.activePath = []*trieNode{pc.root, a, b}
		want := cacheBytes(pc.caches)
		evictAll(pc) // spills [0,7) with whole-state at 7, then [0,3) without
		settle(tier)

		fresh := newTiered(t, tier, 0, cache.NewKVCache(), cache.NewRotatingKVCache(16))
		s := fresh.begin(restoreInputs, nil)
		if fresh.minCacheOffset() != 7 || len(s.remaining) != 1 {
			t.Fatalf("offset %d, remaining %v; want a resume at 7", fresh.minCacheOffset(), s.remaining)
		}
		if got := cacheBytes(fresh.caches); !slices.EqualFunc(got, want, bytes.Equal) {
			t.Fatal("restored state differs")
		}
		path, _ := findBestMatch(fresh.root, fresh.key(effectiveKeyTokens(restoreInputs[:7], nil)))
		if len(path) != 3 || path[1].snapshots[1] != nil || path[2].snapshots[1] == nil {
			t.Fatal("restored chain does not keep the node boundaries and whole-state placement")
		}

		// The [0,3) entry ends without whole-state: unrestorable, dropped.
		other := newTiered(t, tier, 0, cache.NewKVCache(), cache.NewRotatingKVCache(16))
		if s := other.begin(restoreInputs[:4], nil); len(s.remaining) != 4 {
			t.Fatalf("remaining %v, want a full prefill", s.remaining)
		}
		if hasEntry(tier, restoreInputs[:3]) {
			t.Fatal("entry without final whole-state kept")
		}
	})
}

// mutateMeta rewrites p's path meta through fn.
func mutateMeta(t *mlxtest.T, p *coldtier.SpillPayload, fn func(m *pathMeta)) {
	var m pathMeta
	if err := json.Unmarshal([]byte(p.MetaJSON), &m); err != nil {
		t.Fatal(err)
	}
	fn(&m)
	b, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	p.MetaJSON = string(b)
}

func TestRestoreValidationRejects(t *testing.T) {
	var good coldtier.SpillPayload
	mlxtest.Run(t, func(t *mlxtest.T) {
		_, tier := spilledEnv(t, t2dir(t), 0)
		key, _, _, ok := tier.LookupDeepest(restoreInputs, 8, "Plain")
		if !ok {
			t.Fatal("no entry")
		}
		var err error
		if good, err = tier.Load(key); err != nil {
			t.Fatal(err)
		}
	})
	kv := func() cache.Cache { return cache.NewKVCache() }
	cases := []struct {
		name   string
		layer  func() cache.Cache
		mutate func(t *mlxtest.T, p *coldtier.SpillPayload)
	}{
		{"wrong layer count", kv, func(t *mlxtest.T, p *coldtier.SpillPayload) {
			mutateMeta(t, p, func(m *pathMeta) { m.Nodes[0].Layers = append(m.Nodes[0].Layers, nil) })
		}},
		{"final end != position", kv, func(t *mlxtest.T, p *coldtier.SpillPayload) { p.Position, p.Tokens = 6, p.Tokens[:6] }},
		{"position disagrees with tokens", kv, func(t *mlxtest.T, p *coldtier.SpillPayload) { p.Position = 6 }},
		{"kind mismatch", func() cache.Cache { return cache.NewRotatingKVCache(16) }, nil},
		{"kv range != edge", kv, func(t *mlxtest.T, p *coldtier.SpillPayload) {
			mutateMeta(t, p, func(m *pathMeta) { m.Nodes[0].Layers[0]["from"], m.Nodes[0].Layers[0]["to"] = 1, 8 })
		}},
		{"noncontiguous edges", kv, func(t *mlxtest.T, p *coldtier.SpillPayload) {
			mutateMeta(t, p, func(m *pathMeta) { m.Nodes[0].Keys = m.Nodes[0].Keys[1:] })
		}},
		{"leftover region", kv, func(t *mlxtest.T, p *coldtier.SpillPayload) {
			p.Regions = append(slices.Clone(p.Regions), cache.Region{Name: "n3.l0.keys", Bytes: []byte{1}})
		}},
		{"corrupt region", kv, func(t *mlxtest.T, p *coldtier.SpillPayload) {
			p.Regions = slices.Clone(p.Regions)
			p.Regions[0].Bytes = p.Regions[0].Bytes[:3]
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			mlxtest.Run(t, func(t *mlxtest.T) {
				p := good
				if tc.mutate != nil {
					tc.mutate(t, &p)
				}
				tier := openTier(t, dir)
				tier.Spill(p, "Plain")
				settle(tier)
				pc := newTiered(t, tier, 0, tc.layer())
				log := captureLog(t)
				s := pc.begin(restoreInputs, nil)
				if len(s.remaining) != len(restoreInputs) || len(pc.root.children) != 0 || pc.pagedOutBytes != 0 {
					t.Fatalf("remaining %v, %d root children, %d paged bytes; want nothing installed",
						s.remaining, len(pc.root.children), pc.pagedOutBytes)
				}
				if hasEntry(tier, p.Tokens) {
					t.Fatal("invalid entry kept")
				}
				if !strings.Contains(log.String(), "cold-tier restore failed") {
					t.Fatalf("missing failure log: %s", log)
				}
			})
		})
	}
}

// t2dir is a temp dir for a test running on the MLX thread.
func t2dir(t *mlxtest.T) string {
	dir, err := os.MkdirTemp("", "coldrestore")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(dir) })
	return dir
}

func TestRestoreSkippedForMediaAndScoring(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		pc, tier := spilledEnv(t, dir, 0)
		log := captureLog(t)
		items := []mediaItem{{pos: 7, length: 1, fold: foldValue([]byte("img"), nil), item: &model.PreparedItem{Causal: true}}}
		if s := pc.begin(restoreInputs, items); len(s.remaining) != len(restoreInputs) {
			t.Fatalf("media request remaining %v", s.remaining)
		}
		if s := pc.beginScore(restoreInputs, nil); len(s.remaining) != len(restoreInputs) {
			t.Fatalf("scoring request remaining %v", s.remaining)
		}
		if strings.Contains(log.String(), "cold-tier") || len(pc.root.children) != 0 {
			t.Fatalf("cold tier consulted: %s", log)
		}
		if !hasEntry(tier, restoreInputs[:7]) {
			t.Fatal("entry dropped")
		}
	})
}

func TestBeginWithoutTierUnchanged(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		pc, _ := spilledEnv(t, dir, 0)
		pc.cold = nil
		log := captureLog(t)
		if s := pc.begin(restoreInputs, nil); len(s.remaining) != len(restoreInputs) {
			t.Fatalf("remaining %v", s.remaining)
		}
		if strings.Contains(log.String(), "cold-tier") {
			t.Fatalf("cold tier consulted: %s", log)
		}
	})
}

// A cache filled, evicted to disk and restored in a new process (fresh tier
// and caches over the same dir) resumes at the same offset with the same K/V.
func TestColdRestoreEndToEnd(t *testing.T) {
	for _, la := range []int{0, 1} {
		t.Run([]string{"lookahead0", "lookahead1"}[la], func(t *testing.T) {
			dir := t.TempDir()
			mlxtest.Run(t, func(t *mlxtest.T) {
				tier := openTier(t, dir)
				pc := newTiered(t, tier, la, cache.NewKVCache())
				runRequest(pc, restoreInputs)
				offset, want := pc.minCacheOffset(), cacheBytes(pc.caches)
				evictAll(pc)
				tier.Close()

				fresh := newTiered(t, openTier(t, dir), la, cache.NewKVCache())
				s := fresh.begin(restoreInputs, nil)
				if fresh.minCacheOffset() != offset || offset != 7 || len(s.remaining) != 1 {
					t.Fatalf("resumed at %d (spilled at %d), remaining %v", fresh.minCacheOffset(), offset, s.remaining)
				}
				if got := cacheBytes(fresh.caches); len(got) == 0 || !slices.EqualFunc(got, want, bytes.Equal) {
					t.Fatal("restored K/V differs from the original")
				}
				// The retained chain serves the next request from memory.
				s.close()
				log := captureLog(t)
				fresh.begin(restoreInputs, nil)
				if !strings.Contains(log.String(), "chosen=memory") {
					t.Fatalf("restored chain not retained: %s", log)
				}
			})
		})
	}
}

// A memory match that ends inside an edge splits it to attach the restored
// tail, keeping sibling edges prefix-free.
func TestRestoreSplitsPartialMemoryEdge(tt *testing.T) {
	dir := tt.TempDir()
	mlxtest.Run(tt, func(t *mlxtest.T) {
		pc, _ := spilledEnv(t, dir, 0)
		// Memory now holds 1,2,3,9,9 [0,4): a partial match of 3 for restoreInputs.
		runRequest(pc, []int32{1, 2, 3, 9, 9})
		s := pc.begin(restoreInputs, nil)
		if pc.minCacheOffset() != 7 || len(s.remaining) != 1 {
			t.Fatalf("offset %d, remaining %v", pc.minCacheOffset(), s.remaining)
		}
		checkTrieInvariants(tt, pc.root)
		if len(pc.root.children) != 1 || pc.root.children[0].endOffset != 3 || len(pc.root.children[0].children) != 2 {
			t.Fatal("restored tail not attached under the split memory edge")
		}
		if !slices.EqualFunc(cacheBytes(pc.caches), uninterrupted(t, 7, cache.NewKVCache()), bytes.Equal) {
			t.Fatal("state differs from an uninterrupted prefill")
		}
	})
}

// uninterrupted is the state of caches after prefilling n tokens in one run.
func uninterrupted(t *mlxtest.T, n int, caches ...cache.Cache) [][]byte {
	for _, c := range caches {
		t.Cleanup(c.Free)
		writeKV(c.(attnCache), n)
	}
	return cacheBytes(caches)
}

// corruptBlobs flips the last blob byte of every entry file in dir: Peek
// still reads the headers, a Load fails and drops the entry.
func corruptBlobs(t *mlxtest.T, dir string) {
	bins, _ := filepath.Glob(filepath.Join(dir, "entries", "*.bin"))
	if len(bins) == 0 {
		t.Fatal("no entry on disk")
	}
	for _, bin := range bins {
		b, err := os.ReadFile(bin)
		if err != nil {
			t.Fatal(err)
		}
		b[len(b)-1] ^= 0xff
		if err := os.WriteFile(bin, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

// runAligned is a generation through the pipeline's snapshot schedule:
// prefill to the decode seed, then decode generated (all but the last token
// is evaluated), then close.
func runAligned(pc *prefixCache, inputs, generated []int32) *cacheSession {
	s := pc.begin(inputs, nil)
	s.scheduleGenerationSnapshots()
	feed := func(n int) {
		for _, c := range pc.caches {
			if a, ok := c.(attnCache); ok && n > 0 {
				writeKV(a, n)
			}
		}
	}
	feed(len(inputs) - 1 - pc.minCacheOffset())
	s.attachPrefillSnapshots()
	if len(generated) > 0 {
		s.outputs = generated
		feed(len(generated))
	}
	s.close()
	return s
}

func seq(n int) []int32 {
	out := make([]int32, n)
	for i := range out {
		out[i] = int32(i + 1)
	}
	return out
}

// alignedSpilled runs prompt (with generated) through an aligned-prefill
// cache of KV and rotating layers, evicts it all and settles the tier.
func alignedSpilled(t *mlxtest.T, dir string, prompt, generated []int32) (*prefixCache, *coldtier.Tier) {
	tier := openTier(t, dir)
	pc := newTiered(t, tier, 0, cache.NewKVCache(), cache.NewRotatingKVCache(4096))
	pc.alignPrefill = true
	runAligned(pc, prompt, generated)
	evictAll(pc)
	settle(tier)
	return pc, tier
}

func newAligned(t *mlxtest.T, tier *coldtier.Tier) *prefixCache {
	pc := newTiered(t, tier, 0, cache.NewKVCache(), cache.NewRotatingKVCache(4096))
	pc.alignPrefill = true
	return pc
}

// A follow-up turn shares the full first batch with the stored path but not
// the stored partial batch's width tag: only the leading matching nodes are
// restored, the request resumes at the last full batch, and the entry stays.
func TestRestoreFollowUpInstallsLeadingMatchingNodes(tt *testing.T) {
	dir := tt.TempDir()
	mlxtest.Run(tt, func(t *mlxtest.T) {
		// Plan [2048, 2056, 2059]; nodes end at 2048, 2056 and 2061.
		_, tier := alignedSpilled(t, dir, seq(2060), []int32{2061, 2062})
		pc := newAligned(t, tier)
		log := captureLog(t)
		follow := seq(2080) // plan [2048, 2076, 2079]: key 2048's tag differs
		s := pc.begin(follow, nil)
		if pc.minCacheOffset() != 2048 || len(s.remaining) != 2080-2048 {
			t.Fatalf("offset %d, remaining %d; want a resume at 2048", pc.minCacheOffset(), len(s.remaining))
		}
		for _, f := range []string{"chosen=disk", "disk_depth=2048", "entry_depth=2061", "restore_hit=true", "position=2061", "restored_depth=2048"} {
			if !strings.Contains(log.String(), f) {
				t.Fatalf("log missing %q: %s", f, log)
			}
		}
		checkTrieInvariants(tt, pc.root)
		if len(pc.root.children) != 1 || pc.root.children[0].endOffset != 2048 || len(pc.root.children[0].children) != 0 {
			t.Fatal("installed more than the matching node")
		}
		if !hasEntry(tier, seq(2061)) {
			t.Fatal("entry dropped on a tag mismatch")
		}
		// disk_bytes is the restored head; the decision prices the whole
		// entry, which Load reads.
		diskBytes, entryBytes := logInt(t, log.String(), "disk_bytes"), logInt(t, log.String(), "entry_bytes")
		if diskBytes <= 0 || diskBytes >= entryBytes {
			t.Fatalf("disk_bytes %d, entry_bytes %d; want the head's bytes", diskBytes, entryBytes)
		}
		if d := logInt(t, log.String(), "decision_bytes"); d != entryBytes {
			t.Fatalf("decision_bytes %d, want entry_bytes %d", d, entryBytes)
		}
		want := uninterrupted(t, 2048, cache.NewKVCache(), cache.NewRotatingKVCache(4096))
		if !slices.EqualFunc(cacheBytes(pc.caches), want, bytes.Equal) {
			t.Fatal("state differs from an uninterrupted prefill")
		}
	})
}

// Load reads the whole entry, so a short usable head of a long entry is not
// restored when reading all of it is slower than prefilling the head.
func TestDecisionPricesWholeEntry(tt *testing.T) {
	dir := tt.TempDir()
	mlxtest.Run(tt, func(t *mlxtest.T) {
		_, tier := alignedSpilled(t, dir, seq(2060), []int32{2061, 2062})
		probe := newAligned(t, tier)
		log := captureLog(t)
		probe.begin(seq(2080), nil) // defaults: restores the 2048 head
		diskBytes, entryBytes := logInt(t, log.String(), "disk_bytes"), logInt(t, log.String(), "entry_bytes")
		if diskBytes <= 0 || diskBytes >= entryBytes {
			t.Fatalf("disk_bytes %d, entry_bytes %d; want a head shorter than the entry", diskBytes, entryBytes)
		}
		// At 1 GB/s, prefilling 2048 tokens costs as much as reading a size
		// halfway between the head and the whole entry.
		mid := float64(diskBytes+entryBytes) / 2
		for k, v := range map[string]string{
			"OLLAMA_KV_DISK_GBPS":            "1",
			"OLLAMA_KV_PREFILL_MS_PER_TOKEN": strconv.FormatFloat(mid/2048e6, 'g', -1, 64),
		} {
			prev, had := os.LookupEnv(k)
			os.Setenv(k, v)
			t.Cleanup(func() {
				if had {
					os.Setenv(k, prev)
				} else {
					os.Unsetenv(k)
				}
			})
		}
		log.Reset()
		pc := newAligned(t, tier)
		s := pc.begin(seq(2080), nil)
		if l := log.String(); len(s.remaining) != 2080 || !strings.Contains(l, "chosen=fresh") || strings.Contains(l, "restore_hit") {
			t.Fatalf("remaining %d; want a fresh prefill: %s", len(s.remaining), l)
		}
		if d := logInt(t, log.String(), "decision_bytes"); d != entryBytes {
			t.Fatalf("decision_bytes %d, want entry_bytes %d", d, entryBytes)
		}
	})
}

// logInt is the integer value of the last name= field in log.
func logInt(t *mlxtest.T, log, name string) int64 {
	i := strings.LastIndex(log, " "+name+"=")
	if i < 0 {
		t.Fatalf("log has no %s: %s", name, log)
	}
	v, _, _ := strings.Cut(log[i+len(name)+2:], " ")
	n, err := strconv.ParseInt(v, 10, 64)
	if err != nil {
		t.Fatal(err)
	}
	return n
}

// Once memory holds the matching head, a follow-up turn never reads the
// deeper entry's blobs: they are corrupt here, so a read would drop it.
func TestFollowUpWithMemoryHeadReadsNoBlobs(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		_, tier := alignedSpilled(t, dir, seq(2060), []int32{2061, 2062})
		for _, n := range []int{2048, 2056} { // keep only the deepest entry
			key, _, _, _ := tier.LookupDeepest(seq(n), n+1, "")
			tier.Remove(key)
		}
		corruptBlobs(t, dir)
		pc := newAligned(t, tier)
		runAligned(pc, seq(2052), nil) // memory: [0,2048) tagged as the follow-up's
		log := captureLog(t)
		for range 3 {
			s := pc.begin(seq(2080), nil)
			if pc.minCacheOffset() != 2048 || len(s.remaining) != 2080-2048 {
				t.Fatalf("offset %d, remaining %d; want the memory head", pc.minCacheOffset(), len(s.remaining))
			}
		}
		l := log.String()
		if strings.Count(l, "chosen=memory") != 3 || !strings.Contains(l, "mem_depth=2048 disk_depth=2048") || strings.Contains(l, "restore") {
			t.Fatalf("want three memory decisions without a read: %s", l)
		}
		if !hasEntry(tier, seq(2061)) {
			t.Fatal("entry dropped: its blobs were read")
		}
	})
}

// The matching run ends at a node without whole-state: the restore stops at
// the deepest matching node that holds it.
func TestRestoreTrimsToDeepestWholeStateNode(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		tier := openTier(t, dir)
		kv, rot := cache.NewKVCache(), cache.NewRotatingKVCache(16)
		pc := newTiered(t, tier, 0, kv, rot)
		pc.ensureRoot()
		writeKV(kv, 3)
		writeKV(rot, 3)
		a := pc.root.appendChild([]trieKey{1, 2, 3}, 3)
		a.setSnapshots([]cache.Snapshot{kv.Snapshot(0), rot.Snapshot(0)}, &pc.pagedOutBytes)
		writeKV(kv, 2)
		writeKV(rot, 2)
		b := a.appendChild([]trieKey{4, 5}, 5)
		b.setSnapshots([]cache.Snapshot{kv.Snapshot(3), nil}, &pc.pagedOutBytes) // no whole-state
		writeKV(kv, 2)
		writeKV(rot, 2)
		c := b.appendChild([]trieKey{6 | 2<<32, 7}, 7) // a width tag the request lacks
		c.setSnapshots([]cache.Snapshot{kv.Snapshot(5), rot.Snapshot(5)}, &pc.pagedOutBytes)
		pc.activePath = []*trieNode{pc.root, a, b, c}
		pc.evictNode(c)
		settle(tier)

		fresh := newTiered(t, tier, 0, cache.NewKVCache(), cache.NewRotatingKVCache(16))
		log := captureLog(t)
		s := fresh.begin(restoreInputs, nil)
		if fresh.minCacheOffset() != 3 || len(s.remaining) != 5 || !strings.Contains(log.String(), "restored_depth=3") {
			t.Fatalf("offset %d, remaining %v; want a resume at 3: %s", fresh.minCacheOffset(), s.remaining, log)
		}
		if len(fresh.root.children) != 1 || len(fresh.root.children[0].children) != 0 {
			t.Fatal("installed past the deepest whole-state node")
		}
		if !hasEntry(tier, seq(7)) {
			t.Fatal("entry dropped")
		}
	})
}

func TestDropColdKeepsPendingEntry(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		pc, tier := spilledEnv(t, dir, 0)
		key, _, _, _ := tier.LookupDeepest(restoreInputs[:7], 8, "")
		pc.dropCold(key, fmt.Errorf("load: %w", coldtier.ErrPending))
		if !hasEntry(tier, restoreInputs[:7]) {
			t.Fatal("pending entry dropped")
		}
		pc.dropCold(key, errors.New("bad"))
		if hasEntry(tier, restoreInputs[:7]) {
			t.Fatal("failed entry kept")
		}
	})
}

func TestRestoreExactResendInstallsFullChain(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		_, tier := alignedSpilled(t, dir, seq(12), nil) // nodes end at 8 and 11
		pc := newAligned(t, tier)
		log := captureLog(t)
		s := pc.begin(seq(12), nil)
		if pc.minCacheOffset() != 11 || len(s.remaining) != 1 {
			t.Fatalf("offset %d, remaining %v; want the full chain", pc.minCacheOffset(), s.remaining)
		}
		if !strings.Contains(log.String(), "restored_depth=11") {
			t.Fatalf("log: %s", log)
		}
	})
}

func TestRestoreFirstNodeMismatchInstallsNothing(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		_, tier := alignedSpilled(t, dir, seq(12), nil) // key 0 tagged 8
		corruptBlobs(t, dir)                            // a blob read would drop it
		pc := newAligned(t, tier)
		log := captureLog(t)
		s := pc.begin(seq(20), nil) // key 0 tagged 16
		if len(s.remaining) != 20 || len(pc.root.children) != 0 || pc.pagedOutBytes != 0 {
			t.Fatalf("remaining %d, %d root children; want nothing installed", len(s.remaining), len(pc.root.children))
		}
		if l := log.String(); !strings.Contains(l, "disk_depth=0") || !strings.Contains(l, "entry_depth=11") || !strings.Contains(l, "chosen=fresh") || strings.Contains(l, "restore") {
			t.Fatalf("log: %s", log)
		}
		if !hasEntry(tier, seq(11)) {
			t.Fatal("entry dropped on a key mismatch")
		}
	})
}

func TestRestoreNotDeeperThanMemoryInstallsNothing(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		_, tier := alignedSpilled(t, dir, seq(2060), []int32{2061, 2062})
		pc := newAligned(t, tier)
		pc.ensureRoot()
		follow := seq(2080)
		keys := pc.prefillPlan(len(follow), nil).tag(pc.key(effectiveKeyTokens(follow, nil)))
		// Memory as deep as the matching run (2048): the disk entry is deeper
		// (2061) but its usable part is not.
		if pc.restoreCold(effectiveKeyTokens(follow, nil), keys, 2048, 2080) {
			t.Fatal("restored a chain no deeper than memory")
		}
		if len(pc.root.children) != 0 || pc.pagedOutBytes != 0 {
			t.Fatal("installed nodes")
		}
		if !hasEntry(tier, seq(2061)) {
			t.Fatal("entry dropped")
		}
	})
}

// TestRestoreEntryChangedBeforeLoad: another process re-spills the same key
// between Peek and Load. The decision does not hold for the new file, which
// may be valid for other requests: nothing installed, the entry kept.
func TestRestoreEntryChangedBeforeLoad(t *testing.T) {
	cases := map[string]func(t *mlxtest.T, p *coldtier.SpillPayload){
		"different meta": func(t *mlxtest.T, p *coldtier.SpillPayload) {
			mutateMeta(t, p, func(m *pathMeta) { m.Nodes[0].Keys[0] |= 5 << 32 })
		},
		"different region lengths": func(t *mlxtest.T, p *coldtier.SpillPayload) {
			p.Regions = slices.Clone(p.Regions)
			p.Regions[0].Bytes = p.Regions[0].Bytes[:8]
		},
	}
	for name, mutate := range cases {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			mlxtest.Run(t, func(t *mlxtest.T) {
				pc, tier := spilledEnv(t, dir, 0)
				key, _, _, _ := tier.LookupDeepest(restoreInputs[:7], 8, "")
				good, err := tier.Load(key)
				if err != nil {
					t.Fatal(err)
				}
				other := good
				mutate(t, &other)
				beforeColdLoad = func() {
					bin := filepath.Join(dir, "entries", key.Hex()+".bin")
					if err := os.WriteFile(bin, coldtier.EncodeEntry(other), 0o644); err != nil {
						t.Fatal(err)
					}
				}
				t.Cleanup(func() { beforeColdLoad = func() {} })
				log := captureLog(t)
				s := pc.begin(restoreInputs, nil)
				if len(s.remaining) != len(restoreInputs) || len(pc.root.children) != 0 || pc.pagedOutBytes != 0 {
					t.Fatalf("remaining %v, %d root children, %d paged bytes; want nothing installed",
						s.remaining, len(pc.root.children), pc.pagedOutBytes)
				}
				if l := log.String(); !strings.Contains(l, "reason=\"entry changed\"") || strings.Contains(l, "restore failed") {
					t.Fatalf("want an entry-changed skip: %s", l)
				}
				if !hasEntry(tier, restoreInputs[:7]) {
					t.Fatal("changed entry dropped")
				}
			})
		})
	}
}

// branches runs one request per input on pc, each its own root branch, and
// orders their nodes' last use oldest first.
func branches(pc *prefixCache, inputs ...[]int32) {
	for _, in := range inputs {
		runRequest(pc, in)
	}
	base := time.Now()
	for i, in := range inputs {
		path, _ := findBestMatch(pc.root, pc.key(effectiveKeyTokens(in[:len(in)-1], nil)))
		path[len(path)-1].lastUsed = base.Add(time.Duration(i) * time.Second)
	}
}

// onDisk reopens dir (restore-only while the writer holds its lock) and
// reports which entries for tokens it holds.
func onDisk(t *mlxtest.T, dir string, tokens ...[]int32) []bool {
	t.Helper()
	tier, err := coldtier.Open(dir, 1<<30)
	if err != nil {
		t.Fatal(err)
	}
	defer tier.Close()
	var got []bool
	for _, tok := range tokens {
		got = append(got, hasEntry(tier, tok))
	}
	return got
}

func TestUnloadSpillsNewestThenFinishes(t *testing.T) {
	a, b, c, d := []int32{10, 11, 12, 13}, []int32{20, 21, 22, 23}, []int32{30, 31, 32, 33}, []int32{40, 41, 42, 43}
	t.Run("newest three", func(tt *testing.T) {
		dir := tt.TempDir()
		mlxtest.Run(tt, func(t *mlxtest.T) {
			tier := openTier(t, dir)
			pc := newTiered(t, tier, 0, cache.NewKVCache())
			branches(pc, a, b, c, d)
			pc.spillOnUnload(time.Now().Add(unloadSpillDeadline))
			tier.Finish()
			if got := onDisk(t, dir, a[:3], b[:3], c[:3], d[:3]); !slices.Equal(got, []bool{false, true, true, true}) {
				t.Fatalf("on disk a,b,c,d = %v, want the newest three", got)
			}
		})
	})
	t.Run("entries already on disk are skipped", func(tt *testing.T) {
		dir := tt.TempDir()
		mlxtest.Run(tt, func(t *mlxtest.T) {
			first := openTier(t, dir)
			pc := newTiered(t, first, 0, cache.NewKVCache())
			branches(pc, c)
			pc.spillOnUnload(time.Now().Add(unloadSpillDeadline))
			first.Close()

			tier := openTier(t, dir)
			pc = newTiered(t, tier, 0, cache.NewKVCache())
			branches(pc, a, b, c, d)
			pc.spillOnUnload(time.Now().Add(unloadSpillDeadline))
			tier.Finish()
			if got := onDisk(t, dir, a[:3], b[:3], c[:3], d[:3]); !slices.Equal(got, []bool{true, true, true, true}) {
				t.Fatalf("on disk a,b,c,d = %v, want c skipped and a spilled", got)
			}
		})
	})
	t.Run("live state is paged out first", func(tt *testing.T) {
		dir := tt.TempDir()
		mlxtest.Run(tt, func(t *mlxtest.T) {
			tier := openTier(t, dir)
			pc := newTiered(t, tier, 0, cache.NewKVCache())
			// No session close: the prefilled state is only live.
			pc.begin(a, nil)
			writeKV(pc.caches[0].(attnCache), 3)
			pc.activePath = append(pc.activePath, pc.root.appendChild(pc.key(effectiveKeyTokens(a[:3], nil)), 3))
			pc.spillOnUnload(time.Now().Add(unloadSpillDeadline))
			tier.Finish()
			if got := onDisk(t, dir, a[:3]); !got[0] {
				t.Fatal("live frontier not spilled")
			}
		})
	})
	t.Run("no tier", func(tt *testing.T) {
		mlxtest.Run(tt, func(t *mlxtest.T) {
			pc := newTiered(t, nil, 0, cache.NewKVCache())
			branches(pc, a)
			pc.spillOnUnload(time.Now().Add(unloadSpillDeadline))
			(*prefixCache)(nil).spillOnUnload(time.Now().Add(unloadSpillDeadline))
		})
	})
}

var baseIdentity = coldIdentity{
	Layers: []manifest.Layer{
		{MediaType: "application/vnd.docker.container.image.v1+json", Digest: "sha256:c0"},
		{MediaType: manifest.MediaTypeImageTensor, Name: "w0", Digest: "sha256:aa"},
		{MediaType: manifest.MediaTypeImageTensor, Name: "w1", Digest: "sha256:bb"},
		{MediaType: "application/vnd.ollama.image.json", Name: "config.json", Digest: "sha256:cf"},
		{MediaType: "application/vnd.ollama.image.json", Name: "draft/config.json", Digest: "sha256:df"},
		{MediaType: "application/vnd.ollama.image.template", Digest: "sha256:te"},
	},
	KVCacheType:  "",
	Lookahead:    0,
	Kinds:        []string{"*cache.KVCache"},
	MLX:          "0.30.0",
	Ollama:       "0.0.0",
	Executable:   "exe-sum",
	MLXLibrary:   "lib-id",
	AlignPrefill: false,
}

// Spilled through spillOnUnload and reopened as a new process would (fresh
// caches and tier over the identity's dir), the prefix restores.
func TestReopenRestores(t *testing.T) {
	for _, la := range []int{0, 1} {
		t.Run([]string{"lookahead0", "lookahead1"}[la], func(tt *testing.T) {
			base := tt.TempDir()
			id := baseIdentity
			id.Lookahead = la
			mlxtest.Run(tt, func(t *mlxtest.T) {
				tier := openColdTier(base, id.sum(), 1<<30)
				if tier == nil {
					t.Fatal("no tier")
				}
				pc := newTiered(t, tier, la, cache.NewKVCache())
				runRequest(pc, restoreInputs)
				want := cacheBytes(pc.caches)
				pc.spillOnUnload(time.Now().Add(unloadSpillDeadline))
				tier.Close()

				reopened := openColdTier(base, id.sum(), 1<<30)
				t.Cleanup(reopened.Close)
				fresh := newTiered(t, reopened, la, cache.NewKVCache())
				s := fresh.begin(restoreInputs, nil)
				if fresh.minCacheOffset() != 7 || len(s.remaining) != 1 {
					t.Fatalf("resumed at %d, remaining %v; want 7", fresh.minCacheOffset(), s.remaining)
				}
				if got := cacheBytes(fresh.caches); len(got) == 0 || !slices.EqualFunc(got, want, bytes.Equal) {
					t.Fatal("restored K/V differs from the original")
				}
			})
		})
	}
}

// Changing any identity input, or the drafting method, misses what was
// spilled under the original.
func TestIdentityChangeMisses(tt *testing.T) {
	base := tt.TempDir()
	mlxtest.Run(tt, func(t *mlxtest.T) {
		tier := openColdTier(base, baseIdentity.sum(), 1<<30)
		pc := newTiered(t, tier, 0, cache.NewKVCache())
		runRequest(pc, restoreInputs)
		pc.spillOnUnload(time.Now().Add(unloadSpillDeadline))
		tier.Close()

		resumes := func(id coldIdentity, method string) bool {
			tier := openColdTier(base, id.sum(), 1<<30)
			if tier == nil {
				t.Fatal("no tier")
			}
			defer tier.Close()
			fresh := newTiered(t, tier, 0, cache.NewKVCache())
			fresh.method = method
			fresh.begin(restoreInputs, nil)
			defer fresh.close()
			return fresh.minCacheOffset() == 7
		}
		if !resumes(baseIdentity, "Plain") {
			t.Fatal("unchanged identity missed")
		}
		changes := map[string]func(*coldIdentity){
			"weight digest": func(id *coldIdentity) { id.Layers[1].Digest = "sha256:ab" },
			"layer order":   func(id *coldIdentity) { id.Layers[1], id.Layers[2] = id.Layers[2], id.Layers[1] },
			// A config-only `ollama create` over the same tensor blobs.
			"config layer": func(id *coldIdentity) { id.Layers[3].Digest = "sha256:cg" },
			"draft config": func(id *coldIdentity) { id.Layers[4].Digest = "sha256:dg" },
			"model config": func(id *coldIdentity) { id.Layers[0].Digest = "sha256:c1" },
			// Over-invalidates (a template does not change K/V), which is safe.
			"template layer": func(id *coldIdentity) { id.Layers[5].Digest = "sha256:tf" },
			"media type":     func(id *coldIdentity) { id.Layers[3].MediaType = "application/vnd.ollama.image.other" },
			"kv cache type":  func(id *coldIdentity) { id.KVCacheType = "q8_0" },
			"lookahead":      func(id *coldIdentity) { id.Lookahead = 1 },
			"kinds":          func(id *coldIdentity) { id.Kinds = []string{"*cache.RotatingKVCache"} },
			"mlx version":    func(id *coldIdentity) { id.MLX = "0.30.1" },
			"ollama":         func(id *coldIdentity) { id.Ollama = "0.0.1" },
			// Every source build is version 0.0.0: the binary itself counts.
			"executable":    func(id *coldIdentity) { id.Executable = "exe-sum2" },
			"mlx library":   func(id *coldIdentity) { id.MLXLibrary = "lib-id2" },
			"align prefill": func(id *coldIdentity) { id.AlignPrefill = true },
			"field boundary": func(id *coldIdentity) {
				id.Layers[1].Name, id.Layers[1].Digest = "w0sha256:aa", ""
			},
		}
		for name, change := range changes {
			id := baseIdentity
			id.Layers = slices.Clone(id.Layers)
			change(&id)
			if id.sum() == baseIdentity.sum() {
				t.Errorf("%s: identity unchanged", name)
				continue
			}
			if resumes(id, "Plain") {
				t.Errorf("%s: changed identity restored", name)
			}
		}
		if resumes(baseIdentity, "Mtp") {
			t.Error("method Mtp restored a Plain entry")
		}
		if !resumes(baseIdentity, "Plain") {
			t.Fatal("original entry lost")
		}
	})
}

func TestColdTierConfig(tt *testing.T) {
	mlxtest.Run(tt, func(t *mlxtest.T) {
		if tier := openColdTier("", baseIdentity.sum(), 1<<30); tier != nil {
			t.Fatal("tier opened with OLLAMA_KV_DISK_DIR unset")
		}
		// A regular file where the directory should be: Open fails, the
		// model runs without a tier and says so once.
		file := filepath.Join(tt.TempDir(), "file")
		if err := os.WriteFile(file, nil, 0o644); err != nil {
			t.Fatal(err)
		}
		log := captureLog(t)
		if tier := openColdTier(file, baseIdentity.sum(), 1<<30); tier != nil {
			t.Fatal("tier opened over a file")
		}
		if n := strings.Count(log.String(), "level=WARN"); n != 1 {
			t.Fatalf("want one warning, got %d: %s", n, log)
		}
		// The identity dir is named by the hex identity; stale identities
		// beyond the budget are collected on open.
		base := tt.TempDir()
		stale := filepath.Join(base, strings.Repeat("0", 64))
		if err := os.MkdirAll(filepath.Join(stale, "entries"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(stale, "entries", "x.bin"), make([]byte, 100), 0o644); err != nil {
			t.Fatal(err)
		}
		tier := openColdTier(base, baseIdentity.sum(), 10)
		defer tier.Close()
		id := baseIdentity.sum()
		if _, err := os.Stat(filepath.Join(base, coldtier.EntryKey(id).Hex(), "entries")); err != nil {
			t.Fatal(err)
		}
		if _, err := os.Stat(stale); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("stale identity dir kept: %v", err)
		}
	})
}

func TestColdMethod(t *testing.T) {
	if got := coldMethod(nil); got != "Plain" {
		t.Errorf("no draft: %q", got)
	}
	if got := coldMethod(&speculation{drafter: &mtpDrafter{}}); got != "Mtp" {
		t.Errorf("mtp: %q", got)
	}
	if got := coldMethod(&speculation{drafter: &dflashDrafter{}}); got != "DFlash" {
		t.Errorf("dflash: %q", got)
	}
}

// Generation slots share the runner's tier; scoring caches never get one.
func TestSlotCachesShareTierScoringNever(tt *testing.T) {
	mlxtest.Run(tt, func(t *mlxtest.T) {
		tok := newTestTokenizer(t, []int32{7})
		m := &schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok}}
		r := &Runner{Model: m, Tokenizer: tok, Sampler: sample.New(4096), parallel: 2}
		defer r.Sampler.Free()
		r.cache = newPrefixCache(m.NewCaches())
		defer r.cache.close()
		r.cache.cold = openTier(t, tt.TempDir())
		r.cache.identity, r.cache.method = testIdentity, "Plain"
		s := &batchScheduler{r: r, slots: make([]*batchSlot, 2)}
		req := request{Ctx: context.Background(), Tokens: []int32{1, 2}, Responses: make(chan CompletionResponse, 8), CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 1}}}
		mlx.Scoped(func() { s.admitGeneration(req, 0) })
		slot := s.slots[0]
		defer slot.cache.close()
		for i := 0; i < 20 && slot.busy(); i++ {
			mlx.Scoped(func() { s.step() })
		}
		if slot.cache.cold != r.cache.cold || !bytes.Equal(slot.cache.identity, testIdentity) || slot.cache.method != "Plain" {
			t.Fatalf("slot cache tier %p identity %q method %q", slot.cache.cold, slot.cache.identity, slot.cache.method)
		}
		mlx.Scoped(func() {
			p := r.openEvaluation(slot, &model.PreparedRequest{Tokens: []int32{1, 2}}, nil, func(*mlx.Array) error { return nil })
			p.close()
		})
		defer slot.scoreCache.close()
		if slot.scoreCache == nil || slot.scoreCache.cold != nil {
			t.Fatalf("scoring cache %v has a tier", slot.scoreCache)
		}
	})
}

// SIGTERM (what the server sends on unload) stops Run gracefully: the
// scheduler spills every slot's cache and finishes the shared tier before
// Run returns, so both conversations are on disk for the next load.
func TestRunSpillsOnSIGTERM(tt *testing.T) { runSpillsOnSignal(tt, false) }

// Ctrl-C on a foreground server reaches the runner too (same process group),
// followed by the server's SIGTERM: the SIGINT is ignored so the SIGTERM is
// the first trapped signal and the spill completes.
func TestRunSpillsOnSIGINTThenSIGTERM(tt *testing.T) { runSpillsOnSignal(tt, true) }

func runSpillsOnSignal(tt *testing.T, sigintFirst bool) {
	if runtime.GOOS == "windows" {
		tt.Skip("no SIGTERM")
	}
	dir := tt.TempDir()
	worker := mlxtest.Worker(tt)
	r := &Runner{parallel: 2, Requests: make(chan queuedRequest), mlxThread: worker}
	mlxtest.Run(tt, func(t *mlxtest.T) {
		tok := newTestTokenizer(t, []int32{7})
		m := &schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok}}
		r.Model, r.Tokenizer, r.Sampler = m, tok, sample.New(4096)
		r.cache = newPrefixCache(m.NewCaches())
		tier, err := coldtier.Open(dir, 1<<30)
		if err != nil {
			t.Fatal(err)
		}
		r.cache.cold, r.cache.identity, r.cache.method = tier, testIdentity, "Plain"
	})
	defer func() {
		_ = worker.Do(context.Background(), func() error { r.Sampler.Free(); r.Close(); return nil })
	}()

	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		tt.Fatal(err)
	}
	port := strconv.Itoa(l.Addr().(*net.TCPAddr).Port)
	l.Close()
	done := make(chan error, 1)
	go func() { done <- r.Run(context.Background(), "127.0.0.1", port, http.NotFoundHandler()) }()
	deadline := time.Now().Add(5 * time.Second)
	for {
		c, err := net.Dial("tcp", net.JoinHostPort("127.0.0.1", port))
		if err == nil {
			c.Close()
			break
		}
		if time.Now().After(deadline) {
			tt.Fatal("runner never listened")
		}
		time.Sleep(10 * time.Millisecond)
	}

	// Two conversations streaming on both slots when the signal arrives.
	prompts := [][]int32{{1, 2, 3, 4, 5}, {6, 5, 4, 3, 2}}
	var reqs []request
	for _, tokens := range prompts {
		req := request{Ctx: context.Background(), Tokens: tokens, Responses: make(chan CompletionResponse, 1), CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 1000}}}
		r.Requests <- req
		if resp := <-req.Responses; resp.Error != nil {
			tt.Fatal(resp.Error)
		}
		reqs = append(reqs, req)
	}
	go func() {
		for _, req := range reqs {
			for range req.Responses {
			}
		}
	}()

	p, _ := os.FindProcess(os.Getpid())
	if sigintFirst {
		if err := p.Signal(syscall.SIGINT); err != nil {
			tt.Fatal(err)
		}
		select {
		case err := <-done:
			tt.Fatalf("Run stopped on SIGINT (%v); the server drives shutdown", err)
		case <-time.After(300 * time.Millisecond):
		}
	}
	if err := p.Signal(syscall.SIGTERM); err != nil {
		tt.Fatal(err)
	}
	select {
	case err := <-done:
		if err != nil {
			tt.Fatalf("Run after SIGTERM = %v, want nil", err)
		}
	case <-time.After(10 * time.Second):
		tt.Fatal("Run did not stop on SIGTERM")
	}
	// Finished before Run returned: both slots' entries are already written,
	// so the tier was finished only after the last slot spilled.
	files, _ := filepath.Glob(filepath.Join(dir, "entries", "*.bin"))
	b, err := os.ReadFile(filepath.Join(dir, "index.json"))
	if err != nil {
		tt.Fatal(err)
	}
	var index struct {
		Entries []struct {
			Entry struct{ Tokens []int32 } `json:"entry"`
		} `json:"entries"`
	}
	if err := json.Unmarshal(b, &index); err != nil {
		tt.Fatal(err)
	}
	for _, prompt := range prompts {
		found := false
		for _, e := range index.Entries {
			found = found || len(e.Entry.Tokens) >= len(prompt)-1 && slices.Equal(e.Entry.Tokens[:len(prompt)-1], prompt[:len(prompt)-1])
		}
		if !found {
			tt.Fatalf("no entry for %v after SIGTERM (%d files): %s", prompt, len(files), b)
		}
	}
	if len(files) < len(prompts) {
		tt.Fatalf("%d entry files, want one per slot at least", len(files))
	}
}

// The identity covers the running binary and the loaded MLX library, through
// package-level hooks so the test needs no real binaries.
func TestColdIdentityCoversCode(tt *testing.T) {
	mlxtest.Run(tt, func(t *mlxtest.T) {
		exe, lib := "exe-a", "lib-a"
		prevExe, prevLib := executableIdentity, mlxLibraryIdentity
		executableIdentity = func() (string, error) { return exe, nil }
		mlxLibraryIdentity = func() (string, error) { return lib, nil }
		t.Cleanup(func() { executableIdentity, mlxLibraryIdentity = prevExe, prevLib })
		build := func() [32]byte {
			id, err := newColdIdentity(baseIdentity.Layers, 0, []string{"*cache.KVCache"}, false)
			if err != nil {
				t.Fatal(err)
			}
			if id.Executable != exe || id.MLXLibrary != lib {
				t.Fatalf("identity %+v lacks the code hooks' values", id)
			}
			return id.sum()
		}
		a := build()
		exe = "exe-b"
		b := build()
		lib = "lib-b"
		c := build()
		if a == b || b == c {
			t.Fatal("identity ignores the executable or the MLX library")
		}
		mlxLibraryIdentity = func() (string, error) { return "", errors.New("no library") }
		if _, err := newColdIdentity(baseIdentity.Layers, 0, nil, false); err == nil {
			t.Fatal("an unknown MLX library still gave an identity")
		}
	})
}

func TestFileSumDiffersByContent(t *testing.T) {
	dir := t.TempDir()
	sum := func(name, body string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(body), 0o755); err != nil {
			t.Fatal(err)
		}
		s, err := fileSum(p)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	a, b, a2 := sum("exe-a", "build one"), sum("exe-b", "build two"), sum("exe-c", "build one")
	if a == b || a != a2 {
		t.Fatalf("sums %q %q %q: want content-addressed", a, b, a2)
	}
}

// A rebuilt MLX (the loaded library or a sibling such as libmlx or the
// kernels) changes the library identity.
func TestLibraryIdentityTracksDirectory(t *testing.T) {
	dir := t.TempDir()
	lib, sibling := filepath.Join(dir, "libmlxc.dylib"), filepath.Join(dir, "mlx.metallib")
	write := func(p, body string) {
		if err := os.WriteFile(p, []byte(body), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	write(lib, "wrapper")
	write(sibling, "kernels")
	id := func() string {
		s, err := libraryIdentity(lib)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	first := id()
	if first != id() {
		t.Fatal("identity not stable")
	}
	write(sibling, "kernels, rebuilt")
	second := id()
	write(lib, "wrapper2") // the loaded library is hashed
	third := id()
	if first == second || second == third {
		t.Fatalf("identity %q %q %q ignores a rebuild", first, second, third)
	}
}

// A restored chain evicted again is already on disk: no second write.
func TestRestoredChainNotRespilled(tt *testing.T) {
	dir := tt.TempDir()
	mlxtest.Run(tt, func(t *mlxtest.T) {
		_, first := spilledEnv(t, dir, 0)
		first.Close() // release the lock for a tier that can spill
		tier := openTier(t, dir)
		pc := newTiered(t, tier, 0, cache.NewKVCache())
		if pc.begin(restoreInputs, nil); pc.minCacheOffset() != 7 {
			t.Fatalf("not restored: offset %d", pc.minCacheOffset())
		}
		log := captureLog(t)
		evictAll(pc)
		settle(tier)
		if l := log.String(); strings.Contains(l, "msg=\"cold-tier spill\"") || strings.Contains(l, "cold-tier write") {
			t.Fatalf("restored chain written again: %s", l)
		}
		if !hasEntry(tier, restoreInputs[:7]) {
			t.Fatal("entry lost")
		}
	})
}

// The final node's whole-state layers must sit at its end.
func TestValidateRestoredWholeStateOffsets(tt *testing.T) {
	mlxtest.Run(tt, func(t *mlxtest.T) {
		keys := []trieKey{1, 2, 3, 4, 5, 6, 7}
		cases := []struct {
			name  string
			layer cache.Cache
			meta  map[string]any
			ok    bool
		}{
			{"rotating at end", cache.NewRotatingKVCache(16), map[string]any{"kind": "rotating", "from": 0.0, "to": 7.0, "idx": 7.0}, true},
			{"rotating short", cache.NewRotatingKVCache(16), map[string]any{"kind": "rotating", "from": 0.0, "to": 6.0, "idx": 6.0}, false},
			{"recurrent at end", cache.NewRecurrentCache(1, 1, 1, 1, 1), map[string]any{"kind": "recurrent", "offset": 7.0}, true},
			{"recurrent short", cache.NewRecurrentCache(1, 1, 1, 1, 1), map[string]any{"kind": "recurrent", "offset": 6.0}, false},
			{"recurrent past end", cache.NewRecurrentCache(1, 1, 1, 1, 1), map[string]any{"kind": "recurrent", "offset": 8.0}, false},
		}
		for _, tc := range cases {
			pc := &prefixCache{caches: []cache.Cache{tc.layer}}
			m := pathMeta{Nodes: []pathNodeMeta{{End: 7, Keys: keys, Layers: []map[string]any{tc.meta}}}}
			if err := pc.validateRestored(m, nil, 7); (err == nil) != tc.ok {
				t.Errorf("%s: err %v, want ok=%v", tc.name, err, tc.ok)
			}
			tc.layer.Free()
		}
	})
}

// OLLAMA_KV_DISK_BYTES=0 turns the feature off with one warning instead of
// writing and deleting every spill.
func TestColdTierZeroBudgetIsOff(tt *testing.T) {
	mlxtest.Run(tt, func(t *mlxtest.T) {
		base := tt.TempDir()
		log := captureLog(t)
		if tier := openColdTier(base, baseIdentity.sum(), 0); tier != nil {
			tier.Close()
			t.Fatal("tier opened with a zero budget")
		}
		if n := strings.Count(log.String(), "level=WARN"); n != 1 {
			t.Fatalf("want one warning, got %d: %s", n, log)
		}
		if des, _ := os.ReadDir(base); len(des) != 0 {
			t.Fatalf("zero budget created %d dirs", len(des))
		}
	})
}

// The headline scenario across a restart: a request (prompt plus generated
// tokens) is spilled on unload behind a queue smaller than any one entry,
// and re-sending the same prompt restores from disk to the prompt boundary.
// Prefill alignment requires look-ahead 0, so look-ahead 1 (MTP) runs
// unaligned.
func TestUnloadThenResendRestoresPromptBoundary(tt *testing.T) {
	for _, la := range []int{0, 1} {
		tt.Run([]string{"lookahead0", "lookahead1"}[la], func(tt *testing.T) {
			dir := tt.TempDir()
			mlxtest.Run(tt, func(t *mlxtest.T) {
				prompt := seq(2060)
				tier, err := coldtier.Open(dir, 1<<30)
				if err != nil {
					t.Fatal(err)
				}
				tier.SetQueueLimit(1) // every entry is over half the limit
				pc := newTiered(t, tier, la, cache.NewKVCache(), cache.NewRotatingKVCache(4096))
				pc.alignPrefill = la == 0
				runAligned(pc, prompt, []int32{2061, 2062})
				log := captureLog(t)
				pc.spillOnUnload(time.Now().Add(unloadSpillDeadline))
				tier.Close()
				if l := log.String(); strings.Contains(l, "spill skipped") {
					t.Fatalf("unload skipped a spill: %s", l)
				}
				// Every spill landed (look-ahead 1 has one snapshot node fewer).
				spills := strings.Count(log.String(), `msg="cold-tier spill"`)
				if bins, _ := filepath.Glob(filepath.Join(dir, "entries", "*.bin")); spills < 2 || len(bins) != spills {
					t.Fatalf("%d entries on disk for %d spills: %s", len(bins), spills, log)
				}

				reopened, err := coldtier.Open(dir, 1<<30)
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(reopened.Close)
				fresh := newTiered(t, reopened, la, cache.NewKVCache(), cache.NewRotatingKVCache(4096))
				fresh.alignPrefill = la == 0
				log.Reset()
				s := fresh.begin(prompt, nil)

				// The prompt-boundary snapshot every generation schedules
				// (prefillSnapshotOffsets: 4 tokens before the prompt's end),
				// captured look-ahead tokens earlier. A memory hit can resume
				// deeper, inside the live leaf's edge; an entry is restored
				// whole, and the leaf's runs past the prompt.
				boundary := len(prompt) - 4 - la
				want := len(prompt) - boundary
				if l := log.String(); !strings.Contains(l, "chosen=disk") || fresh.minCacheOffset() != boundary || len(s.remaining) != want {
					t.Fatalf("offset %d, remaining %d; want a disk restore to %d: %s", fresh.minCacheOffset(), len(s.remaining), boundary, l)
				}
			})
		})
	}
}
