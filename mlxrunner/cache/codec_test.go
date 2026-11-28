package cache

import (
	"bytes"
	"encoding/json"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
)

// codecRoundTrip encodes s, passes meta through JSON as the cold tier will,
// and decodes it.
func codecRoundTrip(t *mlxtest.T, s Snapshot) Snapshot {
	t.Helper()
	regions, meta, ok := EncodeSnapshot(s)
	if !ok {
		t.Fatal("EncodeSnapshot: unsupported")
	}
	b, err := json.Marshal(meta)
	if err != nil {
		t.Fatal(err)
	}
	meta = nil
	if err := json.Unmarshal(b, &meta); err != nil {
		t.Fatal(err)
	}
	out, err := DecodeSnapshot(regions, meta)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func stateBytes(c Cache) [][]byte {
	var out [][]byte
	for _, a := range c.State() {
		out = append(out, a.Bytes())
	}
	return out
}

func assertSameState(t *mlxtest.T, got, want Cache) {
	t.Helper()
	if got.Offset() != want.Offset() {
		t.Fatalf("offset = %d, want %d", got.Offset(), want.Offset())
	}
	g, w := stateBytes(got), stateBytes(want)
	if !slices.EqualFunc(g, w, bytes.Equal) {
		t.Fatal("restored state bytes differ")
	}
}

// fillDistinct is fillTagged with values distinct from keys: keys carry the
// tag p+1 (so windowTags still reads positions) and values carry -(p+1).
func fillDistinct(c Attention, n int) {
	for p := range n {
		k, v := distinctKV(p+1, 1, 4, 8)
		c.Update(newKVBatch(p, 1), k, v)
	}
}

func TestCodecRoundTripKV(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		c := NewKVCache()
		defer c.Free()
		fillDistinct(c, 10)
		snap := c.Snapshot(0)
		defer snap.Close()

		dec := codecRoundTrip(t, snap)
		defer dec.Close()
		fresh := NewKVCache()
		defer fresh.Free()
		if !fresh.Restore(dec, 10) {
			t.Fatal("restore failed")
		}
		assertSameState(t, fresh, c)

		// Swapped keys/values must not restore the same state.
		regions, meta, _ := EncodeSnapshot(snap)
		regions[0].Name, regions[1].Name = regions[1].Name, regions[0].Name
		swapped, err := DecodeSnapshot(regions, meta)
		if err != nil {
			t.Fatal(err)
		}
		defer swapped.Close()
		other := NewKVCache()
		defer other.Free()
		if !other.Restore(swapped, 10) {
			t.Fatal("restore failed")
		}
		if slices.EqualFunc(stateBytes(other), stateBytes(c), bytes.Equal) {
			t.Fatal("swapped keys/values restored identical state")
		}
	})
}

func TestCodecRoundTripRotating(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const window = 4
		for _, c := range []*RotatingKVCache{NewRotatingKVCache(window), NewOrderedWindowKVCache(window)} {
			fillDistinct(c, 10) // wraps the ring
			snap := c.Snapshot(0)

			dec := codecRoundTrip(t, snap)
			fresh := NewRotatingKVCache(window)
			fresh.ordered = c.ordered
			if !fresh.Restore(dec, 10) {
				t.Fatal("restore failed")
			}
			assertSameState(t, fresh, c)
			if got, want := windowTags(t, fresh), wantWindowTags(10, window); !slices.Equal(got, want) {
				t.Fatalf("window = %v, want %v", got, want)
			}
			snap.Close()
			dec.Close()
			fresh.Free()
			c.Free()
		}
	})
}

// The trie snapshots a rotating cache at a node's start offset, so an interior
// node's snapshot holds a window wider than its [from, to) edge.
func TestCodecRoundTripRotatingInteriorNode(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		c := NewRotatingKVCache(16)
		defer c.Free()
		fillDistinct(c, 7)
		snap := c.Snapshot(3) // edge [3, 7), window of 7 rows
		defer snap.Close()

		dec := codecRoundTrip(t, snap)
		defer dec.Close()
		fresh := NewRotatingKVCache(16)
		defer fresh.Free()
		if !fresh.Restore(dec, 7) {
			t.Fatal("restore failed")
		}
		assertSameState(t, fresh, c)
	})
}

func TestCodecRoundTripRecurrent(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		c := NewRecurrentCache(3, 12, 4, 8, 8)
		defer c.Free()
		b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, 7), SeqQueryLens: []int32{7}}
		c.Get(b, mlx.DTypeBFloat16)
		var next []*mlx.Array
		for i, a := range c.State() {
			vals := make([]float32, a.Size())
			for j := range vals {
				vals[j] = float32(i*1000 + j)
			}
			next = append(next, mlx.FromValues(vals, a.Dims()...).AsType(a.DType()))
		}
		c.Put(b, next[:1], next[1:])
		snap := c.Snapshot(0)
		defer snap.Close()

		dec := codecRoundTrip(t, snap)
		defer dec.Close()
		fresh := NewRecurrentCache(3, 12, 4, 8, 8)
		defer fresh.Free()
		if !fresh.Restore(dec, 7) {
			t.Fatal("restore failed")
		}
		assertSameState(t, fresh, c)
	})
}

// A lazy snapshot (still indexing the live buffer) encodes to the same bytes
// as an already materialized one.
// assertStillLazy checks that encoding left a lazy snapshot lazy.
func assertStillLazy(t *mlxtest.T, keys *mlx.Array, issued bool, size int) {
	t.Helper()
	if keys != nil || !issued || size != 0 {
		t.Fatalf("encoding materialized a lazy snapshot: owned=%v issued=%v size=%d", keys != nil, issued, size)
	}
}

func TestCodecLazySnapshotMatchesMaterialized(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		kv := NewKVCache()
		defer kv.Free()
		fillTagged(kv, 6)
		lazy, owned := kv.Snapshot(2).(*kvSnapshot), kv.Snapshot(2).(*kvSnapshot)
		defer lazy.Close()
		defer owned.Close()
		owned.copyOut()
		if lazy.keys != nil || owned.keys == nil {
			t.Fatal("setup: want one lazy and one materialized snapshot")
		}
		assertSameRegions(t, lazy, owned)
		assertStillLazy(t, lazy.keys, lazy.cache != nil, lazy.Size())

		// A batched concat write captures a lazy rotating snapshot.
		rot := NewRotatingKVCache(8)
		defer rot.Free()
		rot.PrepareSnapshots([]int{5})
		k, v := taggedKV(0, 6)
		rot.Update(newKVBatch(0, 6), k, v)
		rlazy := rot.TakeSnapshots()[0].(*rotatingSnapshot)
		defer rlazy.Close()
		if rlazy.keys != nil {
			t.Fatal("setup: want a lazy rotating snapshot")
		}
		rowned := &rotatingSnapshot{
			fromOffset: rlazy.fromOffset, toOffset: rlazy.toOffset, idx: rlazy.idx,
			cache: rot, sliceStart: rlazy.sliceStart, sliceEnd: rlazy.sliceEnd,
		}
		rot.lazySnapshots = append(rot.lazySnapshots, rowned)
		defer rowned.Close()
		rowned.copyOut()
		assertSameRegions(t, rlazy, rowned)
		assertStillLazy(t, rlazy.keys, rlazy.cache != nil, rlazy.Size())

		fresh := NewRotatingKVCache(8)
		defer fresh.Free()
		dec := codecRoundTrip(t, rlazy)
		defer dec.Close()
		if !fresh.Restore(dec, 5) {
			t.Fatal("restore failed")
		}
		if got, want := windowTags(t, fresh), []int{0, 1, 2, 3, 4}; !slices.Equal(got, want) {
			t.Fatalf("window = %v, want %v", got, want)
		}
	})
}

func assertSameRegions(t *mlxtest.T, a, b Snapshot) {
	t.Helper()
	ra, ma, oka := EncodeSnapshot(a)
	rb, mb, okb := EncodeSnapshot(b)
	if !oka || !okb {
		t.Fatal("EncodeSnapshot: unsupported")
	}
	ja, _ := json.Marshal(ma)
	jb, _ := json.Marshal(mb)
	if !bytes.Equal(ja, jb) {
		t.Fatalf("meta differs: %s vs %s", ja, jb)
	}
	if !slices.EqualFunc(ra, rb, func(x, y Region) bool { return x.Name == y.Name && bytes.Equal(x.Bytes, y.Bytes) }) {
		t.Fatal("regions differ")
	}
}

func TestCodecHiddenNotSpillable(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		c := NewHiddenCache()
		defer c.Free()
		c.Append(mlx.FromValues([]float32{1, 2, 3, 4}, 1, 4, 1))
		snap := c.Snapshot(0)
		defer snap.Close()
		if _, _, ok := EncodeSnapshot(snap); ok {
			t.Fatal("hidden snapshot should be unsupported")
		}
		if _, _, ok := EncodeSnapshot(nil); ok {
			t.Fatal("nil snapshot should be unsupported")
		}
	})
}

// Corrupt input must return an error, never panic.
func TestCodecDecodeRejectsBadInput(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		kv := NewKVCache()
		defer kv.Free()
		fillDistinct(kv, 10)
		kvSnap := kv.Snapshot(0)
		defer kvSnap.Close()
		rot := NewRotatingKVCache(4)
		defer rot.Free()
		fillDistinct(rot, 10)
		rotSnap := rot.Snapshot(0)
		defer rotSnap.Close()
		rec := NewRecurrentCache(3, 12, 4, 8, 8)
		defer rec.Free()
		rec.Get(&batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, 1)}, mlx.DTypeFloat16)
		recSnap := rec.Snapshot(0)
		defer recSnap.Close()

		cases := []struct {
			name   string
			snap   Snapshot
			mutate func(r []Region, m map[string]any) []Region
		}{
			{"short region", kvSnap, func(r []Region, m map[string]any) []Region {
				r[0].Bytes = r[0].Bytes[:len(r[0].Bytes)-1]
				return r
			}},
			{"missing region", kvSnap, func(r []Region, m map[string]any) []Region { return r[:1] }},
			{"wrong dtype", kvSnap, func(r []Region, m map[string]any) []Region { m["keys.dtype"] = "F99"; return r }},
			{"numeric dtype", kvSnap, func(r []Region, m map[string]any) []Region { m["keys.dtype"] = 3; return r }},
			{"missing key", kvSnap, func(r []Region, m map[string]any) []Region { delete(m, "to"); return r }},
			{"missing shape", kvSnap, func(r []Region, m map[string]any) []Region { delete(m, "values.shape"); return r }},
			{"wrong type", kvSnap, func(r []Region, m map[string]any) []Region { m["from"] = "zero"; return r }},
			{"wrong shape type", kvSnap, func(r []Region, m map[string]any) []Region { m["keys.shape"] = "1x4"; return r }},
			{"unknown kind", kvSnap, func(r []Region, m map[string]any) []Region { m["kind"] = "paged"; return r }},
			{"no kind", kvSnap, func(r []Region, m map[string]any) []Region { delete(m, "kind"); return r }},
			{"negative dims", kvSnap, func(r []Region, m map[string]any) []Region {
				m["keys.shape"] = []int{-1, -4, 10, 8}
				return r
			}},
			{"overflowing dims", kvSnap, func(r []Region, m map[string]any) []Region {
				m["keys.shape"] = []int{1 << 40, 1 << 40, 1 << 40, 8}
				return r
			}},
			{"empty shape", kvSnap, func(r []Region, m map[string]any) []Region { m["keys.shape"] = []int{}; return r }},
			{"to < from", kvSnap, func(r []Region, m map[string]any) []Region { m["from"], m["to"] = 10, 0; return r }},
			{"negative from", kvSnap, func(r []Region, m map[string]any) []Region { m["from"], m["to"] = -1, 9; return r }},
			{"rows != to-from", kvSnap, func(r []Region, m map[string]any) []Region { m["to"] = 9; return r }},
			{"mismatched shapes", kvSnap, func(r []Region, m map[string]any) []Region {
				m["values.shape"] = []int{1, 2, 20, 8} // same byte count
				return r
			}},
			{"rank 3", kvSnap, func(r []Region, m map[string]any) []Region {
				m["keys.shape"], m["values.shape"] = []int{4, 10, 8}, []int{4, 10, 8}
				return r
			}},
			{"mismatched dtypes", kvSnap, func(r []Region, m map[string]any) []Region {
				m["values.dtype"], m["values.shape"] = "BF16", []int{1, 4, 10, 16}
				return r
			}},
			{"idx out of range", rotSnap, func(r []Region, m map[string]any) []Region { m["idx"] = 5; return r }},
			{"negative idx", rotSnap, func(r []Region, m map[string]any) []Region { m["idx"] = -1; return r }},
			{"window > offset", rotSnap, func(r []Region, m map[string]any) []Region { m["from"], m["to"] = 0, 3; return r }},
			{"negative offset", recSnap, func(r []Region, m map[string]any) []Region { m["offset"] = -1; return r }},
		}
		for _, tc := range cases {
			regions, meta, ok := EncodeSnapshot(tc.snap)
			if !ok {
				t.Fatalf("%s: setup encode failed", tc.name)
			}
			regions = tc.mutate(slices.Clone(regions), meta)
			s, err := DecodeSnapshot(regions, meta)
			if err == nil {
				s.Close()
				t.Errorf("%s: decode succeeded", tc.name)
				continue
			}
			t.Logf("%s: %v", tc.name, err)
		}
	})
}
