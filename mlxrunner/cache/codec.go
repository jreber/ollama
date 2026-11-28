// Snapshot codec for the SSD cold tier.
//
// Cache kinds built by inkling2_loop (Inkling2LoopForConditionalGeneration) and
// the other drafters wired into the runner:
//   - inkling2 target, full-attention layer visits: *KVCache (spillable)
//   - inkling2 target, windowed-attention visits: *RotatingKVCache, ordered (spillable)
//   - inkling2 target, 4 conv states per visit: *RecurrentCache (spillable)
//   - inkling2 draft, global layers: *KVCache (spillable)
//   - inkling2 draft, local layers + proposal head: *RotatingKVCache (spillable)
//   - dflash draft (model/dflash): *KVCache / *RotatingKVCache (spillable)
//   - score/evaluation path only: *HiddenCache (unsupported, ok == false)
//
// Whether a draft's look-ahead entries may spill is the prefix cache's call;
// this codec only sees one snapshot at a time.

package cache

import (
	"encoding/json"
	"fmt"
	"slices"

	"github.com/ollama/ollama/mlx"
)

// Region is one named byte range of an encoded snapshot.
type Region struct {
	Name  string
	Bytes []byte
}

// EncodeSnapshot copies s out to host memory without changing it: a lazy
// snapshot stays lazy (Size and materialize hook untouched), its range read
// from the issuing cache's live buffer. That read is valid because the cache
// copies a lazy snapshot out before any write overwrites or frees its slots,
// so while s is lazy those slots still hold its range. ok is false for
// snapshots that cannot spill (hidden-state, unknown kinds, nil, zero-size
// state, which FromBytes cannot rebuild); the caller skips the whole entry.
func EncodeSnapshot(s Snapshot) (regions []Region, meta map[string]any, ok bool) {
	mlx.Scoped(func() {
		var arrays []*mlx.Array
		switch s := s.(type) {
		case *kvSnapshot:
			meta = map[string]any{"kind": "kv", "from": s.fromOffset, "to": s.toOffset}
			regions = []Region{{Name: "keys"}, {Name: "values"}}
			arrays = []*mlx.Array{s.keys, s.values}
			if s.keys == nil && s.cache != nil {
				arrays = liveRange(s.cache.keys, s.cache.values, s.fromOffset, s.toOffset)
			}
		case *rotatingSnapshot:
			meta = map[string]any{"kind": "rotating", "from": s.fromOffset, "to": s.toOffset, "idx": s.idx}
			regions = []Region{{Name: "keys"}, {Name: "values"}}
			arrays = []*mlx.Array{s.keys, s.values}
			if s.keys == nil && s.cache != nil {
				arrays = liveRange(s.cache.keys, s.cache.values, s.sliceStart, s.sliceEnd)
			}
		case *recurrentSnapshot:
			meta = map[string]any{"kind": "recurrent", "offset": s.offset}
			regions = []Region{{Name: "conv"}, {Name: "delta"}}
			arrays = []*mlx.Array{s.convState, s.deltaState}
		default:
			return
		}
		for i, a := range arrays {
			if a == nil || a.Size() == 0 {
				return
			}
			regions[i].Bytes = a.Bytes()
			meta[regions[i].Name+".dtype"] = a.DType().String()
			meta[regions[i].Name+".shape"] = a.Dims()
		}
		ok = true
	})
	if !ok {
		return nil, nil, false
	}
	return regions, meta, true
}

// liveRange views slots [from, to) of a live keys/values buffer pair, the
// same slice copyOut takes. The views die with the caller's scope.
func liveRange(keys, values *mlx.Array, from, to int) []*mlx.Array {
	if keys == nil || values == nil {
		return []*mlx.Array{nil, nil}
	}
	return []*mlx.Array{
		keys.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(from, to), mlx.Slice()),
		values.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(from, to), mlx.Slice()),
	}
}

// DecodeSnapshot rebuilds a snapshot from EncodeSnapshot's output. meta may
// have passed through JSON (numbers as float64, slices as []any).
func DecodeSnapshot(regions []Region, meta map[string]any) (Snapshot, error) {
	// Round-tripping through JSON normalizes both in-memory and decoded meta.
	b, err := json.Marshal(meta)
	if err != nil {
		return nil, fmt.Errorf("snapshot meta: %w", err)
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(b, &raw); err != nil {
		return nil, fmt.Errorf("snapshot meta: %w", err)
	}
	field := func(key string, v any) error {
		r, ok := raw[key]
		if !ok {
			return fmt.Errorf("snapshot meta: missing %q", key)
		}
		if err := json.Unmarshal(r, v); err != nil {
			return fmt.Errorf("snapshot meta %q: %w", key, err)
		}
		return nil
	}

	byName := make(map[string][]byte, len(regions))
	for _, r := range regions {
		byName[r.Name] = r.Bytes
	}
	scope := mlx.NewScope()
	array := func(name string) (*mlx.Array, error) {
		var shape []int
		dtype := mlx.DType(-1)
		if err := field(name+".shape", &shape); err != nil {
			return nil, err
		}
		if err := field(name+".dtype", &dtype); err != nil {
			return nil, err
		}
		if dtype < 0 {
			return nil, fmt.Errorf("snapshot region %q: unknown dtype", name)
		}
		data := byName[name]
		want := dtype.Size()
		for _, d := range shape {
			// Bounding by len(data) also rules out overflow.
			if d <= 0 || want > len(data)/d {
				want = -1
				break
			}
			want *= d
		}
		if len(shape) == 0 || want <= 0 || len(data) != want {
			return nil, fmt.Errorf("snapshot region %q: %d bytes do not fit %v %v", name, len(data), dtype, shape)
		}
		var a *mlx.Array
		mlx.Scoped(func() {
			a = mlx.FromBytes(data, shape, dtype)
			scope.Attach(a)
		})
		return a, nil
	}
	pair := func(a, b string) (x, y *mlx.Array, err error) {
		if x, err = array(a); err != nil {
			return
		}
		y, err = array(b)
		return
	}
	// kvPair decodes [B, H, L, D] keys and values of equal shape covering
	// the offset range [from, to) and returns L.
	kvPair := func(from, to int) (k, v *mlx.Array, seq int, err error) {
		if from < 0 || to < from {
			return nil, nil, 0, fmt.Errorf("snapshot meta: bad range [%d, %d)", from, to)
		}
		if k, v, err = pair("keys", "values"); err != nil {
			return nil, nil, 0, err
		}
		if k.NumDims() != 4 || !slices.Equal(k.Dims(), v.Dims()) || k.DType() != v.DType() {
			return nil, nil, 0, fmt.Errorf("snapshot: keys %v %v and values %v %v disagree or are not rank 4", k.DType(), k.Dims(), v.DType(), v.Dims())
		}
		return k, v, k.Dim(2), nil
	}

	var kind string
	if err := field("kind", &kind); err != nil {
		return nil, err
	}
	var s Snapshot
	switch kind {
	case "kv":
		snap := &kvSnapshot{scope: scope}
		err = firstErr(field("from", &snap.fromOffset), field("to", &snap.toOffset))
		if err == nil {
			var seq int
			snap.keys, snap.values, seq, err = kvPair(snap.fromOffset, snap.toOffset)
			if err == nil && seq != snap.toOffset-snap.fromOffset {
				err = fmt.Errorf("snapshot: %d key rows for range [%d, %d)", seq, snap.fromOffset, snap.toOffset)
			}
		}
		s = snap
	case "rotating":
		snap := &rotatingSnapshot{scope: scope}
		err = firstErr(field("from", &snap.fromOffset), field("to", &snap.toOffset), field("idx", &snap.idx))
		if err == nil {
			// The snapshot holds the whole window, not just [from, to): the trie
			// takes it at a node's start offset (pageOut, prefill captures), so
			// an interior node's window reaches back before from. It can hold
			// at most to rows, one per token seen; idx is a slot in it.
			var seq int
			snap.keys, snap.values, seq, err = kvPair(snap.fromOffset, snap.toOffset)
			if err == nil && (seq > snap.toOffset || snap.idx < 0 || snap.idx > seq) {
				err = fmt.Errorf("snapshot: window of %d rows, idx %d, range [%d, %d)", seq, snap.idx, snap.fromOffset, snap.toOffset)
			}
		}
		s = snap
	case "recurrent":
		// Decoded arrays own their storage, so mayShareBacking stays false.
		snap := &recurrentSnapshot{scope: scope}
		err = field("offset", &snap.offset)
		if err == nil && snap.offset < 0 {
			err = fmt.Errorf("snapshot meta: negative offset %d", snap.offset)
		}
		if err == nil {
			snap.convState, snap.deltaState, err = pair("conv", "delta")
		}
		s = snap
	default:
		err = fmt.Errorf("snapshot meta: unknown kind %q", kind)
	}
	if err != nil {
		scope.Close()
		return nil, err
	}
	return s, nil
}

func firstErr(errs ...error) error {
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	return nil
}
