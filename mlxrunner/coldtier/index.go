package coldtier

import (
	"encoding/json"
	"errors"
	"slices"
)

type indexEntry struct {
	Tokens  []int32 `json:"tokens"`
	Bytes   int64   `json:"bytes"`
	LastUse uint64  `json:"last_use"`
	// Method is empty for rows with no recorded method; they match any.
	Method string `json:"method,omitempty"`
}

// Index is the in-memory picture of the cold tier. Not safe for concurrent use.
type Index struct {
	entries map[EntryKey]*indexEntry
	clock   uint64
	pending map[EntryKey]bool
}

func NewIndex() *Index {
	return &Index{entries: map[EntryKey]*indexEntry{}, pending: map[EntryKey]bool{}}
}

// Insert records the key; its last use takes the next clock tick.
func (x *Index) Insert(key EntryKey, tokens []int32, bytes int64) {
	x.clock++
	x.entries[key] = &indexEntry{Tokens: slices.Clone(tokens), Bytes: bytes, LastUse: x.clock}
}

func (x *Index) SetMethod(key EntryKey, method string) {
	if e := x.entries[key]; e != nil {
		e.Method = method
	}
}

// SetBytes sets the key's size, reporting whether it changed.
func (x *Index) SetBytes(key EntryKey, bytes int64) bool {
	e := x.entries[key]
	if e == nil || e.Bytes == bytes {
		return false
	}
	e.Bytes = bytes
	return true
}

func (x *Index) MarkPending(key EntryKey)    { x.pending[key] = true }
func (x *Index) ClearPending(key EntryKey)   { delete(x.pending, key) }
func (x *Index) IsPending(key EntryKey) bool { return x.pending[key] }

// Touch bumps the key's last use; false if absent.
func (x *Index) Touch(key EntryKey) bool {
	e := x.entries[key]
	if e == nil {
		return false
	}
	x.clock++
	e.LastUse = x.clock
	return true
}

// Remove forgets the key, reporting whether it was indexed.
func (x *Index) Remove(key EntryKey) bool {
	delete(x.pending, key)
	_, ok := x.entries[key]
	delete(x.entries, key)
	return ok
}

func (x *Index) TotalBytes() int64 {
	var n int64
	for _, e := range x.entries {
		n += e.Bytes
	}
	return n
}

// Victims names keys to evict, least recently used first, until the rest fit
// the budget. A zero budget names every key.
func (x *Index) Victims(budget int64) []EntryKey {
	keys := x.Keys()
	slices.SortFunc(keys, func(a, b EntryKey) int {
		return int(max(-1, min(1, int64(x.entries[a].LastUse)-int64(x.entries[b].LastUse))))
	})
	total := x.TotalBytes()
	var out []EntryKey
	for _, k := range keys {
		if total <= budget {
			break
		}
		total -= x.entries[k].Bytes
		out = append(out, k)
	}
	return out
}

// LookupDeepest finds the entry whose tokens are the longest non-empty prefix
// of the query, shorter than bound, not pending, with a matching method (an
// entry with no recorded method matches any; so does an empty method). Ties
// go to the larger last use.
func (x *Index) LookupDeepest(tokens []int32, bound int, method string) (key EntryKey, depth int, bytes int64, ok bool) {
	var best *indexEntry
	for k, e := range x.entries {
		n := len(e.Tokens)
		if n == 0 || n >= bound || x.pending[k] || n > len(tokens) || !slices.Equal(tokens[:n], e.Tokens) ||
			(method != "" && e.Method != "" && method != e.Method) {
			continue
		}
		if best == nil || n > len(best.Tokens) || n == len(best.Tokens) && e.LastUse > best.LastUse {
			best, key = e, k
		}
	}
	if best == nil {
		return EntryKey{}, 0, 0, false
	}
	return key, len(best.Tokens), best.Bytes, true
}

func (x *Index) Keys() []EntryKey {
	keys := make([]EntryKey, 0, len(x.entries))
	for k := range x.entries {
		keys = append(keys, k)
	}
	return keys
}

type indexRow struct {
	Key   string     `json:"key"`
	Entry indexEntry `json:"entry"`
}

type indexSnapshot struct {
	Clock   uint64     `json:"clock"`
	Entries []indexRow `json:"entries"`
}

func (x *Index) ToJSON() string {
	s := indexSnapshot{Clock: x.clock, Entries: []indexRow{}}
	for k, e := range x.entries {
		s.Entries = append(s.Entries, indexRow{k.Hex(), *e})
	}
	b, _ := json.Marshal(s)
	return string(b)
}

// FromJSON reverses ToJSON. The input comes from disk: a key that is not 64
// lowercase hex, a duplicate key or a negative size is an error, and the
// clock is raised to at least every row's last use.
func FromJSON(s string) (*Index, error) {
	var snap indexSnapshot
	if err := json.Unmarshal([]byte(s), &snap); err != nil {
		return nil, err
	}
	x := NewIndex()
	x.clock = snap.Clock
	for _, r := range snap.Entries {
		k, ok := ParseKey(r.Key)
		if !ok {
			return nil, errors.New("bad key hex in index JSON")
		}
		if _, dup := x.entries[k]; dup {
			return nil, errors.New("duplicate key in index JSON")
		}
		if r.Entry.Bytes < 0 {
			return nil, errors.New("negative bytes in index JSON")
		}
		e := r.Entry
		x.entries[k] = &e
		x.clock = max(x.clock, e.LastUse)
	}
	return x, nil
}
