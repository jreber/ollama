// Package coldtier is the pure core of the SSD-backed KV cache: entry keys,
// the on-disk entry format and the in-memory index.
package coldtier

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"os"
	"strconv"
)

// EntryKey is the 32-byte identity of one cold entry on disk.
type EntryKey [32]byte

// Hex returns the key as 64 lowercase hex characters.
func (k EntryKey) Hex() string { return hex.EncodeToString(k[:]) }

// ParseKey parses exactly 64 characters of [0-9a-f].
func ParseKey(s string) (EntryKey, bool) {
	var k EntryKey
	if len(s) != 64 {
		return k, false
	}
	for i := 0; i < len(s); i++ {
		if c := s[i]; !(c >= '0' && c <= '9' || c >= 'a' && c <= 'f') {
			return k, false
		}
	}
	if _, err := hex.Decode(k[:], []byte(s)); err != nil {
		return EntryKey{}, false
	}
	return k, true
}

// EntryKeyFor hashes each input prefixed by its byte length (uint64 LE), in
// order: identity, token bytes (int32 LE), conditioning, method, position.
func EntryKeyFor(identity []byte, tokens []int32, conditioning []byte, method string, position int) EntryKey {
	h := sha256.New()
	put := func(b []byte) {
		var n [8]byte
		binary.LittleEndian.PutUint64(n[:], uint64(len(b)))
		h.Write(n[:])
		h.Write(b)
	}
	tb := make([]byte, 0, 4*len(tokens))
	for _, t := range tokens {
		tb = binary.LittleEndian.AppendUint32(tb, uint32(t))
	}
	put(identity)
	put(tb)
	put(conditioning)
	put([]byte(method))
	put(binary.LittleEndian.AppendUint64(nil, uint64(position)))
	var k EntryKey
	copy(k[:], h.Sum(nil))
	return k
}

func envFloat(name string, def float64) float64 {
	if v, err := strconv.ParseFloat(os.Getenv(name), 64); err == nil && v > 0 {
		return v
	}
	return def
}

// RestoreWorthwhile reports whether reading bytes from disk beats prefilling
// position tokens. Thresholds come from OLLAMA_KV_DISK_GBPS (default 3) and
// OLLAMA_KV_PREFILL_MS_PER_TOKEN (default 1.5), read at call time.
func RestoreWorthwhile(bytes int64, position int) bool {
	gbps := envFloat("OLLAMA_KV_DISK_GBPS", 3)
	ms := envFloat("OLLAMA_KV_PREFILL_MS_PER_TOKEN", 1.5)
	return float64(bytes)/(gbps*1e9) < float64(position)*ms/1000
}

// PreferDisk reports whether to restore a disk entry diskDepth tokens deep
// instead of the memory hit memDepth deep.
func PreferDisk(memDepth, diskDepth int, bytes int64) bool {
	return diskDepth > memDepth && RestoreWorthwhile(bytes, diskDepth-memDepth)
}
