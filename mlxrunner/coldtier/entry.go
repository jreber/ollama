package coldtier

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/ollama/ollama/mlxrunner/cache"
)

const (
	magic         = "OLLCOLD1"
	formatVersion = 1
	headerLen     = 24
)

// SpillPayload is everything one cold entry file carries.
type SpillPayload struct {
	Key      EntryKey
	Tokens   []int32
	Position int
	MetaJSON string
	Regions  []cache.Region
}

type tableRegion struct {
	Name   string `json:"name"`
	Offset uint64 `json:"offset"`
	Len    uint64 `json:"len"`
	SHA256 string `json:"sha256"`
}

type table struct {
	Key      string        `json:"key"`
	Tokens   []int32       `json:"tokens"`
	Position int           `json:"position"`
	Meta     string        `json:"meta"`
	Regions  []tableRegion `json:"regions"`
}

func headerCheck(tbl []byte) uint32 {
	d := sha256.Sum256(tbl)
	return binary.LittleEndian.Uint32(d[:4])
}

// newTable is p's table given each region's hex sha256.
func newTable(p SpillPayload, sums []string) table {
	t := table{Key: p.Key.Hex(), Tokens: p.Tokens, Position: p.Position, Meta: p.MetaJSON, Regions: make([]tableRegion, 0, len(p.Regions))}
	if t.Tokens == nil {
		t.Tokens = []int32{}
	}
	var off uint64
	for i, r := range p.Regions {
		t.Regions = append(t.Regions, tableRegion{r.Name, off, uint64(len(r.Bytes)), sums[i]})
		off += uint64(len(r.Bytes))
	}
	return t
}

// regionsLen is the total size of p's region blobs.
func regionsLen(p SpillPayload) int64 {
	var n int64
	for _, r := range p.Regions {
		n += int64(len(r.Bytes))
	}
	return n
}

// EntrySize is p's encoded size, computed without hashing its blobs: every
// region's hex sha256 is 64 characters.
func EntrySize(p SpillPayload) int64 {
	sums := make([]string, len(p.Regions))
	for i := range sums {
		sums[i] = strings.Repeat("0", 64)
	}
	tb, _ := json.Marshal(newTable(p, sums)) // strings, ints and slices only: cannot fail
	return headerLen + int64(len(tb)) + regionsLen(p)
}

// beforeEncode runs wherever an entry is encoded (on the tier's writer
// goroutine for spills); tests use it to stall the writer or detect where
// encoding happens.
var beforeEncode = func(EntryKey) {}

// writeEntry streams EncodeEntry's layout to w, hashing each blob and then
// writing it straight from p without copying it. It returns the bytes written.
func writeEntry(w io.Writer, p SpillPayload) (int64, error) {
	beforeEncode(p.Key)
	sums := make([]string, len(p.Regions))
	for i, r := range p.Regions {
		d := sha256.Sum256(r.Bytes)
		sums[i] = hex.EncodeToString(d[:])
	}
	tb, _ := json.Marshal(newTable(p, sums)) // strings, ints and slices only: cannot fail
	fixed := make([]byte, 0, headerLen)
	fixed = append(fixed, magic...)
	fixed = binary.LittleEndian.AppendUint32(fixed, formatVersion)
	fixed = binary.LittleEndian.AppendUint32(fixed, headerCheck(tb))
	fixed = binary.LittleEndian.AppendUint64(fixed, uint64(len(tb)))
	var n int64
	write := func(b []byte) error {
		m, err := w.Write(b)
		n += int64(m)
		return err
	}
	if err := errors.Join(write(fixed), write(tb)); err != nil {
		return n, err
	}
	for _, r := range p.Regions {
		if err := write(r.Bytes); err != nil {
			return n, err
		}
	}
	return n, nil
}

// EncodeEntry lays out: magic, u32 version, u32 header check (first 4 bytes
// of sha256 of the table), u64 table length, JSON table, region blobs back to
// back. All integers little-endian.
func EncodeEntry(p SpillPayload) []byte {
	b := bytes.NewBuffer(make([]byte, 0, EntrySize(p)))
	_, _ = writeEntry(b, p) // a bytes.Buffer write cannot fail
	return b.Bytes()
}

// Header is an entry's table without its blobs: what Peek returns.
type Header struct {
	Key      EntryKey
	Tokens   []int32
	Position int
	MetaJSON string
	Regions  []RegionInfo // in file order
}

// RegionInfo names one region and its byte length.
type RegionInfo struct {
	Name string
	Len  int64
}

// parseFixed checks the fixed 24-byte header of a size-byte entry and returns
// the header check and the table length.
func parseFixed(b []byte, size uint64) (check uint32, tlen uint64, err error) {
	if len(b) < headerLen || size < headerLen {
		return 0, 0, errors.New("input under 24 bytes")
	}
	if string(b[:8]) != magic {
		return 0, 0, errors.New("wrong magic")
	}
	if binary.LittleEndian.Uint32(b[8:]) != formatVersion {
		return 0, 0, errors.New("wrong version")
	}
	tlen = binary.LittleEndian.Uint64(b[16:])
	if tlen > size-headerLen {
		return 0, 0, errors.New("table length past end of input")
	}
	return binary.LittleEndian.Uint32(b[12:]), tlen, nil
}

// parseTable verifies and decodes the table of an entry whose blobs span
// blobLen bytes: regions must lie back to back, in order, and fill them.
func parseTable(tb []byte, check uint32, blobLen uint64) (table, EntryKey, error) {
	var t table
	if headerCheck(tb) != check {
		return t, EntryKey{}, errors.New("bad header check")
	}
	if err := json.Unmarshal(tb, &t); err != nil {
		return t, EntryKey{}, fmt.Errorf("bad table JSON: %w", err)
	}
	key, ok := ParseKey(t.Key)
	if !ok {
		return t, EntryKey{}, errors.New("bad key hex in table")
	}
	var next uint64
	names := make(map[string]bool, len(t.Regions))
	for _, r := range t.Regions {
		if names[r.Name] {
			return t, EntryKey{}, fmt.Errorf("duplicate region %q", r.Name)
		}
		names[r.Name] = true
		if r.Offset != next || r.Len > blobLen || r.Offset > blobLen-r.Len {
			return t, EntryKey{}, errors.New("region out of bounds")
		}
		next = r.Offset + r.Len
	}
	if next != blobLen {
		return t, EntryKey{}, errors.New("trailing bytes after the last region")
	}
	return t, key, nil
}

// DecodeEntry verifies and decodes an entry file. Malformed input returns an
// error; it never panics. The regions' Bytes alias b: the caller hands b
// over and must not reuse it.
func DecodeEntry(b []byte) (SpillPayload, error) {
	var zero SpillPayload
	check, tlen, err := parseFixed(b, uint64(len(b)))
	if err != nil {
		return zero, err
	}
	blobStart := headerLen + int(tlen)
	blobs := b[blobStart:]
	t, key, err := parseTable(b[headerLen:blobStart], check, uint64(len(blobs)))
	if err != nil {
		return zero, err
	}
	regions := make([]cache.Region, 0, len(t.Regions))
	for _, r := range t.Regions {
		blob := blobs[r.Offset : r.Offset+r.Len]
		d := sha256.Sum256(blob)
		if hex.EncodeToString(d[:]) != r.SHA256 {
			return zero, fmt.Errorf("region %q sha256 mismatch", r.Name)
		}
		regions = append(regions, cache.Region{Name: r.Name, Bytes: blob})
	}
	return SpillPayload{Key: key, Tokens: t.Tokens, Position: t.Position, MetaJSON: t.Meta, Regions: regions}, nil
}

// PeekEntry reads only the fixed header and the table of the entry file at
// path, verified like DecodeEntry; blobs are neither read nor hashed.
func PeekEntry(path string) (Header, error) {
	f, err := os.Open(path)
	if err != nil {
		return Header{}, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return Header{}, err
	}
	size := uint64(st.Size())
	fixed := make([]byte, headerLen)
	if _, err := io.ReadFull(f, fixed); err != nil {
		return Header{}, fmt.Errorf("header: %w", err)
	}
	check, tlen, err := parseFixed(fixed, size)
	if err != nil {
		return Header{}, err
	}
	tb := make([]byte, tlen)
	if _, err := io.ReadFull(f, tb); err != nil {
		return Header{}, fmt.Errorf("table: %w", err)
	}
	t, key, err := parseTable(tb, check, size-headerLen-tlen)
	if err != nil {
		return Header{}, err
	}
	h := Header{Key: key, Tokens: t.Tokens, Position: t.Position, MetaJSON: t.Meta}
	for _, r := range t.Regions {
		h.Regions = append(h.Regions, RegionInfo{Name: r.Name, Len: int64(r.Len)})
	}
	return h, nil
}
