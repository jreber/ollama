package coldtier

import (
	"bytes"
	"encoding/binary"
	"reflect"
	"testing"

	"github.com/ollama/ollama/mlxrunner/cache"
)

func samplePayload() SpillPayload {
	return SpillPayload{
		Key:      EntryKeyFor([]byte("id"), []int32{1, 2, 3}, nil, "Plain", 3),
		Tokens:   []int32{1, 2, 3},
		Position: 3,
		MetaJSON: `{"a":1}`,
		Regions: []cache.Region{
			{Name: "k0", Bytes: []byte{1, 2, 3, 4}},
			{Name: "empty", Bytes: []byte{}},
			{Name: "v0", Bytes: bytes.Repeat([]byte{9}, 17)},
		},
	}
}

func TestEncodeDecodeRoundTrip(t *testing.T) {
	p := samplePayload()
	enc := EncodeEntry(p)
	if string(enc[:8]) != "OLLCOLD1" || binary.LittleEndian.Uint32(enc[8:]) != 1 {
		t.Fatal("bad header")
	}
	got, err := DecodeEntry(enc)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, p) {
		t.Fatalf("got %+v want %+v", got, p)
	}
	// no regions, no tokens
	empty := SpillPayload{Key: p.Key}
	got, err = DecodeEntry(EncodeEntry(empty))
	if err != nil || len(got.Regions) != 0 || len(got.Tokens) != 0 {
		t.Fatalf("empty: %+v %v", got, err)
	}
}

func TestDecodeRejectsTruncatedAndFlipped(t *testing.T) {
	enc := EncodeEntry(samplePayload())
	for n := 0; n < len(enc); n++ {
		if _, err := DecodeEntry(enc[:n]); err == nil {
			t.Fatalf("prefix %d accepted", n)
		}
	}
	tableEnd := 24 + int(binary.LittleEndian.Uint64(enc[16:]))
	for i := 0; i < len(enc); i++ { // header, table and blobs alike
		for _, bit := range []byte{0x01, 0x80, 0xff} {
			c := bytes.Clone(enc)
			c[i] ^= bit
			if _, err := DecodeEntry(c); err == nil {
				t.Fatalf("flip of byte %d (%#x, table ends %d) accepted", i, bit, tableEnd)
			}
		}
	}
	if _, err := DecodeEntry(append(bytes.Clone(enc), 0)); err == nil {
		t.Fatal("trailing byte accepted")
	}
}

func TestDecodeGarbageNeverPanics(t *testing.T) {
	huge := EncodeEntry(samplePayload())
	binary.LittleEndian.PutUint64(huge[16:], ^uint64(0))
	for _, b := range [][]byte{nil, {0}, huge, bytes.Repeat([]byte{0xff}, 100), []byte("OLLCOLD1" + string(make([]byte, 40)))} {
		if _, err := DecodeEntry(b); err == nil {
			t.Fatalf("garbage %x accepted", b)
		}
	}
}

func TestDecodeRejectsDuplicateRegionNames(t *testing.T) {
	p := samplePayload()
	p.Regions[2].Name = p.Regions[0].Name
	if _, err := DecodeEntry(EncodeEntry(p)); err == nil {
		t.Fatal("duplicate region names decoded")
	}
}
