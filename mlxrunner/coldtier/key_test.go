package coldtier

import "testing"

func TestEntryKeyEachInputMatters(t *testing.T) {
	base := EntryKeyFor([]byte("id"), []int32{1, 2, 3}, []byte("c"), "Plain", 3)
	if base != EntryKeyFor([]byte("id"), []int32{1, 2, 3}, []byte("c"), "Plain", 3) {
		t.Fatal("key not stable")
	}
	for name, k := range map[string]EntryKey{
		"identity":     EntryKeyFor([]byte("id2"), []int32{1, 2, 3}, []byte("c"), "Plain", 3),
		"tokens":       EntryKeyFor([]byte("id"), []int32{1, 2, 4}, []byte("c"), "Plain", 3),
		"conditioning": EntryKeyFor([]byte("id"), []int32{1, 2, 3}, []byte("d"), "Plain", 3),
		"method":       EntryKeyFor([]byte("id"), []int32{1, 2, 3}, []byte("c"), "Mtp", 3),
		"position":     EntryKeyFor([]byte("id"), []int32{1, 2, 3}, []byte("c"), "Plain", 2),
		"boundary":     EntryKeyFor([]byte("i"), []int32{1, 2, 3}, []byte("dc"), "Plain", 3),
	} {
		if k == base {
			t.Errorf("%s did not change the key", name)
		}
	}
}

func TestEntryKeyHexRoundTrip(t *testing.T) {
	k := EntryKeyFor([]byte("a"), []int32{7}, nil, "Plain", 1)
	got, ok := ParseKey(k.Hex())
	if !ok || got != k || len(k.Hex()) != 64 {
		t.Fatalf("round trip failed: %v %v", got, ok)
	}
	for _, bad := range []string{"", k.Hex()[:63], k.Hex() + "0", "G" + k.Hex()[1:], "A" + k.Hex()[1:]} {
		if _, ok := ParseKey(bad); ok {
			t.Errorf("ParseKey(%q) accepted", bad)
		}
	}
}

func TestPreferDisk(t *testing.T) {
	if PreferDisk(100, 100, 1) || PreferDisk(100, 50, 1) {
		t.Error("disk not deeper must be false")
	}
	if PreferDisk(0, 100, 3e9) {
		t.Error("3 GB over 100 extra tokens must be false")
	}
	if !PreferDisk(0, 10000, 300e6) {
		t.Error("300 MB over 10000 extra tokens must be true")
	}
}

func TestRestoreThresholdsFromEnv(t *testing.T) {
	if RestoreWorthwhile(3e9, 100) {
		t.Fatal("default should reject")
	}
	t.Setenv("OLLAMA_KV_DISK_GBPS", "300")
	if !RestoreWorthwhile(3e9, 100) {
		t.Error("fast disk should accept")
	}
	t.Setenv("OLLAMA_KV_DISK_GBPS", "garbage")
	if RestoreWorthwhile(3e9, 100) {
		t.Error("garbage falls back to default")
	}
}
