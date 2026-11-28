package coldtier

import (
	"reflect"
	"slices"
	"strconv"
	"testing"
)

func k(b byte) EntryKey { return EntryKey{b} }

func TestLookupDeepestPicksDeepestPrefix(t *testing.T) {
	x := NewIndex()
	x.Insert(k(1), []int32{1, 2}, 10)
	x.Insert(k(2), []int32{1, 2, 3, 4}, 20)
	x.Insert(k(3), []int32{1, 9}, 30)
	x.Insert(k(4), nil, 5)
	got, depth, bytes, ok := x.LookupDeepest([]int32{1, 2, 3, 4, 5}, 100, "")
	if !ok || got != k(2) || depth != 4 || bytes != 20 {
		t.Fatalf("got %v %d %d %v", got, depth, bytes, ok)
	}
	if _, _, _, ok := x.LookupDeepest([]int32{7}, 100, ""); ok {
		t.Fatal("unrelated query matched")
	}
	x.Insert(k(5), []int32{1, 2}, 10) // tie with k(1): larger last use wins
	if got, _, _, _ := x.LookupDeepest([]int32{1, 2, 7}, 100, ""); got != k(5) {
		t.Fatalf("tie went to %v", got)
	}
}

func TestLookupDeepestBoundMethodPending(t *testing.T) {
	x := NewIndex()
	x.Insert(k(1), []int32{1, 2}, 10)
	x.Insert(k(2), []int32{1, 2, 3}, 20)
	x.SetMethod(k(2), "Mtp")
	q := []int32{1, 2, 3, 4}
	if got, d, _, _ := x.LookupDeepest(q, 100, "Mtp"); got != k(2) || d != 3 {
		t.Fatalf("method match: %v %d", got, d)
	}
	if got, d, _, _ := x.LookupDeepest(q, 100, "Plain"); got != k(1) || d != 2 {
		t.Fatalf("method mismatch should fall back to untagged: %v %d", got, d)
	}
	if got, d, _, _ := x.LookupDeepest(q, 3, ""); got != k(1) || d != 2 {
		t.Fatalf("bound is strict: %v %d", got, d)
	}
	if _, _, _, ok := x.LookupDeepest(q, 2, ""); ok {
		t.Fatal("bound 2 must exclude depth 2")
	}
	x.MarkPending(k(2))
	if !x.IsPending(k(2)) {
		t.Fatal("not pending")
	}
	if got, _, _, _ := x.LookupDeepest(q, 100, ""); got != k(1) {
		t.Fatalf("pending entry matched: %v", got)
	}
	x.ClearPending(k(2))
	if got, _, _, _ := x.LookupDeepest(q, 100, ""); got != k(2) {
		t.Fatalf("cleared entry not matched: %v", got)
	}
}

func TestVictimsLRUUntilUnderBudget(t *testing.T) {
	x := NewIndex()
	x.Insert(k(1), []int32{1}, 10)
	x.Insert(k(2), []int32{2}, 10)
	x.Insert(k(3), []int32{3}, 10)
	x.Touch(k(1)) // order now 2, 3, 1
	if got := x.Victims(30); len(got) != 0 {
		t.Fatalf("under budget: %v", got)
	}
	if got := x.Victims(15); !reflect.DeepEqual(got, []EntryKey{k(2), k(3)}) {
		t.Fatalf("got %v", got)
	}
	if got := x.Victims(0); !reflect.DeepEqual(got, []EntryKey{k(2), k(3), k(1)}) {
		t.Fatalf("zero budget: %v", got)
	}
	if x.TotalBytes() != 30 || x.Touch(k(9)) {
		t.Fatal("total/touch")
	}
	if !x.Remove(k(2)) || x.Remove(k(2)) || x.TotalBytes() != 20 || len(x.Keys()) != 2 {
		t.Fatal("remove")
	}
}

func TestIndexJSONRoundTrip(t *testing.T) {
	x := NewIndex()
	x.Insert(k(1), []int32{1, 2}, 10)
	x.Insert(k(2), []int32{3}, 20)
	x.SetMethod(k(2), "DFlash")
	x.MarkPending(k(1))
	y, err := FromJSON(x.ToJSON())
	if err != nil {
		t.Fatal(err)
	}
	if y.TotalBytes() != 30 || y.IsPending(k(1)) {
		t.Fatal("totals/pending")
	}
	ks := y.Keys()
	slices.SortFunc(ks, func(a, b EntryKey) int { return int(a[0]) - int(b[0]) })
	if !reflect.DeepEqual(ks, []EntryKey{k(1), k(2)}) {
		t.Fatalf("keys %v", ks)
	}
	if _, _, _, ok := y.LookupDeepest([]int32{3, 4}, 9, "Plain"); ok {
		t.Fatal("method lost")
	}
	y.Insert(k(3), []int32{5}, 1) // clock restored: newest
	if y.Victims(1)[0] != k(1) {
		t.Fatal("clock/order lost")
	}
	for _, bad := range []string{"", "{", `{"clock":1,"entries":[{"key":"zz","entry":{}}]}`} {
		if _, err := FromJSON(bad); err == nil {
			t.Errorf("FromJSON(%q) accepted", bad)
		}
	}
}

func TestFromJSONRejectsUntrustedShapes(t *testing.T) {
	key := k(1).Hex()
	row := func(bytes, lastUse int) string {
		return `{"key":"` + key + `","entry":{"tokens":[1],"bytes":` + strconv.Itoa(bytes) + `,"last_use":` + strconv.Itoa(lastUse) + `}}`
	}
	for name, s := range map[string]string{
		"negative bytes": `{"clock":5,"entries":[` + row(-1, 1) + `]}`,
		"duplicate key":  `{"clock":5,"entries":[` + row(1, 1) + `,` + row(2, 2) + `]}`,
	} {
		if _, err := FromJSON(s); err == nil {
			t.Errorf("%s accepted", name)
		}
	}
	// A clock behind a row's last use is raised, so new inserts stay newest.
	x, err := FromJSON(`{"clock":1,"entries":[` + row(1, 50) + `]}`)
	if err != nil {
		t.Fatal(err)
	}
	x.Insert(k(2), []int32{2}, 1)
	if v := x.Victims(1); len(v) != 1 || v[0] != k(1) {
		t.Fatalf("clock not raised: victims %v", v)
	}
}
