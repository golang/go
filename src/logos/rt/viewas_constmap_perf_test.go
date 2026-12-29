// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package rt

import (
	"math"
	"slices"
	"strings"
	"sync"
	"testing"
)

type benchNestedPODInner struct {
	A uint32
	B uint32
	C uint64
}

type benchNestedPODHeader struct {
	Seq    uint64
	Flags  uint32
	Code   uint32
	First  benchNestedPODInner
	Second benchNestedPODInner
	Tail   [4]uint32
}

func TestViewAsCachedPODAndRejectParity(t *testing.T) {
	buf := make([]byte, 128)
	buf[0] = 0x2a
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 50 {
				h := ViewAs[benchNestedPODHeader](buf)
				if h == nil {
					t.Error("unexpected nil ViewAs result")
					return
				}
			}
		}()
	}
	wg.Wait()

	expectPanic := func(fn func(), wantSub string) {
		t.Helper()
		for range 2 { // exercise both cold miss and warm cache hit
			var got any
			func() {
				defer func() { got = recover() }()
				fn()
			}()
			msg, ok := got.(string)
			if !ok || !strings.Contains(msg, wantSub) {
				t.Fatalf("panic = %v (%T), want string containing %q", got, got, wantSub)
			}
		}
	}

	type paddedStruct struct {
		A byte
		B uint32
	}
	type ptrStruct struct {
		P *int
	}
	expectPanic(func() { _ = ViewAs[int](buf) }, "logos: ViewAs: type int is not a struct")
	expectPanic(func() { _ = ViewAs[paddedStruct](buf) }, "is not POD: padding at offset 1")
	expectPanic(func() { _ = ViewAs[ptrStruct](buf) }, "is not POD: pointer at offset 0")
}

func TestSortedAllDynamicParity(t *testing.T) {
	var empty map[any]int
	for range SortedAllDynamic(empty) {
		t.Fatal("non-empty iteration over nil map")
	}

	single := map[any]int{"only": 9}
	count := 0
	for k, v := range SortedAllDynamic(single) {
		if k != "only" || v != 9 {
			t.Fatalf("single entry = (%v, %d), want (only, 9)", k, v)
		}
		count++
	}
	if count != 1 {
		t.Fatalf("single count = %d, want 1", count)
	}

	mixed := map[any]int{
		nil:        0,
		"zeta":     1,
		"alpha":    2,
		"mu":       3,
		42:         4,
		-7:         5,
		10:         6,
		true:       7,
		false:      8,
		math.NaN(): 9,
		1.5:        10,
		-2.5:       11,
	}
	var keys []any
	for k := range SortedAllDynamic(mixed) {
		keys = append(keys, k)
	}
	if len(keys) != len(mixed) {
		t.Fatalf("visited %d keys, want %d", len(keys), len(mixed))
	}

	var strs []string
	var ints []int
	var bools []bool
	var floats []float64
	for _, k := range keys {
		switch v := k.(type) {
		case string:
			strs = append(strs, v)
		case int:
			ints = append(ints, v)
		case bool:
			bools = append(bools, v)
		case float64:
			floats = append(floats, v)
		}
	}
	if !slices.Equal(strs, []string{"alpha", "mu", "zeta"}) {
		t.Fatalf("strings order = %v", strs)
	}
	if !slices.Equal(ints, []int{-7, 10, 42}) {
		t.Fatalf("ints order = %v", ints)
	}
	if !slices.Equal(bools, []bool{false, true}) {
		t.Fatalf("bools order = %v", bools)
	}
	if len(floats) != 3 || !math.IsNaN(floats[0]) || floats[1] != -2.5 || floats[2] != 1.5 {
		t.Fatalf("floats order = %v", floats)
	}
}

func BenchmarkViewAsNestedHeader(b *testing.B) {
	buf := make([]byte, 64)
	buf[0] = 7
	b.ReportAllocs()
	var sink *benchNestedPODHeader
	for b.Loop() {
		sink = ViewAs[benchNestedPODHeader](buf)
	}
	if sink == nil {
		b.Fatal("nil view")
	}
}

func BenchmarkSortedAllDynamicInterface64(b *testing.B) {
	m := make(map[any]int, 64)
	for i := range 16 {
		m[i*3-20] = i
		m[float64(i)*0.5] = i + 16
		m[string(rune('a'+i))+"-key"] = i + 32
		m[[2]int{16 - i, i}] = i + 48
	}
	b.ReportAllocs()
	for b.Loop() {
		sum := 0
		for _, v := range SortedAllDynamic(m) {
			sum += v
		}
		if sum == 0 {
			b.Fatal("unexpected zero sum")
		}
	}
}

func BenchmarkSortedAllDynamicStruct64(b *testing.B) {
	type dynStructKey struct {
		Group string
		Code  int
		Flag  bool
	}
	m := make(map[dynStructKey]int, 64)
	for i := range 64 {
		m[dynStructKey{Group: string(rune('a' + (i % 8))), Code: 64 - i, Flag: i%2 == 0}] = i + 1
	}
	b.ReportAllocs()
	for b.Loop() {
		sum := 0
		for _, v := range SortedAllDynamic(m) {
			sum += v
		}
		if sum == 0 {
			b.Fatal("unexpected zero sum")
		}
	}
}
