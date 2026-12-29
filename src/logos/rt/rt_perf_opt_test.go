// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package rt

import (
	"bytes"
	"context"
	"maps"
	"reflect"
	"slices"
	"sync"
	"testing"
)

func TestFreezeFastPathNilEmptyAndTailParity(t *testing.T) {
	var nilBytes []byte
	gotNilBytes := Freeze(&nilBytes)
	if gotNilBytes == nil || gotNilBytes == &nilBytes || *gotNilBytes != nil {
		t.Fatalf("Freeze(&nilBytes) = %p (%v), want fresh pointer to nil", gotNilBytes, gotNilBytes)
	}

	emptyBytes := []byte{}
	gotEmptyBytes := Freeze(&emptyBytes)
	if gotEmptyBytes == nil || *gotEmptyBytes == nil || len(*gotEmptyBytes) != 0 || cap(*gotEmptyBytes) != 0 {
		t.Fatalf("Freeze(&emptyBytes) lost non-nil empty identity: %#v", *gotEmptyBytes)
	}

	backing := []byte{1, 2, 3, 4, 5}
	subBytes := backing[:2]
	gotSubBytes := *Freeze(&subBytes)
	backing[3] = 99
	if len(gotSubBytes) != 2 || cap(gotSubBytes) != 5 || !bytes.Equal(gotSubBytes[:5], []byte{1, 2, 3, 4, 5}) {
		t.Fatalf("Freeze(&subBytes) full-cap = %v (len=%d cap=%d), want [1 2 3 4 5]", gotSubBytes[:cap(gotSubBytes)], len(gotSubBytes), cap(gotSubBytes))
	}

	strBacking := []string{"a", "b", "c", "d"}
	subStrs := strBacking[:1]
	gotSubStrs := *Freeze(&subStrs)
	strBacking[2] = "mutated"
	if len(gotSubStrs) != 1 || cap(gotSubStrs) != 4 || !slices.Equal(gotSubStrs[:4], []string{"a", "b", "c", "d"}) {
		t.Fatalf("Freeze(&subStrs) full-cap = %v (len=%d cap=%d)", gotSubStrs[:cap(gotSubStrs)], len(gotSubStrs), cap(gotSubStrs))
	}

	var nilMap map[int]int
	gotNilMap := Freeze(&nilMap)
	if gotNilMap == nil || gotNilMap == &nilMap || *gotNilMap != nil {
		t.Fatalf("Freeze(&nilMap) = %p (%v), want fresh pointer to nil", gotNilMap, gotNilMap)
	}

	emptyMap := map[int]int{}
	gotEmptyMap := Freeze(&emptyMap)
	if gotEmptyMap == nil || *gotEmptyMap == nil || len(*gotEmptyMap) != 0 {
		t.Fatalf("Freeze(&emptyMap) lost non-nil empty identity: %#v", *gotEmptyMap)
	}

	m := map[string]int{"x": 10, "y": 20}
	gotMap := *Freeze(&m)
	m["x"] = 999
	if !maps.Equal(gotMap, map[string]int{"x": 10, "y": 20}) {
		t.Fatalf("Freeze(&map[string]int) = %v, want {x:10 y:20}", gotMap)
	}
}

func TestFreezeConcurrentTypePlanCache(t *testing.T) {
	type pureNested struct {
		A int
		B string
		C [3]int
	}
	type mixedRecord struct {
		Pure   pureNested
		Tags   []string
		Scores map[string]int
		Any    any
	}
	src := &mixedRecord{
		Pure:   pureNested{A: 7, B: "immutable", C: [3]int{1, 2, 3}},
		Tags:   []string{"alpha", "beta"},
		Scores: map[string]int{"k1": 11, "k2": 22},
		Any:    map[int]int{1: 100, 2: 200},
	}

	var wg sync.WaitGroup
	for range 16 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 40 {
				got := Freeze(src)
				if got == src || !reflect.DeepEqual(got, src) {
					t.Errorf("concurrent Freeze mismatch: got %+v, want %+v", got, src)
					return
				}
			}
		}()
	}
	wg.Wait()
}

func TestGroupStageRingGrowthPreservesReverseDiscardOrder(t *testing.T) {
	const limit = 96
	var log closeLog
	allStarted := make(chan struct{})
	var entered sync.WaitGroup
	entered.Add(limit - 1)
	go func() {
		entered.Wait()
		close(allStarted)
	}()

	seq := GroupSeq[int, *tracked, CloseResult[*tracked]](t.Context(), limit, intSeq(limit), func(_ context.Context, i int) (*tracked, bool, error) {
		if i == 0 {
			<-allStarted
			return &tracked{id: 0, log: &log}, true, nil
		}
		entered.Done()
		return &tracked{id: i, log: &log}, true, nil
	})

	var delivered []int
	for r, err := range seq {
		if err != nil {
			t.Fatal(err)
		}
		delivered = append(delivered, r.id)
		break
	}
	if !slices.Equal(delivered, []int{0}) {
		t.Fatalf("delivered = %v, want [0]", delivered)
	}
	closed := log.snapshot()
	if len(closed) == 0 {
		t.Fatal("expected undelivered items to be closed after ring growth")
	}
	for i := 1; i < len(closed); i++ {
		if closed[i-1] <= closed[i] {
			t.Fatalf("closed order %v is not strictly descending after ring growth", closed)
		}
	}
}

func BenchmarkFreezeDynamicStruct(b *testing.B) {
	type header struct {
		ID      int64
		Version int
		Name    string
		Region  string
		Active  bool
		Weight  float64
		Counts  [4]int
	}
	type payload struct {
		Hdr    header
		Tags   []string
		Labels map[string]int
	}
	src := payload{
		Hdr: header{
			ID:      42,
			Version: 3,
			Name:    "logos-worker",
			Region:  "ap-northeast-2",
			Active:  true,
			Weight:  0.875,
			Counts:  [4]int{10, 20, 30, 40},
		},
		Tags:   []string{"alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"},
		Labels: map[string]int{"a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6, "g": 7, "h": 8},
	}
	b.ReportAllocs()
	var got *payload
	for b.Loop() {
		got = Freeze(&src)
	}
	if got == nil || got == &src || got.Hdr != src.Hdr || !slices.Equal(got.Tags, src.Tags) || !maps.Equal(got.Labels, src.Labels) {
		b.Fatal("frozen struct mismatch")
	}
}
