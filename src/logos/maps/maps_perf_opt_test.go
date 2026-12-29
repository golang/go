// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package maps_test

import (
	"math"
	"slices"
	"testing"

	logosmaps "logos/maps"
)

func TestKeysAndValuesMutationParity(t *testing.T) {
	var mk, mv logosmaps.Ordered[int, int]
	for k := range 8 {
		mk.Set(k, k*10)
		mv.Set(k, k*10)
	}
	var seenK []int
	for k := range mk.Keys() {
		seenK = append(seenK, k)
		if k == 1 {
			mk.Delete(0)
			mk.Set(8, 80)
		}
		if k == 3 {
			mk.Delete(2)
			mk.Delete(3)
		}
	}
	var seenV []int
	for v := range mv.Values() {
		seenV = append(seenV, v)
		if v == 10 {
			mv.Delete(0)
			mv.Set(8, 80)
		}
		if v == 30 {
			mv.Delete(2)
			mv.Delete(3)
		}
	}
	if !slices.Equal(seenK, []int{0, 1, 2, 3, 4, 5, 6, 7, 8}) {
		t.Fatalf("Keys mutation order = %v", seenK)
	}
	if !slices.Equal(seenV, []int{0, 10, 20, 30, 40, 50, 60, 70, 80}) {
		t.Fatalf("Values mutation order = %v", seenV)
	}

	var mnan logosmaps.Ordered[float64, int]
	mnan.Set(1, 10)
	mnan.Set(math.NaN(), 20)
	mnan.Set(2, 30)
	var vals []int
	for v := range mnan.Values() {
		vals = append(vals, v)
	}
	if !slices.Equal(vals, []int{10, 20, 30}) {
		t.Fatalf("Values with NaN key = %v, want [10 20 30]", vals)
	}
}

func BenchmarkValuesLargeKey(b *testing.B) {
	var m logosmaps.Ordered[[64]byte, int]
	for i := range 256 {
		m.Set([64]byte{byte(i)}, i)
	}
	b.ReportAllocs()
	for b.Loop() {
		sum := 0
		for v := range m.Values() {
			sum += v
		}
		if sum != 255*256/2 {
			b.Fatalf("sum = %d", sum)
		}
	}
}

func BenchmarkAllIntInt(b *testing.B) {
	var m logosmaps.Ordered[int, int]
	for i := range 256 {
		m.Set(i, i*2)
	}
	b.ReportAllocs()
	for b.Loop() {
		sum := 0
		for k, v := range m.All() {
			sum += k + v
		}
		if sum != 3*255*256/2 {
			b.Fatalf("sum = %d", sum)
		}
	}
}

func BenchmarkSetSmall4(b *testing.B) {
	b.ReportAllocs()
	for b.Loop() {
		var m logosmaps.Ordered[string, string]
		m.Set("id", "argon2id")
		m.Set("m", "65536")
		m.Set("t", "2")
		m.Set("p", "1")
		if m.Len() != 4 {
			b.Fatal(m.Len())
		}
	}
}
