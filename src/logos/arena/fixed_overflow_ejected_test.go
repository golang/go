// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package arena

import (
	"math"
	"testing"
)

func TestFixedMulFitsAndTotalBytesOverflow(t *testing.T) {
	if got, ok := fixedMulFits(64, 8, 8); !ok || got != 64 {
		t.Fatalf("fixedMulFits(64, 8, 8) = (%d, %v), want (64, true)", got, ok)
	}
	if _, ok := fixedMulFits(63, 8, 8); ok {
		t.Fatal("fixedMulFits(63, 8, 8) unexpectedly fit")
	}
	if _, ok := fixedMulFits(1024, math.MaxInt/4+2, 8); ok {
		t.Fatal("fixedMulFits failed to reject overflowing count*size")
	}
	if _, ok := fixedMulFits(-1, 1, 8); ok {
		t.Fatal("fixedMulFits accepted negative avail")
	}
	if got := fixedTotalBytes(math.MaxInt-2, 10, 8); got != math.MaxInt {
		t.Fatalf("fixedTotalBytes on overflowing sum = %d, want MaxInt", got)
	}
	if got := fixedTotalBytes(10, math.MaxInt/4, 8); got != math.MaxInt {
		t.Fatalf("fixedTotalBytes on overflowing product = %d, want MaxInt", got)
	}
	if got := fixedTotalBytes(3, 5, 8); got != 64 {
		t.Fatalf("fixedTotalBytes(3, 5, 8) = %d, want 64", got)
	}
}

type benchNestedArenaItem struct {
	A uint64
	B uint64
	C [4]uint32
	D [2]int64
}

func BenchmarkFixedNewNestedStruct(b *testing.B) {
	var backing [256]byte
	b.ReportAllocs()
	for b.Loop() {
		r := OpenFixed(backing[:])
		p := New[benchNestedArenaItem](r)
		if p == nil {
			b.Fatal("nil allocation")
		}
	}
}
