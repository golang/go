// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build arm64

package scan_test

import (
	"internal/runtime/gc/scan"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestFilterNilARM64(t *testing.T) {
	runTestFilterNil(t, scan.FilterNilARM64)

	const canary = uintptr(0xdeadbeefcafebabe)

	guard := [2]uintptr{canary, canary}
	for _, neg := range []int32{0, -1, -8, math.MinInt32} {
		if got := scan.FilterNilARM64(nil, neg); got != 0 {
			t.Fatalf("FilterNilARM64(nil, %d) = %d, want 0", neg, got)
		}
		if got := scan.FilterNilARM64(&guard[0], neg); got != 0 {
			t.Fatalf("FilterNilARM64(n=%d) = %d, want 0", neg, got)
		}
		if guard[0] != canary || guard[1] != canary {
			t.Fatalf("FilterNilARM64(n=%d) mutated buffer", neg)
		}
	}

	// Exhaustively exercise all 16 4-bit compaction masks across both 4-word
	// halves of the 8-word NEON loop, plus all tail lengths 0..135 and guard
	// words flanking bufp[0:n].
	raw := make([]uintptr, 2+256+2)
	for mHi := range 16 {
		for mLo := range 16 {
			raw[0], raw[1], raw[10], raw[11] = canary, canary, canary, canary
			var want []uintptr
			mask := mLo | (mHi << 4)
			for i := range 8 {
				if (mask>>i)&1 != 0 {
					v := uintptr(0x100 + i)
					raw[2+i] = v
					want = append(want, v)
				} else {
					raw[2+i] = 0
				}
			}
			n := scan.FilterNilARM64(&raw[2], 8)
			if !slices.Equal(raw[2:2+n], want) {
				t.Fatalf("mask=%#02x: got %v, want %v", mask, raw[2:2+n], want)
			}
			if raw[0] != canary || raw[1] != canary || raw[10] != canary || raw[11] != canary {
				t.Fatalf("mask=%#02x: out-of-bounds write corrupted canary", mask)
			}
		}
	}

	rnd := rand.New(rand.NewPCG(7, 13))
	for length := 0; length <= 135; length++ {
		for _, nilMod := range []int{1, 2, 3, 5, 100} {
			for i := range raw {
				raw[i] = canary
			}
			var want []uintptr
			for i := range length {
				if nilMod == 1 || rnd.IntN(nilMod) == 0 {
					raw[2+i] = 0
				} else {
					v := uintptr(i+1) * 0x10001
					raw[2+i] = v
					want = append(want, v)
				}
			}
			var ptr *uintptr
			if length > 0 {
				ptr = &raw[2]
			}
			n := scan.FilterNilARM64(ptr, int32(length))
			if !slices.Equal(raw[2:2+n], want) {
				t.Fatalf("len=%d nilMod=%d: got len=%d, want len=%d", length, nilMod, n, len(want))
			}
			if raw[0] != canary || raw[1] != canary || raw[2+length] != canary || raw[3+length] != canary {
				t.Fatalf("len=%d nilMod=%d: corrupted guard canary", length, nilMod)
			}
		}
	}
}

func filterNilPlatform() func(*uintptr, int32) int32 {
	return scan.FilterNilARM64
}
