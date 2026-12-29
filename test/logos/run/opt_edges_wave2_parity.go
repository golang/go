// run -O=1
// run -O=2
// run -O=3

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import "unsafe"

var wave2SideEffects int

//go:noinline
func touchSideEffect(v uint64) uint64 {
	wave2SideEffects++
	return v
}

//go:noinline
func unsignedDivModEdges(x, y uint64) (uint64, uint64, uint64, uint64) {
	// q1 == 0 since (x & 15) < (y | 16)
	q1 := (touchSideEffect(x) & 15) / (y | 16)
	// q2 == 3 since [12..15] / 4 == 3
	q2 := ((x & 3) | 12) / 4
	// r1 == (x & 15) since xMax < yMin
	r1 := (x & 15) % (y | 16)
	// r2 == x & 7 since divisor is non-zero multiple of 8
	r2 := (x % ((y << 3) | 8)) & 7
	return q1, q2, r1, r2
}

type pairBox struct {
	word  uint64
	other uint64
}

//go:noinline
func forwardDominatorSubwordAndOverwrite(v1, v2 uint64, branch bool) (uint16, uint8, uint64) {
	var box pairBox
	box.word = v1
	box.other = v1 ^ 0x55aa
	if branch {
		wave2SideEffects += int(v1 & 1)
	}
	words16 := (*[4]uint16)(unsafe.Pointer(&box.word))
	bytes8 := (*[8]uint8)(unsafe.Pointer(&box.word))
	mid16 := words16[1]
	hi8 := bytes8[5]
	// Overwrite box.word after forwarded loads so DSE can elide dead intermediate writes.
	box.word = v2
	return mid16, hi8, box.word + box.other
}

//go:noinline
func diamondMultiPhiFlags(buf []int, idx int, cond bool, prevMask int) (bool, bool, bool, bool, int) {
	prevA := prevMask&1 != 0
	prevB := prevMask&2 != 0
	seen := false
	clean := true
	mergedOr := prevA
	mergedAndNot := prevB
	bit := 0
	if cond {
		// Slice index introduces a bounds-check BlockIf inside the true arm.
		buf[idx]++
		seen = true
		clean = false
		mergedOr = true
		mergedAndNot = false
		bit = 1
	}
	return seen, clean, mergedOr, mergedAndNot, bit
}

//go:noinline
func nestedLoopHoist2D(rows, cols int, a, b uint64) uint64 {
	c := (a << 1) ^ (b + 17)
	var acc uint64
	for i := 0; i < rows; i++ {
		outerTerm := (a ^ 0x9e3779b97f4a7c15) + b*3
		for j := 0; j < cols; j++ {
			inv := outerTerm*5 + (c ^ (a << 3))
			acc += inv + uint64(i*7+j)
		}
	}
	return acc
}

//go:noinline
func correlatedMultiHop(sel int) (int64, uint64) {
	var x, y int64
	var hi, lo uint64
	switch sel & 3 {
	case 0:
		x, y = 10, 24
		hi, lo = 0x12, 0x34
	case 1:
		x, y = 20, 44
		hi, lo = 0x92, 0x34
	case 2:
		x, y = -15, -26
		hi, lo = 0x12, 0x34
	default:
		x, y = 100, 204
		hi, lo = 0x92, 0x34
	}
	return (x*2 + 4) - y, ((hi << 8) | lo) & 0x7fff
}

func expectedSubwords(x uint64) (uint16, uint8) {
	probe := uint16(0x0102)
	if *(*byte)(unsafe.Pointer(&probe)) == 0x01 {
		return uint16(x >> 32), uint8(x >> 16)
	}
	return uint16(x >> 16), uint8(x >> 40)
}

func verifyScalarAndForwarding() {
	wave2SideEffects = 0
	for i := uint64(0); i < 128; i++ {
		x := i*0x01030507090b0d0f ^ 0xa55a5aa5f00f0ff0
		y := i * 19
		q1, q2, r1, r2 := unsignedDivModEdges(x, y)
		if q1 != 0 || q2 != 3 || r1 != (x&15) || r2 != (x&7) {
			panic("unsignedDivModEdges mismatch")
		}
		m16, b5, sum := forwardDominatorSubwordAndOverwrite(x, y+99, i&1 == 0)
		want16, want8 := expectedSubwords(x)
		if m16 != want16 || b5 != want8 || sum != (y+99)+(x^0x55aa) {
			panic("forwardDominatorSubwordAndOverwrite mismatch")
		}
		d, tag := correlatedMultiHop(int(i))
		if d != 0 || tag != 0x1234 {
			panic("correlatedMultiHop mismatch")
		}
	}
	if wave2SideEffects < 128 {
		panic("wave2SideEffects lost")
	}
}

func verifyDiamondMultiPhi() {
	buf := []int{10, 20, 30}
	for mask := 0; mask < 8; mask++ {
		cond := mask&1 != 0
		prevMask := mask >> 1
		prevA := prevMask&1 != 0
		prevB := prevMask&2 != 0
		seen, clean, mOr, mAndNot, bit := diamondMultiPhiFlags(buf, 1, cond, prevMask)
		wantBit := 0
		if cond {
			wantBit = 1
		}
		if seen != cond || clean != !cond || mOr != (cond || prevA) || mAndNot != (!cond && prevB) || bit != wantBit {
			panic("diamondMultiPhiFlags mismatch")
		}
	}
	if buf[1] != 24 {
		panic("diamondMultiPhiFlags side effect mismatch")
	}
}

func verifyNestedLoopHoist() {
	if nestedLoopHoist2D(0, 5, 11, 13) != 0 {
		panic("nestedLoopHoist2D zero outer rows mismatch")
	}
	if nestedLoopHoist2D(5, 0, 11, 13) != 0 {
		panic("nestedLoopHoist2D zero inner cols mismatch")
	}
	gotLoop := nestedLoopHoist2D(6, 7, 11, 13)
	a, b := uint64(11), uint64(13)
	c := (a << 1) ^ (b + 17)
	invRef := ((a^0x9e3779b97f4a7c15)+b*3)*5 + (c ^ (a << 3))
	var refAcc uint64
	for i := 0; i < 6; i++ {
		for j := 0; j < 7; j++ {
			refAcc += invRef + uint64(i*7+j)
		}
	}
	if gotLoop != refAcc {
		panic("nestedLoopHoist2D value mismatch")
	}
}

func main() {
	verifyScalarAndForwarding()
	verifyDiamondMultiPhi()
	verifyNestedLoopHoist()
}
