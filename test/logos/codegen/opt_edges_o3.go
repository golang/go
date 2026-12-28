// asmcheck -O=3

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package codegen

import "math/bits"

func mulAlignedParity(x, y uint64) uint64 {
	a := (x << 2) | 4
	b := (y << 3) | 8
	// amd64:"MOVL [$]32, AX" -"IMULQ"
	// arm64:"MOVD [$]32, R0" -"MUL"
	return (a * b) & 63
}

func mulBoundedHighZero(x, y uint64) uint64 {
	a := x & 7
	b := y & 7
	// amd64:"XORL AX, AX" -"IMULQ"
	// arm64:"MOVD ZR, R0" -"MUL"
	return (a * b) >> 6
}

func correlatedOneHotPopCount(sel int) int {
	var mask uint64
	switch sel & 3 {
	case 0:
		mask = 1 << 3
	case 1:
		mask = 1 << 11
	case 2:
		mask = 1 << 29
	default:
		mask = 1 << 53
	}
	// amd64/v2:"MOVL [$]1, AX" -"POPCNTQ" -"CALL"
	// amd64/v3:"MOVL [$]1, AX" -"POPCNTQ" -"CALL"
	// amd64/v4:"MOVL [$]1, AX" -"POPCNTQ" -"CALL"
	// arm64:"MOVD [$]1, R0" -"VCNT" -"VUADDLV"
	return bits.OnesCount64(mask)
}

func correlatedShift(flag bool) uint64 {
	var base, shift uint64
	if flag {
		base, shift = 2, 3
	} else {
		base, shift = 8, 1
	}
	// amd64:"MOVL [$]16, AX" -"SHLQ"
	// arm64:"MOVD [$]16, R0" -"LSL"
	return base << shift
}
