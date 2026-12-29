// asmcheck -O=3

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package codegen

func correlatedMultiHopInvariant(sel int) int64 {
	var x, y int64
	switch sel & 3 {
	case 0:
		x, y = 10, 24
	case 1:
		x, y = 20, 44
	case 2:
		x, y = 35, 74
	default:
		x, y = -5, -6
	}
	// amd64:"MOVL [$]42, AX" -"IMULQ" -"SUBQ"
	// arm64:"MOVD [$]42, R0" -"SUB"
	return ((x * 2) + 4 - y) + 42
}

func correlatedBitfieldTag(flag bool) uint64 {
	var hi, lo uint64
	if flag {
		hi, lo = 0x12, 0x34
	} else {
		hi, lo = 0x92, 0x34
	}
	// amd64:"MOVL [$]4660, AX" -"SHLQ" -"ORQ"
	// arm64:"MOVD [$]4660, R0" -"ORR"
	return ((hi << 8) | lo) & 0x7fff
}
