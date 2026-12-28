// asmcheck -O=2

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package codegen

func decodeLE32Add(b []byte) uint32 {
	_ = b[3]
	// amd64:`MOVL \(.*\),` -"SHLL" -"ADDL"
	// arm64:`MOVWU \(R[0-9]+\),` -"LSL" -"ADD"
	return uint32(b[0]) + uint32(b[1])<<8 + uint32(b[2])<<16 + uint32(b[3])<<24
}

func decodeLE32Xor(b []byte) uint32 {
	_ = b[3]
	// amd64:`MOVL \(.*\),` -"SHLL" -"XORL"
	// arm64:`MOVWU \(R[0-9]+\),` -"LSL" -"EOR"
	return uint32(b[0]) ^ uint32(b[1])<<8 ^ uint32(b[2])<<16 ^ uint32(b[3])<<24
}

func branchlessPairDiff(a, b int64) int64 {
	// amd64:-"JGT" -"JGE" -"JLT" -"JLE"
	if a > b {
		a, b = b, a
	}
	// amd64:"CMOV"
	// arm64:"CSEL"
	return b - a
}

func intervalLessUnsigned(x uint64) bool {
	// amd64:"MOVL [$]1, AX" -"CMPQ" -"ANDQ"
	// arm64:"MOVD [$]1, R0" -"CMP" -"AND"
	return (x & 15) < 16
}

func intervalLessSigned(x int8) bool {
	// amd64:"MOVL [$]1, AX" -"CMPB"
	// arm64:"MOVD [$]1, R0" -"CMP"
	return (x | -16) < (x & 15)
}

func redundantMaskProjection(x uint64) uint64 {
	y := x & 0xff
	// amd64:-"ANDQ [$]65535" -"MOVWLZX"
	// arm64:-"AND [$]65535"
	return y & 0xffff
}
