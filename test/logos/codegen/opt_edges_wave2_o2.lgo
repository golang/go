// asmcheck -O=2

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package codegen

import "unsafe"

func divUnsignedBoundedZero(x, y uint64) uint64 {
	// amd64:"XORL AX, AX" -"DIVQ"
	// arm64:"MOVD ZR, R0" -"UDIV"
	return (x & 15) / (y | 16)
}

func modUnsignedBoundedIdentity(x, y uint64) uint64 {
	// amd64:"ANDL [$]15, AX" -"DIVQ"
	// arm64:"AND [$]15" -"UDIV" -"MSUB"
	return (x & 15) % (y | 16)
}

func modUnsigned2AdicDemanded(x, y uint64) uint64 {
	// amd64:"ANDL [$]7, AX" -"DIVQ"
	// arm64:"AND [$]7" -"UDIV" -"MSUB"
	return (x % ((y << 3) | 8)) & 7
}

func subwordStoreForwardLE16(v uint64) uint16 {
	var slot uint64 = v
	p := (*[4]uint16)(unsafe.Pointer(&slot))
	// amd64:"SHRQ [$]16, AX" -"MOVWLZX"
	// arm64:"LSR [$]16" -"MOVHU"
	return p[1]
}
