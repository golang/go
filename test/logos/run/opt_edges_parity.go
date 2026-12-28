// run -O=1
// run -O=2
// run -O=3

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import "math/bits"

var sideEffects int

//go:noinline
func bump(v uint64) uint64 {
	sideEffects++
	return v
}

//go:noinline
func decodeAdd64(b []byte) uint64 {
	_ = b[7]
	return uint64(b[0]) + uint64(b[1])<<8 + uint64(b[2])<<16 + uint64(b[3])<<24 +
		uint64(b[4])<<32 + uint64(b[5])<<40 + uint64(b[6])<<48 + uint64(b[7])<<56
}

//go:noinline
func decodeMixed32(b []byte) uint32 {
	_ = b[3]
	return (uint32(b[0]) | uint32(b[1])<<8) + (uint32(b[2])<<16 ^ uint32(b[3])<<24)
}

//go:noinline
func sortPair(a, b int64) (int64, int64) {
	if a > b {
		a, b = b, a
	}
	return a, b
}

//go:noinline
func mulFacts(x, y uint64, x8, y8 uint8) (uint64, uint64, uint8) {
	p1 := (((bump(x) << 2) | 4) * ((y << 3) | 8)) & 63
	p2 := ((x & 7) * (y & 7)) >> 6
	p3 := (x8 & 31) * (y8 & 31)
	return p1, p2, p3
}

//go:noinline
func correlatedOps(k int) (int, uint8, uint64) {
	var m uint64
	var sh uint
	var tag uint64
	switch k & 3 {
	case 0:
		m, sh, tag = 1, 5, 0x1107
	case 1:
		m, sh, tag = 2, 4, 0x2207
	case 2:
		m, sh, tag = 4, 3, 0x3307
	default:
		m, sh, tag = 8, 2, 0x4407
	}
	return bits.OnesCount64(m), uint8(tag), m << sh
}

//go:noinline
func chainedDemandedMask(x uint64) (uint64, uint64, uint64) {
	lsh := ((x & 255) << 8) & 65535
	rsh := ((x & 255) >> 4) & 15
	orMask := ((x & 255) | 1) & 255
	return lsh, rsh, orMask
}

//go:noinline
func demandedMaskChain(x uint64) (uint64, uint64) {
	var zero [2]uint64
	andChain := (((x & 0xff) << 8) & 0xffff) + (zero[0] & 0xffff)
	orChain := ((x | 0xff00) >> 8) | 0x00ff
	return andChain, orChain
}

func main() {
	buf := []byte{0xef, 0xcd, 0xab, 0x89, 0x67, 0x45, 0x23, 0x01}
	if got := decodeAdd64(buf); got != 0x0123456789abcdef {
		panic("decodeAdd64 mismatch")
	}
	if got := decodeMixed32(buf[:4]); got != 0x89abcdef {
		panic("decodeMixed32 mismatch")
	}
	lo, hi := sortPair(99, -42)
	if lo != -42 || hi != 99 {
		panic("sortPair mismatch")
	}
	if lsh, rsh, orMask := chainedDemandedMask(256); lsh != 0 || rsh != 0 || orMask != 1 {
		panic("chainedDemandedMask(256) mismatch")
	}
	if lsh, rsh, orMask := chainedDemandedMask(0x1f6); lsh != 0xf600 || rsh != 0x0f || orMask != 0xf7 {
		panic("chainedDemandedMask(0x1f6) mismatch")
	}
	if gotAnd, gotOr := demandedMaskChain(256); gotAnd != 0 || gotOr != 0x00ff {
		panic("demandedMaskChain(256) mismatch")
	}
	if gotAnd, gotOr := demandedMaskChain(0x123456); gotAnd != 0x5600 || gotOr != 0x12ff {
		panic("demandedMaskChain(0x123456) mismatch")
	}
	sideEffects = 0
	for i := uint64(0); i < 256; i++ {
		p1, p2, p3 := mulFacts(i*17, i*31, uint8(i), uint8(255-i))
		want3 := uint8(i&31) * uint8((255-i)&31)
		if p1 != 32 || p2 != 0 || p3 != want3 {
			panic("mulFacts mismatch")
		}
		pc, tb, sh := correlatedOps(int(i))
		if pc != 1 || tb != 7 || sh != 32 {
			panic("correlatedOps mismatch")
		}
		v := (i << 8) ^ (i * 0x103)
		lsh, rsh, orMask := chainedDemandedMask(v)
		if lsh != ((v&255)<<8) || rsh != ((v>>4)&15) || orMask != ((v&255)|1) {
			panic("chainedDemandedMask loop mismatch")
		}
	}
	if sideEffects != 256 {
		panic("side effects lost")
	}
}
