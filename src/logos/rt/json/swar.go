// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package json

import (
	"internal/jsonscan"
	"math/bits"
)

const (
	swarWordLen    = 8
	swarLowBits    = 0x0101010101010101
	swarHighBits   = 0x8080808080808080
	swarProbeBytes = 128
)

func leUint64Bytes(b []byte) uint64 {
	_ = b[7]
	return uint64(b[0]) | uint64(b[1])<<8 | uint64(b[2])<<16 | uint64(b[3])<<24 |
		uint64(b[4])<<32 | uint64(b[5])<<40 | uint64(b[6])<<48 | uint64(b[7])<<56
}

func leUint64String(s string) uint64 {
	_ = s[7]
	return uint64(s[0]) | uint64(s[1])<<8 | uint64(s[2])<<16 | uint64(s[3])<<24 |
		uint64(s[4])<<32 | uint64(s[5])<<40 | uint64(s[6])<<48 | uint64(s[7])<<56
}

func swarFirstByte(mask uint64) int {
	return bits.TrailingZeros64(mask) >> 3
}

func swarControlOrHigh(w uint64) uint64 {
	return ((w - 0x20*swarLowBits) | w) & swarHighBits
}

func swarEqual(w, splat uint64) uint64 {
	x := w ^ splat
	return (x - swarLowBits) &^ x & swarHighBits
}

func swarStringSpecialMask(w uint64) uint64 {
	return swarControlOrHigh(w) | swarEqual(w, '"'*swarLowBits) | swarEqual(w, '\\'*swarLowBits)
}

func swarEscapeHTMLMask(w uint64) uint64 {
	return swarStringSpecialMask(w) |
		swarEqual(w, '<'*swarLowBits) |
		swarEqual(w, '>'*swarLowBits) |
		swarEqual(w, '&'*swarLowBits)
}

// indexStringSpecialBytes returns the index of the first byte c in b with
// c < 0x20 || c == '"' || c == '\\' || c >= 0x80, or len(b) if none exists.
// It scans up to swarProbeBytes using in-register 8-byte SWAR before
// delegating longer clean runs to internal/jsonscan so short strings and
// medium-density escapes avoid non-inlined SIMD calls and AVX2 VZEROUPPER
// transitions.
func indexStringSpecialBytes(b []byte) int {
	n := len(b)
	i := 0
	probeEnd := min(n, swarProbeBytes)
	for ; probeEnd-i >= swarWordLen; i += swarWordLen {
		if m := swarStringSpecialMask(leUint64Bytes(b[i:])); m != 0 {
			return i + swarFirstByte(m)
		}
	}
	if !instrumented && n-i >= sparseSkip {
		return i + jsonscan.IndexStringSpecial(b[i:])
	}
	for ; n-i >= swarWordLen; i += swarWordLen {
		if m := swarStringSpecialMask(leUint64Bytes(b[i:])); m != 0 {
			return i + swarFirstByte(m)
		}
	}
	for ; i < n; i++ {
		c := b[i]
		if c < 0x20 || c == '"' || c == '\\' || c >= 0x80 {
			return i
		}
	}
	return n
}

// indexEscapeHTMLString returns the index of the first byte c in s with
// c < 0x20 || c == '"' || c == '\\' || c == '<' || c == '>' || c == '&' || c >= 0x80,
// or len(s) if none exists.
func indexEscapeHTMLString(s string) int {
	n := len(s)
	i := 0
	probeEnd := min(n, swarProbeBytes)
	for ; probeEnd-i >= swarWordLen; i += swarWordLen {
		if m := swarEscapeHTMLMask(leUint64String(s[i:])); m != 0 {
			return i + swarFirstByte(m)
		}
	}
	if !instrumented && n-i >= sparseSkip {
		return i + jsonscan.IndexEscapeHTML(s[i:])
	}
	for ; n-i >= swarWordLen; i += swarWordLen {
		if m := swarEscapeHTMLMask(leUint64String(s[i:])); m != 0 {
			return i + swarFirstByte(m)
		}
	}
	for ; i < n; i++ {
		c := s[i]
		if c < 0x20 || c == '"' || c == '\\' || c == '<' || c == '>' || c == '&' || c >= 0x80 {
			return i
		}
	}
	return n
}
