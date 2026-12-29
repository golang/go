// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Package ascii provides ASCII-only case-insensitive primitives for LoGOs.
//
// The functions fold A to Z to a to z and leave all other bytes unchanged,
// including bytes above 127. They allocate nothing and use no tables.
// Ported from Zig lib/std/ascii.zig at revision c7826aa7a096270e7b8a1c7b8b4343650950f30 under MIT.
package ascii

const (
	swarCaseBit  = 0x2020202020202020
	swarLow7Mask = 0x7f7f7f7f7f7f7f7f
	swarGeAAdd   = 0x1f1f1f1f1f1f1f1f // 0x80 - 'a' per byte lane
	swarGtZAdd   = 0x0505050505050505 // 0x7f - 'z' per byte lane
)

// EqualFold reports whether a and b have equal length and equal bytes under ASCII folding.
// It folds only A to Z. It differs from strings.EqualFold on non-ASCII input.
// strings.EqualFold folds Unicode characters such as U+212A KELVIN SIGN to k, EqualFold does not.
func EqualFold(a, b string) bool {
	if len(a) != len(b) {
		return false
	}
	return equalFoldSameLen(a, b)
}

// HasPrefixFold reports whether s starts with prefix under ASCII folding.
// An empty prefix matches any s. A prefix longer than s never matches.
func HasPrefixFold(s, prefix string) bool {
	if len(prefix) > len(s) {
		return false
	}
	return equalFoldSameLen(s[:len(prefix)], prefix)
}

// CompareFold compares a and b under ASCII folding and returns -1, 0, or 1.
// It compares folded bytes in order, then orders shorter length before longer length.
func CompareFold(a, b string) int {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	i := 0
	for ; i+8 <= n; i += 8 {
		if !equalFoldWord(leUint64(a[i:]), leUint64(b[i:])) {
			break
		}
	}
	for ; i < n; i++ {
		ca, cb := a[i], b[i]
		if ca == cb {
			continue
		}
		la := lower(ca)
		lb := lower(cb)
		if la < lb {
			return -1
		}
		if la > lb {
			return 1
		}
	}
	if len(a) < len(b) {
		return -1
	}
	if len(a) > len(b) {
		return 1
	}
	return 0
}

func equalFoldSameLen(a, b string) bool {
	n := len(a)
	if n >= 8 {
		i := 0
		for ; i+8 <= n; i += 8 {
			if !equalFoldWord(leUint64(a[i:]), leUint64(b[i:])) {
				return false
			}
		}
		if i < n {
			return equalFoldWord(leUint64(a[n-8:]), leUint64(b[n-8:]))
		}
		return true
	}
	for i := 0; i < n; i++ {
		ca, cb := a[i], b[i]
		if ca != cb && lower(ca) != lower(cb) {
			return false
		}
	}
	return true
}

func equalFoldWord(wa, wb uint64) bool {
	if wa == wb {
		return true
	}
	diff := wa ^ wb
	if diff&^swarCaseBit != 0 {
		return false
	}
	// Every differing lane has diff == 0x20; shift bit 5 to bit 7 (0x80).
	m := diff << 2
	// Clear bit 7 before adding lane biases <= 0x1f so carries never cross lanes.
	lo7 := (wa & swarLow7Mask) | swarCaseBit
	geA := lo7 + swarGeAAdd
	gtZ := lo7 + swarGtZAdd
	return m&(^geA|gtZ|wa) == 0
}

func leUint64(s string) uint64 {
	_ = s[7]
	return uint64(s[0]) |
		uint64(s[1])<<8 |
		uint64(s[2])<<16 |
		uint64(s[3])<<24 |
		uint64(s[4])<<32 |
		uint64(s[5])<<40 |
		uint64(s[6])<<48 |
		uint64(s[7])<<56
}

func lower(c byte) byte {
	if uint(c-'A') <= 'Z'-'A' {
		return c + ('a' - 'A')
	}
	return c
}
