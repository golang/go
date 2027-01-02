// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test 64-bit add with carry and subtract with borrow when the
// carry in is a comparison that becomes constant late in compilation.

package main

import (
	"fmt"
	"math/bits"
)

// Indexing a string with idx1() yields a constant byte,
// but only once the load is lowered, after early constant folding.
func idx1() int { return 1 }

//go:noinline
func add(x, y uint64) uint64 {
	k := "\x00\x02"[idx1()]
	var b uint8
	if k < 5 {
		b = 1
	}
	s, _ := bits.Add64(x, y, uint64(int16(b)))
	return s
}

//go:noinline
func sub(x, y uint64) uint64 {
	k := "\x00\x02"[idx1()]
	var b uint8
	if k < 5 {
		b = 1
	}
	d, _ := bits.Sub64(x, y, uint64(int16(b)))
	return d
}

func main() {
	if got, want := add(5, 7), uint64(13); got != want {
		panic(fmt.Sprintf("add(5, 7) = %d, want %d", got, want))
	}
	if got, want := sub(7, 5), uint64(1); got != want {
		panic(fmt.Sprintf("sub(7, 5) = %d, want %d", got, want))
	}
}
