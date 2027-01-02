// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test adding a comparison result to a 64-bit value
// when the comparison becomes constant late in compilation.

package main

import "fmt"

// Indexing a string with idx1() yields a constant byte,
// but only once the load is lowered, after early constant folding.
func idx1() int { return 1 }

//go:noinline
func f(y uint64) uint64 {
	k := "\x00\x02"[idx1()]
	var b uint8
	if k < 5 {
		b = 1
	}
	return y + uint64(int16(b))
}

func main() {
	if got, want := f(5), uint64(6); got != want {
		panic(fmt.Sprintf("f(5) = %d, want %d", got, want))
	}
}
