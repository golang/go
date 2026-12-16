// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test a conditional select on the result of s+5 < 0, where s and
// the value the result is compared against become constant at
// different points late in compilation.

package main

import "fmt"

// Indexing a string with idx0() yields a constant byte,
// but only once the load is lowered, after early constant folding.
func idx0() int { return 0 }

const tab = "\x01\x02\x03"

//go:noinline
func sel(x, y int64) int64 {
	k := "\x00"[idx0()]
	// Each lookup feeds the next, so s becomes constant later than k.
	s := int64(tab[tab[tab[idx0()]]]) // tab[0] = 1, tab[1] = 2, tab[2] = 3
	var neg uint8
	if s+5 < 0 {
		neg = 1
	}
	r := y
	if neg != k {
		r = x
	}
	return r
}

func main() {
	if got, want := sel(10, 20), int64(20); got != want {
		panic(fmt.Sprintf("sel(10, 20) = %d, want %d", got, want))
	}
}
