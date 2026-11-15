// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test a conditional select whose condition compares the result of
// a+b < 0 against a zero that becomes constant late in compilation.

package main

import "fmt"

// Indexing a string with idx0() yields a constant byte,
// but only once the load is lowered, after early constant folding.
func idx0() int { return 0 }

//go:noinline
func sel(a, b, x, y int64) int64 {
	k := "\x00"[idx0()]
	var neg uint8
	if a+b < 0 {
		neg = 1
	}
	r := y
	if neg == k {
		r = x
	}
	return r
}

func main() {
	if got, want := sel(1, 2, 10, 20), int64(10); got != want {
		panic(fmt.Sprintf("sel(1, 2, 10, 20) = %d, want %d", got, want))
	}
	if got, want := sel(1, -2, 10, 20), int64(20); got != want {
		panic(fmt.Sprintf("sel(1, -2, 10, 20) = %d, want %d", got, want))
	}
	// 1<<63-1 + 1 wraps around to -1<<63.
	if got, want := sel(1<<63-1, 1, 10, 20), int64(20); got != want {
		panic(fmt.Sprintf("sel(1<<63-1, 1, 10, 20) = %d, want %d", got, want))
	}
}
