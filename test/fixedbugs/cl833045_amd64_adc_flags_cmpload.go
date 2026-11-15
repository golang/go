// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test adding the sign-extended carry-out of a bits.Add64
// whose carry-in is a comparison against a value in memory.

package main

import (
	"fmt"
	"math/bits"
)

var g uint64 = 1

//go:noinline
func f(a, x, y, d, s uint64) uint64 {
	var cin uint64
	if a > g {
		cin = 1
	}
	_, c := bits.Add64(x, y, cin)
	return d>>s + uint64(int16(c))
}

func main() {
	for _, t := range []struct{ a, x, y, want uint64 }{
		{2, 0, 1<<64 - 1, 2}, // carry-in causes a carry-out
		{2, 0, 1<<64 - 2, 1}, // carry-in, no carry-out
		{1, 0, 1<<64 - 1, 1}, // no carry-in, no carry-out
		{1, 1, 1<<64 - 1, 2}, // no carry-in, carry-out
	} {
		if got := f(t.a, t.x, t.y, 8, 3); got != t.want {
			panic(fmt.Sprintf("f(%d, %d, %#x, 8, 3) = %d, want %d", t.a, t.x, t.y, got, t.want))
		}
	}
}
