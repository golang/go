// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test conditional assignments controlled by a truncated
// carry-out of bits.Add64.

package main

import (
	"fmt"
	"math/bits"
)

//go:noinline
func ne8(x, y uint64, a, b int) int {
	_, c := bits.Add64(x, y, 0)
	if uint8(c) != 0 {
		a = b
	}
	return a
}

//go:noinline
func eq16(x, y uint64, a, b int) int {
	_, c := bits.Add64(x, y, 0)
	if uint16(c) == 0 {
		a = b
	}
	return a
}

func check(name string, got, want int) {
	if got != want {
		panic(fmt.Sprintf("%s: got %d, want %d", name, got, want))
	}
}

func main() {
	// 1<<63 + 1<<63 carries; 1<<62 + 1<<63 does not.
	check("ne8 carry", ne8(1<<63, 1<<63, 3, 1), 1)
	check("ne8 no carry", ne8(1<<62, 1<<63, 3, 1), 3)
	check("eq16 carry", eq16(1<<63, 1<<63, 3, 1), 3)
	check("eq16 no carry", eq16(1<<62, 1<<63, 3, 1), 1)
}
