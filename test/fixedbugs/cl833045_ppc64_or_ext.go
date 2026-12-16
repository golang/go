// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test that truncating the OR of a zero-extended byte with a value
// that becomes the constant 0 only during lowering compiles and
// yields the truncated byte.

package main

import (
	"fmt"
	"math"
)

//go:noinline
func orConst(a, b uint8) uint8 {
	// Some backends fold math.Abs of a constant only during lowering.
	k := uint32(math.Float64bits(math.Abs(0)))
	return uint8(uint32(a+b) | k)
}

func main() {
	if got, want := orConst(200, 100), uint8(44); got != want {
		panic(fmt.Sprintf("orConst(200, 100) = %d, want %d", got, want))
	}
}
