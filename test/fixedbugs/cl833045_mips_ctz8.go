// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test counting the trailing zeros of a negated 8-bit value
// that is known to be nonzero.

package main

import (
	"fmt"
	"math/bits"
)

//go:noinline
func f(x uint8) int {
	y := -x
	if y == 0 {
		return 8
	}
	return bits.TrailingZeros8(y)
}

func main() {
	if got, want := f(8), 3; got != want {
		panic(fmt.Sprintf("f(8) = %d, want %d", got, want))
	}
}
