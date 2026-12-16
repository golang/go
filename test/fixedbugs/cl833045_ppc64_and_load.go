// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test that a zero-extended AND of a loaded byte is compiled correctly
// when its other operand becomes the constant -1 late in compilation.

package main

import (
	"fmt"
	"math"
)

//go:noinline
func andLoad(p *uint8) uint64 {
	// The low byte of the bits of MaxFloat64 is 0xff, so k is -1,
	// but on some architectures only once math.Abs is lowered,
	// after early constant folding.
	k := int8(math.Float64bits(math.Abs(math.MaxFloat64)))
	return uint64(uint8(int8(*p) & k))
}

func main() {
	x := uint8(0x80)
	if got, want := andLoad(&x), uint64(0x80); got != want {
		panic(fmt.Sprintf("andLoad(&x) = %#x, want %#x", got, want))
	}
}
