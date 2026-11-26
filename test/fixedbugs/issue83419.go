// run -gcflags=-d=ssa/decompose_deadcode/off

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Issue 83419: on ppc64x, an AND of a 32-bit rotate with -1
// caused an internal compiler error. The flag is necessary
// to get the error at tip.

package main

import "math/bits"

var G uint32

//go:noinline
func f() uint32 {
	_, c := bits.Sub32(min(G^G, G), G<<27|G>>5, 1)
	return c
}

func main() {
	if f() != 1 {
		panic("bits.Sub32 borrow is not 1")
	}
}
