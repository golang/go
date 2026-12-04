// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

var mem [1 << 16]byte

var sink uint32

// uint32(v) is 0.
var v uint64 = 1 << 32

//go:noinline
func g() {}

//go:noinline
func f(x uint32) byte {
	if x != 0 {
		if x == 1 {
			g()
		}
		// The call spills x, and sink = x reloads it.
		g()
		sink = x
	}
	// When x is 0, x is never reloaded, so the register
	// holding it may have junk in the upper bits.
	return mem[uint64(x)]
}

//go:noinline
func f2(x uint32, c bool) byte {
	if !c {
		if x == 1 {
			g()
		}
		g()
		sink = x
	}
	return mem[uint64(x)]
}

func main() {
	if got := f(uint32(v)); got != 0 {
		panic("bad")
	}
	if got := f2(uint32(v), true); got != 0 {
		panic("bad")
	}
}
