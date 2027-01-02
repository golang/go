// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// On s390x, CMPUconst constant folding sign-extended its 32-bit
// immediate to 64 bits instead of zero-extending it.

package main

//go:noinline
func lt(x uint64) bool {
	var c uint64
	if (x >> 33) < 0x80000000 {
		c = 1
	}
	return c+0x7fffffff < 0x80000000
}

//go:noinline
func le(x uint64) bool {
	var c uint64
	if (x >> 33) < 0x80000000 {
		c = 1
	}
	return c-0x80000001 <= 0x80000000
}

//go:noinline
func ge(x uint64) bool {
	var c uint64
	if (x >> 33) < 0x80000000 {
		c = 1
	}
	return c+0x7fffffff >= 0x80000000
}

func main() {
	if lt(0) {
		panic("lt(0) = true, want false")
	}
	if le(0) {
		panic("le(0) = true, want false")
	}
	if !ge(0) {
		panic("ge(0) = false, want true")
	}
}
