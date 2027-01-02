// run -gcflags=-N

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

//go:noinline
func add(x uint64) uint64 {
	zero := uint32(x) ^ uint32(x)
	return uint64(uint32(x) + zero)
}

//go:noinline
func sub(x uint64) uint64 {
	zero := uint32(x) ^ uint32(x)
	return uint64(uint32(x) - zero)
}

//go:noinline
func and(x uint64) uint64 {
	zero := uint32(x) ^ uint32(x)
	return uint64(uint32(x) &^ zero)
}

//go:noinline
func or(x uint64) uint64 {
	zero := uint32(x) ^ uint32(x)
	return uint64(uint32(x) | zero)
}

//go:noinline
func xor(x uint64) uint64 {
	zero := uint32(x) ^ uint32(x)
	return uint64(uint32(x) ^ zero)
}

//go:noinline
func negneg(x uint64) uint64 {
	return uint64(-(-uint32(x)))
}

func main() {
	if got := add(1<<60 | 5); got != 5 {
		println("add got", got)
	}
	if got := sub(1<<60 | 5); got != 5 {
		println("sub got", got)
	}
	if got := and(1<<60 | 5); got != 5 {
		println("and got", got)
	}
	if got := or(1<<60 | 5); got != 5 {
		println("or got", got)
	}
	if got := xor(1<<60 | 5); got != 5 {
		println("xor got", got)
	}
	if got := negneg(1<<60 | 5); got != 5 {
		println("negneg got", got)
	}
}
