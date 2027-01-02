// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// A zero-extended 32-bit value must stay zero-extended when it is
// shifted right by a count that the compiler finds to be zero only
// after lowering.

package main

var c int32

//go:noinline
func f(x uint32) uint64 {
	var s uint
	if c > c { // always false
		s = 1
	}
	return uint64(x) >> s
}

func main() {
	if got, want := f(1<<31), uint64(1<<31); got != want {
		println("got", got, "want", want)
		panic("bad shift")
	}
}
