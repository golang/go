// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// On amd64, two subtractions of -1<<31 were folded into an addition
// of 0, because the check for whether the sum fits in 32 bits negated
// the first constant as an int32.

package main

//go:noinline
func subTwice(x int64) int64 {
	s := "x\x80"
	c := int64(int8(s[1])) << 24 // -1<<31
	return x - c - c
}

//go:noinline
func subMinThenOne(x int64) int64 {
	return x - (-1 << 31) - 1
}

//go:noinline
func subOneThenMin(x int64) int64 {
	return x - 1 - (-1 << 31)
}

func main() {
	if got, want := subTwice(0), int64(1<<32); got != want {
		panic(got)
	}
	if got, want := subMinThenOne(0), int64(1<<31-1); got != want {
		panic(got)
	}
	if got, want := subOneThenMin(0), int64(1<<31-1); got != want {
		panic(got)
	}
}
