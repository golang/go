// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

//go:noinline
func id(x int64) int64 { return x }

//go:noinline
func f(y int8) int64 {
	v := int16(uint16(y))
	z := id(int64(v))
	if v >= 9 {
		return z + 1000
	}
	return z - 1000
}

func main() {
	if got := f(-1); got != -1001 {
		panic(got)
	}
}
