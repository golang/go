// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

//go:noinline
func g(int8) {}

//go:noinline
func f(x, y int8, p *int16) int16 {
	a := x / y
	g(a)
	*p = int16(x)
	return *p / int16(y)
}

func main() {
	if got := f(-1, 1, new(int16)); got != -1 {
		panic(got)
	}
}
