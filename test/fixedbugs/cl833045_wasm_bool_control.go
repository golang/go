// run -gcflags=-d=ssa/check/on

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// A bool loaded from memory is used both as a branch condition
// and, zero-extended, as an integer.

package main

import "fmt"

//go:noinline
func f(p *bool, q *int) int {
	b := *p
	n := 0
	if b {
		n = 1
	}
	if b {
		*q = 7
	}
	return n
}

func main() {
	b := true
	var x int
	if got := f(&b, &x); got != 1 || x != 7 {
		panic(fmt.Sprintf("f(&b, &x) = %d, x = %d; want 1, 7", got, x))
	}
}
