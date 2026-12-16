// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// A pointer read back out of a freshly copied array must be
// spilled as a pointer, so that copying the stack updates it.

package main

import "fmt"

//go:noinline
func grow(n int) {
	if n > 0 {
		grow(n - 1)
	}
}

// zero returns 0, which the compiler learns only in a late pass.
func zero(n int) int {
	k := 0
	for range n {
		k = -k
	}
	return k
}

// Indexing a string with one() yields a constant byte,
// but only once the load is lowered, after early constant folding.
func one() int { return 1 }

//go:noinline
func f2(src *[2]*int) int {
	dst := *src
	p := dst["\x00\x01"[one()]]
	*p = 2
	grow(10000) // copies the stack; p is live across the call
	*dst[0] = 42
	return *p
}

//go:noinline
func f3(src *[3]*int, n int) int {
	dst := *src
	p := dst[2+zero(n)]
	*p = 2
	grow(10000) // copies the stack; p is live across the call
	*dst[0] = 42
	return *p
}

// check runs f on a new goroutine, whose stack is small
// enough that grow must copy it.
func check(name string, f func() int) {
	c := make(chan int)
	go func() { c <- f() }()
	if got := <-c; got != 42 {
		panic(fmt.Sprintf("%s: got %d, want 42", name, got))
	}
}

func main() {
	check("f2", func() int {
		v := 1
		a := [2]*int{&v, &v}
		return f2(&a)
	})
	check("f3", func() int {
		v := 1
		a := [3]*int{&v, &v, &v}
		return f3(&a, 3)
	})
}
