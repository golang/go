// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

func main() {
	// For a nil p of type *[0]T, range p must not evaluate p[:].
	var p *[0][3]byte
	for _, v := range p {
		panic(v)
	}
	for _, v := range (*[0]struct{})(nil) {
		panic(v)
	}
	for _, v := range (*[0][16]byte)(nil) {
		panic(v)
	}
	for _, v := range new([0][3]byte) {
		panic(v)
	}

	// Evaluate the range expression once, but the left side only per iteration.
	calls := 0
	src := func() *[0][3]byte {
		calls++
		return p
	}
	dst := func() *[3]byte { panic("unexpected assignment") }
	for _, *dst() = range src() {
		panic("unexpected iteration")
	}
	if calls != 1 {
		panic(calls)
	}

	// An explicit dereference or an actual element load still panics.
	mustPanic(func() {
		for _, v := range *p {
			_ = v
		}
	})
	mustPanic(func() {
		var q *[1][3]byte
		for _, v := range q {
			_ = v
		}
	})

	a := [2][3]byte{{1, 2, 3}, {4, 5, 6}}
	n := 0
	for i, v := range &a {
		if i != n || v != a[n] {
			panic("wrong index or value")
		}
		n++
	}
	if n != len(a) {
		panic(n)
	}
}

func mustPanic(f func()) {
	defer func() {
		if recover() == nil {
			panic("missing nil pointer panic")
		}
	}()
	f()
}
