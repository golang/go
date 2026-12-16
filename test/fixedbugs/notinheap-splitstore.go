// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test that a store of a value that holds both GC pointers and a
// slice of a not-in-heap type stores the slice's data pointer.
// The compiler splits such a store into the scalar words and the
// pointer words, and the data pointer of the slice, which is not a
// GC pointer, used to be in neither part.

//go:build cgo

package main

import "runtime/cgo"

type T struct {
	_ cgo.Incomplete
	x int
}

var (
	small [1]T
	big   [4]T
)

// The split store handles a slice directly in a struct, in a nested
// struct, and in a one-element array in different code.

type S1 struct {
	p *int
	s []T
}

type S2 struct {
	p  *int
	in struct{ s []T }
}

type S3 struct {
	p *int
	a [1][]T
}

//go:noinline
func store1(dst *S1, p *int, s []T) { *dst = S1{p, s} }

//go:noinline
func store2(dst *S2, p *int, s []T) { *dst = S2{p, struct{ s []T }{s}} }

//go:noinline
func store3(dst *S3, p *int, s []T) { *dst = S3{p, [1][]T{s}} }

func check(name string, p, wantP *int, s []T) {
	if p != wantP {
		panic(name + ": GC pointer not stored")
	}
	if len(s) != len(big) || cap(s) != len(big) {
		println(name, "len", len(s), "cap", cap(s))
		panic(name + ": slice length or capacity not stored")
	}
	if &s[0] != &big[0] {
		panic(name + ": slice data pointer not stored")
	}
}

func main() {
	p := new(int)
	old := small[:]
	want := big[:]

	d1 := &S1{s: old}
	store1(d1, p, want)
	check("S1", d1.p, p, d1.s)

	d2 := &S2{}
	d2.in.s = old
	store2(d2, p, want)
	check("S2", d2.p, p, d2.in.s)

	d3 := &S3{a: [1][]T{old}}
	store3(d3, p, want)
	check("S3", d3.p, p, d3.a[0])
}
