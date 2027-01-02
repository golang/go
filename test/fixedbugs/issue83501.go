// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Issue 83501: an in-place append wrote the new length to the
// destination before storing the new element, and the element store
// could overwrite the destination when the destination is one of the
// slice's own elements.

package main

type S []S

type T struct {
	n int
	s []T
}

type A [1][]A

type E struct {
	n int
	s []E
}

type L []E

//go:noinline
func check(what string, gotLen, gotCap, wantLen, wantCap int) {
	if gotLen != wantLen || gotCap != wantCap {
		panic(what + ": wrong len or cap")
	}
}

func main() {
	s := make(S, 2)
	s[1] = s[:1]
	s[1] = append(s[1], nil)
	check("S nil element", len(s[1]), cap(s[1]), 2, 2)

	s = make(S, 2)
	s[0] = s[:1]
	s[1] = s[:1]
	s[1] = append(s[1], s[0])
	check("S non-nil element", len(s[1]), cap(s[1]), 2, 2)

	s = make(S, 2)
	s[1] = s[:1]
	p := &s[1]
	*p = append(*p, nil)
	check("S through pointer", len(s[1]), cap(s[1]), 2, 2)

	t := make([]T, 2)
	t[1].s = t[:1]
	t[1].s = append(t[1].s, T{})
	check("struct field", len(t[1].s), cap(t[1].s), 2, 2)

	a := make([]A, 2)
	a[1][0] = a[:1]
	a[1][0] = append(a[1][0], A{})
	check("array element", len(a[1][0]), cap(a[1][0]), 2, 2)

	// A slice of a named type stored in a field of an unnamed slice type.
	e := make([]E, 2)
	e[1].s = e[:1]
	l := (*L)(&e[1].s)
	*l = append(*l, E{})
	check("named slice type", len(e[1].s), cap(e[1].s), 2, 2)
}
