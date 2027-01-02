// errorcheck -+

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test that a value of not-in-heap type cannot be converted to an
// interface, explicitly or implicitly. The conversion makes a copy
// of the value for the interface to hold.

//go:build cgo

package p

import "runtime/cgo"

type nih struct {
	_ cgo.Incomplete
	x int
}

// A value receiver of not-in-heap type is not allowed either, but that
// is reported after type checking, which the errors below stop. The
// method makes nih implement I.
func (nih) M() {}

type nihArray [2]nih

type nihEmpty struct{ _ cgo.Incomplete }

type I interface{ M() }

var (
	x  nih
	xa nihArray
	xe nihEmpty
)

// Package-level initializers.

var g1 any = x                   // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
var g2 I = x                     // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
var g3 = any(xa)                 // ERROR "nihArray is incomplete \(or unallocatable\); conversion to interface disallowed"
var g4 any = xe                  // ERROR "nihEmpty is incomplete \(or unallocatable\); conversion to interface disallowed"
var g5 = []any{1, x}             // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
var g6 = map[any]int{x: 1}       // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
var g7 = map[int]I{1: x}         // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
var g8 = struct{ a any }{x}      // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
var g9 any = struct{ n nih }{}.n // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"

func take(a any) {}

func takeMany(as ...any) {}

func result(p *nih) any {
	return *p // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
}

func results(p *nih) (int, I) {
	return 1, *p // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
}

func f(p *nih, i any, c chan any, m map[any]int, s []any) {
	i = *p       // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
	_ = any(*p)  // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
	_ = I(*p)    // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
	var j I = *p // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
	_ = j
	take(*p)          // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
	takeMany(1, *p)   // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
	go take(*p)       // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
	defer take(*p)    // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
	c <- *p           // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
	m[*p] = 1         // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
	_ = m[*p]         // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
	delete(m, *p)     // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
	s[0] = *p         // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
	s = append(s, *p) // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
	_ = i == *p       // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
	_ = *p != i       // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
	switch i {
	case *p: // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
	}
	i, _ = *p, 1 // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
	panic(*p)    // ERROR "nih is incomplete \(or unallocatable\); conversion to interface disallowed"
}

// A pointer to a not-in-heap value can be converted to an interface,
// and a not-in-heap value can be copied and compared in place.

func ok(p, q *nih, i any, s []any) {
	i = p
	var j I = p
	_ = j
	take(p)
	takeMany(p, q)
	s[0] = p
	_ = i == p
	_ = []any{p, []nih(nil), [2]*nih{}}

	*p = *q
	x = *p
	*p = x
	*p = nih{}
	_ = *p == *q
	_ = *p == x
	xa[0] = *p
	p.x = q.x
}
