// errorcheck -+

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test that slice literals of not-in-heap types are rejected, including
// the slice that holds the arguments of a variadic call. Each allocates
// a backing array of the element type, as make does.

//go:build cgo

package p

import "runtime/cgo"

type nih struct {
	_ cgo.Incomplete
	x int
}

type nihArray [2]nih

var x nih
var xa nihArray

// Package-level slice literals.

var g1 = []nih{}                    // ERROR "nih can't be allocated in Go; it is incomplete \(or unallocatable\)"
var g2 = []nih{{x: 1}, {x: 2}}      // ERROR "nih can't be allocated in Go; it is incomplete \(or unallocatable\)"
var g3 = []nihArray{}               // ERROR "nihArray can't be allocated in Go; it is incomplete \(or unallocatable\)"
var g4 = [][]nih{{}}                // ERROR "nih can't be allocated in Go; it is incomplete \(or unallocatable\)"
var g5 = &[]nih{}                   // ERROR "nih can't be allocated in Go; it is incomplete \(or unallocatable\)"
var g6 = struct{ s []nih }{[]nih{}} // ERROR "nih can't be allocated in Go; it is incomplete \(or unallocatable\)"
var g7 = []struct{ n nih }{}        // ERROR "struct { n nih } can't be allocated in Go; it is incomplete \(or unallocatable\)"

func variadic(ns ...nih) {}

func variadicArray(i int, ns ...nihArray) {}

func variadicPtr(ps ...*nih) {}

type T struct{}

func (T) method(ns ...nih) {}

type I interface {
	method(ns ...nih)
}

func f(p *nih, s []nih, i I) {
	_ = []nih{}     // ERROR "nih can't be allocated in Go; it is incomplete \(or unallocatable\)"
	_ = []nih{*p}   // ERROR "nih can't be allocated in Go; it is incomplete \(or unallocatable\)"
	_ = []nih{3: x} // ERROR "nih can't be allocated in Go; it is incomplete \(or unallocatable\)"
	s = []nih{x, x} // ERROR "nih can't be allocated in Go; it is incomplete \(or unallocatable\)"

	// The arguments of a variadic call are passed in a new slice.
	variadic(*p)          // ERROR "nih can't be allocated in Go; it is incomplete \(or unallocatable\)"
	variadic(x, x)        // ERROR "nih can't be allocated in Go; it is incomplete \(or unallocatable\)"
	variadicArray(1, xa)  // ERROR "nihArray can't be allocated in Go; it is incomplete \(or unallocatable\)"
	T{}.method(x)         // ERROR "nih can't be allocated in Go; it is incomplete \(or unallocatable\)"
	i.method(x)           // ERROR "nih can't be allocated in Go; it is incomplete \(or unallocatable\)"
	go variadic(x)        // ERROR "nih can't be allocated in Go; it is incomplete \(or unallocatable\)"
	defer variadic(x)     // ERROR "nih can't be allocated in Go; it is incomplete \(or unallocatable\)"
	func(ns ...nih) {}(x) // ERROR "nih can't be allocated in Go; it is incomplete \(or unallocatable\)"

	// These allocate nothing of a not-in-heap type.
	variadic()
	variadic(s...)
	variadicPtr(p, &x)
	i.method()
	_ = []*nih{p, &x}
	_ = [][]nih{s, s[:1]}
	_ = xa[:]
	var z []nih
	_ = z
}
