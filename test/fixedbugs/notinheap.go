// errorcheck -+

// Copyright 2016 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test type-checking errors for not-in-heap types.

//go:build cgo

package p

import "runtime/cgo"

type nih struct{ _ cgo.Incomplete }

type embed4 map[nih]int // ERROR "incomplete \(or unallocatable\) map key not allowed"

type embed5 map[int]nih // ERROR "incomplete \(or unallocatable\) map value not allowed"

type emebd6 chan nih // ERROR "chan of incomplete \(or unallocatable\) type not allowed"

type okay1 *nih

type okay2 []nih

type okay3 func(x nih) nih

type okay4 interface {
	f(x nih) nih
}

func f() {
	type embed7 map[nih]int // ERROR "incomplete \(or unallocatable\) map key not allowed"
	type embed8 map[int]nih // ERROR "incomplete \(or unallocatable\) map value not allowed"
	type emebd9 chan nih    // ERROR "chan of incomplete \(or unallocatable\) type not allowed"
}

// Arrays and structs containing a not-in-heap type are not-in-heap.
type nihArray [2]nih
type nihStruct struct {
	x int
	n nih
}

// Variables.

var v1 map[nih]int           // ERROR "incomplete \(or unallocatable\) map key not allowed"
var v2 map[int]nih           // ERROR "incomplete \(or unallocatable\) map value not allowed"
var v3 chan nih              // ERROR "chan of incomplete \(or unallocatable\) type not allowed"
var v4 <-chan nih            // ERROR "chan of incomplete \(or unallocatable\) type not allowed"
var v5 chan<- nih            // ERROR "chan of incomplete \(or unallocatable\) type not allowed"
var v6 map[nih]nih           // ERROR "incomplete \(or unallocatable\) map key not allowed" "incomplete \(or unallocatable\) map value not allowed"
var v7 map[int]nihArray      // ERROR "incomplete \(or unallocatable\) map value not allowed"
var v8 chan nihStruct        // ERROR "chan of incomplete \(or unallocatable\) type not allowed"
var v9 map[[1]nih]int        // ERROR "incomplete \(or unallocatable\) map key not allowed"
var v10 chan struct{ n nih } // ERROR "chan of incomplete \(or unallocatable\) type not allowed"

// Types nested in other types.

type s1 struct {
	m map[int]nih // ERROR "incomplete \(or unallocatable\) map value not allowed"
	c chan nih    // ERROR "chan of incomplete \(or unallocatable\) type not allowed"
}

var n1 []map[nih]int       // ERROR "incomplete \(or unallocatable\) map key not allowed"
var n2 *chan nih           // ERROR "chan of incomplete \(or unallocatable\) type not allowed"
var n3 [2]map[int]nih      // ERROR "incomplete \(or unallocatable\) map value not allowed"
var n4 map[int]chan nih    // ERROR "chan of incomplete \(or unallocatable\) type not allowed"
var n5 map[int]map[int]nih // ERROR "incomplete \(or unallocatable\) map value not allowed"
var n6 chan map[nih]int    // ERROR "incomplete \(or unallocatable\) map key not allowed"
var n7 func(map[int]nih)   // ERROR "incomplete \(or unallocatable\) map value not allowed"
var n8 chan chan nih       // ERROR "chan of incomplete \(or unallocatable\) type not allowed"

type t1 []chan nih              // ERROR "chan of incomplete \(or unallocatable\) type not allowed"
type t2 struct{ m map[nih]int } // ERROR "incomplete \(or unallocatable\) map key not allowed"

// Aliases.

type a1 = map[int]nih // ERROR "incomplete \(or unallocatable\) map value not allowed"
type a2 = chan nih    // ERROR "chan of incomplete \(or unallocatable\) type not allowed"
type a3 = []chan nih  // ERROR "chan of incomplete \(or unallocatable\) type not allowed"

// Signatures.

func f1(m map[int]nih) {} // ERROR "incomplete \(or unallocatable\) map value not allowed"

func f2() chan nih { return nil } // ERROR "chan of incomplete \(or unallocatable\) type not allowed"

func (s1) m1(c ...chan nih) {} // ERROR "chan of incomplete \(or unallocatable\) type not allowed"

type i1 interface {
	m(map[nih]int) // ERROR "incomplete \(or unallocatable\) map key not allowed"
}

// Type parameters and constraints.

type g1[K comparable] map[K]nih // ERROR "incomplete \(or unallocatable\) map value not allowed"

type c1 interface {
	~map[int]nih // ERROR "incomplete \(or unallocatable\) map value not allowed"
}

func f3[C chan nih]() {} // ERROR "chan of incomplete \(or unallocatable\) type not allowed"

// Function bodies.

func f4(x any) {
	var l1 map[int]nih // ERROR "incomplete \(or unallocatable\) map value not allowed"
	_ = l1
	_ = make(map[int]nih)    // ERROR "incomplete \(or unallocatable\) map value not allowed"
	_ = make(chan nih, 1)    // ERROR "chan of incomplete \(or unallocatable\) type not allowed"
	_ = map[nih]int{}        // ERROR "incomplete \(or unallocatable\) map key not allowed"
	_ = map[int]nih(nil)     // ERROR "incomplete \(or unallocatable\) map value not allowed"
	_ = (chan nih)(nil)      // ERROR "chan of incomplete \(or unallocatable\) type not allowed"
	_ = new(map[int]nih)     // ERROR "incomplete \(or unallocatable\) map value not allowed"
	_ = []chan nih{}         // ERROR "chan of incomplete \(or unallocatable\) type not allowed"
	_ = func(map[int]nih) {} // ERROR "incomplete \(or unallocatable\) map value not allowed"
	_, _ = x.(map[int]nih)   // ERROR "incomplete \(or unallocatable\) map value not allowed"
	switch x.(type) {
	case chan nih: // ERROR "chan of incomplete \(or unallocatable\) type not allowed"
	}
	type l2 struct{ c chan nih } // ERROR "chan of incomplete \(or unallocatable\) type not allowed"
	type l3 = map[nih]int        // ERROR "incomplete \(or unallocatable\) map key not allowed"
}

// Maps and channels of types that only refer to a not-in-heap type
// are fine.

var ok1 map[int]*nih
var ok2 chan *nih
var ok3 map[*nih][]nih
var ok4 chan func(nih) nih
var ok5 map[int]struct{ p *nih }
var ok6 chan [2]*nih

type ok7[T any] map[int]T

func ok8[K comparable, V any](m map[K]V, c chan V) {}
