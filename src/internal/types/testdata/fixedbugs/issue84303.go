// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package p

import "unsafe"

type T[P any] struct{}

func (T[P]) m /* ERROR "invalid cycle in declaration: m refers to itself" */ ([unsafe.Sizeof(T[int]{}.m)]int) {}

func (*T[P]) p /* ERROR "invalid cycle in declaration: p refers to itself" */ ([unsafe.Sizeof((&T[int]{}).p)]int) {}

func (T[P]) x /* ERROR "invalid cycle in declaration: x refers to itself" */ ([unsafe.Sizeof(T[int].x)]int) {}

// Uses of the methods must not lead to follow-on errors.
func _() {
	T[int]{}.m([unsafe.Sizeof(uintptr(0))]int{})
	new(T[int]).p([unsafe.Sizeof(uintptr(0))]int{})
}

// This cycle is valid because it goes through a type declaration.
// Checking B first means that A refers to V[int].m while V.m is
// still being set up.
type V[P any] struct{}

type B [unsafe.Sizeof(V[int]{}.m)]int
type A [unsafe.Sizeof(V[int]{}.m)]int

func (V[P]) m(A) P { panic(0) }

func _() {
	var _ int = V[int]{}.m(A{})
	V[int]{}.m(0 /* ERROR "cannot use 0" */ )
}
