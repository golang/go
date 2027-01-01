// run

// Copyright 2027 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Generic functions of other packages, generic method values, and
// generic method expressions may be used without instantiation where
// their type arguments are inferred from an element, field, or
// channel element type.

package main

import "cmp"

type T struct{ n int }

func (t T) Add[P ~int](x P) P     { return P(t.n) + x }
func (t *T) Sub[P ~int](x P) P    { return x - P(t.n) }
func (T) Pair[P, Q any](P, Q) int { return 2 }

type Embed struct{ *T }

type Less struct {
	f func(x, y int) bool
}

type Op struct {
	f func(int) int
}

func local[P any](x P) P { return x }

// The element type depends on a type parameter of the enclosing function.
func inGeneric[X ~int](t T, x X) X {
	return []func(X) X{t.Add}[0](x)
}

func eq(got, want int) {
	if got != want {
		println("got", got, "want", want)
		panic("FAIL")
	}
}

func main() {
	t := T{10}
	e := Embed{&t}

	// Functions of another package.
	for _, less := range []func(x, y int) bool{
		[]func(x, y int) bool{cmp.Less}[0],
		[...]func(x, y int) bool{cmp.Less}[0],
		map[int]func(x, y int) bool{0: cmp.Less}[0],
		Less{cmp.Less}.f,
		Less{f: cmp.Less}.f,
		(&Less{f: cmp.Less}).f,
	} {
		if !less(1, 2) || less(2, 1) {
			panic("FAIL: cmp.Less")
		}
	}

	// Method values.
	eq([]func(int) int{t.Add}[0](1), 11)
	eq([]func(int) int{t.Sub}[0](1), -9)
	eq([]func(int) int{e.Add}[0](1), 11)
	eq([]func(int) int{e.Sub}[0](1), -9)
	eq([]func(int, string) int{t.Pair}[0](0, ""), 2)
	eq(map[string]func(int) int{"": t.Add}[""](1), 11)
	eq(Op{t.Add}.f(1), 11)
	eq(Op{f: t.Sub}.f(1), -9)
	eq([][]func(int) int{{t.Add}}[0][0](1), 11)
	eq(inGeneric(t, 1), 11)

	// Method expressions.
	eq([]func(T, int) int{T.Add}[0](t, 1), 11)
	eq([]func(*T, int) int{(*T).Sub}[0](&t, 1), -9)

	// Functions of this package.
	eq([]func(int) int{local}[0](1), 1)
	eq(Op{f: local}.f(1), 1)

	// Channel sends.
	c := make(chan func(int) int, 3)
	c <- t.Add
	c <- local
	select {
	case c <- t.Sub:
	}
	eq((<-c)(1), 11)
	eq((<-c)(1), 1)
	eq((<-c)(1), -9)

	l := make(chan func(x, y int) bool, 1)
	l <- cmp.Less
	if !(<-l)(1, 2) {
		panic("FAIL: cmp.Less")
	}
}
