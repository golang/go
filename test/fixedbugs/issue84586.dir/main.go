// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import "./a"

type T struct{}

func (T) M[P any](x P) P  { return x }
func (*T) N[P any](x P) P { return x }

type E struct{ T }

type S struct{ f func(int) int }

var (
	t T
	e E
)

func generic[X any](x X) X {
	return []func(X) X{t.M}[0](x)
}

func main() {
	for i, f := range []func(int) int{t.M, t.N, e.M, e.N, a.F} {
		if got := f(i); got != i {
			panic(got)
		}
	}

	c := make(chan func(int) int, 3)
	c <- t.M
	c <- a.F
	select {
	case c <- t.N:
	}

	for i, f := range []func(int) int{
		func(x int) int { return []func(T, int) int{T.M}[0](t, x) },
		func(x int) int { return []func(*T, int) int{(*T).N}[0](&t, x) },
		S{t.M}.f,
		S{f: a.F}.f,
		map[string]func(int) int{"": t.M}[""],
		[][]func(int) int{{t.M}}[0][0],
		<-c,
		<-c,
		<-c,
		generic[int],
	} {
		if got := f(i); got != i {
			panic(got)
		}
	}
}
