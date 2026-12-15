// run -gcflags=-clobberdead

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"runtime"
	"strings"
)

//go:noinline
func use(string) {}

//go:noinline
func seed() string { return strings.Repeat("r", 36) }

//go:noinline
func churn() {
	runtime.GC()
	for range 200 {
		_ = strings.Repeat("x", 36)
	}
	runtime.GC()
}

//go:noinline
func f(i, j int) string {
	var a [2][2][2]string
	a[1][1][0], a[1][1][1] = "x", "y"
	use(a[1][i][j])
	return a[1][i][j]
}

//go:noinline
func g(a [2][2]string, i, j int) string {
	use(a[i][j])
	return a[i][j]
}

//go:noinline
func h(i, j, k int) string {
	var a [2][2][2]string
	a[1][1][0], a[1][1][1] = seed(), seed()
	use(a[i][0][0])
	use(a[i][j][0])
	use(a[i][j][k])
	churn()
	return a[i][j][k]
}

//go:noinline
func p(a [2][2][2]string, i, j, k int) string {
	use(a[i][0][0])
	use(a[i][j][0])
	use(a[i][j][k])
	churn()
	return a[i][j][k]
}

func main() {
	if s := f(1, 1); s != "y" {
		panic("f: " + s)
	}
	if s := g([2][2]string{{"w", "x"}, {"y", "z"}}, 1, 1); s != "z" {
		panic("g: " + s)
	}
	want := strings.Repeat("r", 36)
	for n := range 50 {
		if s := h(1, 1, n%2); s != want {
			panic("h: " + s)
		}
		var a [2][2][2]string
		a[1][1][0], a[1][1][1] = seed(), seed()
		if s := p(a, 1, 1, n%2); s != want {
			panic("p: " + s)
		}
	}
}
