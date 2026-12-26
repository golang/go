// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"fmt"
	"slices"
)

func each(n int, f func(int)) int {
	for i := range n {
		f(i)
	}
	return n
}

func getPtr(n int, p *[]int) *[]int {
	_ = n
	return p
}

//go:noinline
func returnInlinedCall(n int) (int, []int) {
	var out []int
	return each(n, func(i int) { out = append(out, i+1) }), out
}

//go:noinline
func returnInlinedCallReversed(n int) ([]int, int) {
	var out []int
	return out, each(n, func(i int) { out = append(out, i+1) })
}

//go:noinline
func returnInlinedClosure(n int) (int, []int) {
	var out []int
	return func() int {
		for i := range n {
			out = append(out, i+1)
		}
		return n
	}(), out
}

//go:noinline
func assignListInlinedCall(n int) []int {
	var out []int
	var res []int
	_, res = each(n, func(i int) { out = append(out, i+1) }), out
	return res
}

//go:noinline
func assignLHSInlinedCall(n int) []int {
	var out []int
	var res []int
	*getPtr(each(n, func(i int) { out = append(out, i+1) }), &res) = out
	return res
}

var anIndex int

//go:noinline
func overwrite() int {
	var b [64]int
	for i := range b {
		b[i] = -1
	}
	return b[anIndex]
}

func check(name string, got []int) {
	want := []int{1, 2, 3}
	if !slices.Equal(got, want) {
		panic(fmt.Sprintf("%s: got %v, want %v", name, got, want))
	}
}

func main() {
	_, s1 := returnInlinedCall(3)
	overwrite()
	check("returnInlinedCall", s1)

	s2, _ := returnInlinedCallReversed(3)
	overwrite()
	check("returnInlinedCallReversed", s2)

	_, s3 := returnInlinedClosure(3)
	overwrite()
	check("returnInlinedClosure", s3)

	s4 := assignListInlinedCall(3)
	overwrite()
	check("assignListInlinedCall", s4)

	s5 := assignLHSInlinedCall(3)
	overwrite()
	check("assignLHSInlinedCall", s5)
}
