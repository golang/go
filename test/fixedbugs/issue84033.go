// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Issue 84033: boolean equality, inequality, and negation on riscv64 must
// ignore bits above the low byte of a bool register.

package main

import (
	"fmt"
	"reflect"
)

//go:noinline
func checkEqB(next func() bool, want bool) bool {
	b := next()
	return b == want
}

//go:noinline
func checkNeqB(next func() bool, want bool) bool {
	b := next()
	return b != want
}

//go:noinline
func checkNot(next func() bool) bool {
	b := next()
	return !b
}

//go:noinline
func dirtyStack() byte {
	var buf [256]byte
	for i := range buf {
		buf[i] = 0xaa
	}
	return buf[0]
}

var sink byte

func makeBoolFunc(v bool) func() bool {
	return reflect.MakeFunc(reflect.TypeOf((func() bool)(nil)), func(_ []reflect.Value) []reflect.Value {
		sink = dirtyStack()
		return []reflect.Value{reflect.ValueOf(v)}
	}).Interface().(func() bool)
}

func main() {
	for _, b := range []bool{false, true} {
		next := makeBoolFunc(b)
		if got, want := checkNot(next), !b; got != want {
			panic(fmt.Sprintf("checkNot(%v) = %v, want %v", b, got, want))
		}
		for _, other := range []bool{false, true} {
			if got, want := checkEqB(next, other), b == other; got != want {
				panic(fmt.Sprintf("checkEqB(%v, %v) = %v, want %v", b, other, got, want))
			}
			if got, want := checkNeqB(next, other), b != other; got != want {
				panic(fmt.Sprintf("checkNeqB(%v, %v) = %v, want %v", b, other, got, want))
			}
		}
	}
}
