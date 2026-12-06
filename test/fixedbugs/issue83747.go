// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Check that the function value and interface receiver of a call
// statement in a testing.B.Loop body are evaluated before its arguments.

package main

import (
	"flag"
	"fmt"
	"slices"
	"testing"
)

var order []string

func record(s string) { order = append(order, s) }

func fn() func(int) { record("fn"); return func(int) {} }

func variadic() func(...int) { record("fn"); return func(...int) {} }

func arg() int { record("arg"); return 0 }

type I interface{ M(int) }

type T struct{}

func (T) M(int) {}

func iface() I { record("iface"); return T{} }

func argAfterRecv[E any](ch chan E) int {
	if len(ch) == 0 {
		record("empty")
	} else {
		record("nonempty")
	}
	return 0
}

func check(expr string, want ...string) {
	if !slices.Equal(order, want) {
		panic(fmt.Sprintf("%s evaluated as %v, want %v", expr, order, want))
	}
}

func main() {
	testing.Init()
	if err := flag.Set("test.benchtime", "1x"); err != nil {
		panic(err)
	}
	fch := make(chan func(int), 1)
	ich := make(chan I, 1)
	ran := false
	testing.Benchmark(func(b *testing.B) {
		for b.Loop() {
			ran = true

			order = nil
			fn()(arg())
			check("fn()(arg())", "fn", "arg")

			order = nil
			variadic()(arg(), arg())
			check("variadic()(arg(), arg())", "fn", "arg", "arg")

			order = nil
			iface().M(arg())
			check("iface().M(arg())", "iface", "arg")

			order = nil
			fch <- func(int) {}
			(<-fch)(argAfterRecv(fch))
			check("(<-fch)(argAfterRecv(fch))", "empty")

			order = nil
			ich <- T{}
			(<-ich).M(argAfterRecv(ich))
			check("(<-ich).M(argAfterRecv(ich))", "empty")
		}
	})
	if !ran {
		panic("loop body did not run")
	}
}
