// run

//go:build goexperiment.simdstable

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Issue 83803: recover() returned nil in a deferred function rewritten with
// a SIMD dispatcher because the dispatcher frame was not marked as a wrapper.

package main

import (
	"fmt"
	"simd"
)

func mustRecoverInline(dst *any) {
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		panic("bad simd sum")
	}
	*dst = recover()
}

//go:noinline
func mustRecoverNoInline(dst *any) {
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		panic("bad simd sum")
	}
	*dst = recover()
}

type simdType struct{}

//go:noinline
func (simdType) recoverMethod(dst *any) {
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		panic("bad simd sum")
	}
	*dst = recover()
}

//go:noinline
func genRecover[T any](dst *any, _ T) {
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		panic("bad simd sum")
	}
	*dst = recover()
}

func check(name string, got, want any) {
	if got != want {
		panic(fmt.Sprintf("%s: got %v, want %v", name, got, want))
	}
}

func main() {
	// Direct deferred SIMD boundary functions (inlinable and noinline).
	var got any
	func() {
		defer mustRecoverInline(&got)
		panic("inline")
	}()
	check("inline", got, "inline")

	got = nil
	func() {
		defer mustRecoverNoInline(&got)
		panic("noinline")
	}()
	check("noinline", got, "noinline")

	// Deferred SIMD method (value and pointer-wrapped receiver).
	var s simdType
	got = nil
	func() {
		defer s.recoverMethod(&got)
		panic("method")
	}()
	check("method", got, "method")

	got = nil
	func() {
		defer (&s).recoverMethod(&got)
		panic("ptr-method")
	}()
	check("ptr-method", got, "ptr-method")

	// Deferred generic SIMD boundary function.
	got = nil
	func() {
		defer genRecover(&got, 42)
		panic("generic")
	}()
	check("generic", got, "generic")

	// Nested call inside another deferred function must NOT recover.
	var outer, inner any
	func() {
		defer func() {
			outer = recover()
		}()
		defer func() {
			mustRecoverNoInline(&inner)
		}()
		panic("nested")
	}()
	check("nested inner", inner, nil)
	check("nested outer", outer, "nested")
}
