// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build goexperiment.simdstable

package pkg

import (
	"runtime"
	"simd"
)

func RecoverInline(dst *any) {
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		panic("unexpected simd sum")
	}
	*dst = recover()
}

//go:noinline
func RecoverNoInline(dst *any) {
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		panic("unexpected simd sum")
	}
	*dst = recover()
}

type Recoverer struct {
	Tag int32
}

//go:noinline
func (r Recoverer) RecoverVal(dst *any) {
	v := simd.BroadcastInt32s(r.Tag)
	if v.ReduceSum() != r.Tag*int32(v.Len()) {
		panic("unexpected simd sum")
	}
	*dst = recover()
}

//go:noinline
func (r *Recoverer) RecoverPtr(dst *any) {
	v := simd.BroadcastInt32s(r.Tag)
	if v.ReduceSum() != r.Tag*int32(v.Len()) {
		panic("unexpected simd sum")
	}
	*dst = recover()
}

//go:noinline
func GenRecover[T any](dst *any, _ T) {
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		panic("unexpected simd sum")
	}
	*dst = recover()
}

type GenRecoverer[T any] struct {
	Tag T
}

//go:noinline
func (g GenRecoverer[T]) RecoverVal(dst *any) {
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		panic("unexpected simd sum")
	}
	_ = g.Tag
	*dst = recover()
}

func CallerNameInline() string {
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		panic("unexpected simd sum")
	}
	pc, _, _, ok := runtime.Caller(1)
	if !ok {
		return ""
	}
	return runtime.FuncForPC(pc).Name()
}

//go:noinline
func CallerNameNoInline() string {
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		panic("unexpected simd sum")
	}
	pc, _, _, ok := runtime.Caller(1)
	if !ok {
		return ""
	}
	return runtime.FuncForPC(pc).Name()
}
