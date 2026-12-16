// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"fmt"
	"unsafe"
)

type sBool struct {
	a bool
	b [64]byte
}

type sInt8 struct {
	a int8
	b [64]int8
}

type sInt16 struct {
	a int16
	b [32]int16
}

type sInt32 struct {
	a int32
	b [16]int32
}

type sInt64 struct {
	a int64
	b [8]int64
}

type sFloat32 struct {
	a float32
	b [16]float32
}

type sFloat64 struct {
	a float64
	b [8]float64
}

//go:noinline
func loadBool(p *[64]byte) bool {
	if p == nil {
		return false
	}
	*p = [64]byte{}
	return *(*bool)(unsafe.Add(unsafe.Pointer(p), -1))
}

//go:noinline
func loadInt8(p *[64]int8) int8 {
	if p == nil {
		return -1
	}
	*p = [64]int8{}
	return *(*int8)(unsafe.Add(unsafe.Pointer(p), -1))
}

//go:noinline
func loadInt16(p *[32]int16) int16 {
	if p == nil {
		return -1
	}
	*p = [32]int16{}
	return *(*int16)(unsafe.Add(unsafe.Pointer(p), -2))
}

//go:noinline
func loadInt32(p *[16]int32) int32 {
	if p == nil {
		return -1
	}
	*p = [16]int32{}
	return *(*int32)(unsafe.Add(unsafe.Pointer(p), -4))
}

//go:noinline
func loadInt64(p *[8]int64) int64 {
	if p == nil {
		return -1
	}
	*p = [8]int64{}
	return *(*int64)(unsafe.Add(unsafe.Pointer(p), -8))
}

//go:noinline
func loadFloat32(p *[16]float32) float32 {
	if p == nil {
		return -1
	}
	*p = [16]float32{}
	return *(*float32)(unsafe.Add(unsafe.Pointer(p), -4))
}

//go:noinline
func loadFloat64(p *[8]float64) float64 {
	if p == nil {
		return -1
	}
	*p = [8]float64{}
	return *(*float64)(unsafe.Add(unsafe.Pointer(p), -8))
}

//go:noinline
func dseZero(p *[8]int64) {
	if p == nil {
		return
	}
	*(*int64)(unsafe.Add(unsafe.Pointer(p), -8)) = 99
	*p = [8]int64{}
}

//go:noinline
func dseMove(p *[8]int64, v [8]int64) {
	if p == nil {
		return
	}
	*(*int64)(unsafe.Add(unsafe.Pointer(p), -8)) = 99
	*p = v
}

//go:noinline
func moveZeroStore1(src *[8]int64, v int64) sInt64 {
	var res sInt64
	res.a = 11
	if src == nil {
		return res
	}
	*src = [8]int64{}
	*(*int64)(unsafe.Add(unsafe.Pointer(src), -8)) = v
	res.b = *src
	return res
}

//go:noinline
func moveZeroStore2(src *[8]int64, v1, v2 int64) sInt64 {
	var res sInt64
	res.a = 11
	if src == nil {
		return res
	}
	*src = [8]int64{}
	src[0] = v1
	*(*int64)(unsafe.Add(unsafe.Pointer(src), -8)) = v2
	res.b = *src
	return res
}

func main() {
	sb := sBool{a: true}
	if got := loadBool(&sb.b); !got {
		panic(fmt.Sprintf("loadBool = %v, want true", got))
	}
	s8 := sInt8{a: 42}
	if got := loadInt8(&s8.b); got != 42 {
		panic(fmt.Sprintf("loadInt8 = %d, want 42", got))
	}
	s16 := sInt16{a: 42}
	if got := loadInt16(&s16.b); got != 42 {
		panic(fmt.Sprintf("loadInt16 = %d, want 42", got))
	}
	s32 := sInt32{a: 42}
	if got := loadInt32(&s32.b); got != 42 {
		panic(fmt.Sprintf("loadInt32 = %d, want 42", got))
	}
	s64 := sInt64{a: 42}
	if got := loadInt64(&s64.b); got != 42 {
		panic(fmt.Sprintf("loadInt64 = %d, want 42", got))
	}
	sf32 := sFloat32{a: 42}
	if got := loadFloat32(&sf32.b); got != 42 {
		panic(fmt.Sprintf("loadFloat32 = %v, want 42", got))
	}
	sf64 := sFloat64{a: 42}
	if got := loadFloat64(&sf64.b); got != 42 {
		panic(fmt.Sprintf("loadFloat64 = %v, want 42", got))
	}

	sz := sInt64{a: 42}
	dseZero(&sz.b)
	if sz.a != 99 {
		panic(fmt.Sprintf("dseZero: a = %d, want 99", sz.a))
	}

	sm := sInt64{a: 42}
	dseMove(&sm.b, [8]int64{1, 2, 3, 4, 5, 6, 7, 8})
	if sm.a != 99 {
		panic(fmt.Sprintf("dseMove: a = %d, want 99", sm.a))
	}

	sm1 := sInt64{}
	r1 := moveZeroStore1(&sm1.b, 77)
	if r1.a != 11 {
		panic(fmt.Sprintf("moveZeroStore1: res.a = %d, want 11", r1.a))
	}

	sm2 := sInt64{}
	r2 := moveZeroStore2(&sm2.b, 55, 77)
	if r2.a != 11 || r2.b[0] != 55 {
		panic(fmt.Sprintf("moveZeroStore2: res.a = %d, res.b[0] = %d, want 11, 55", r2.a, r2.b[0]))
	}
}
