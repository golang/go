// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build goexperiment.simdstable

package simd_test

import (
	"math"
	"runtime"
	"simd"
	"testing"
)

//go:noinline
func mulAdd(A, B, C simd.Float32s) simd.Float32s {
	return A.MulAdd(B, C)
}

func TestMulAdd(t *testing.T) {
	a := []float32{2, 3, 5, 7}
	b := []float32{11, 13, 17, 19}
	c := []float32{23, 29, 31, 37}

	A, _ := simd.LoadFloat32sPart(a)
	B, _ := simd.LoadFloat32sPart(b)
	C, _ := simd.LoadFloat32sPart(c)

	D := mulAdd(A, B, C)
	d := make([]float32, 4)

	D.StorePart(d)

	if d[0] != a[0]*b[0]+c[0] {
		t.Errorf("MulAdd test failed, expected %f, got %f", a[0]*b[0]+c[0], d[0])
	}
}

//go:noinline
func mulAdd64(A, B, C simd.Float64s) simd.Float64s {
	return A.MulAdd(B, C)
}

func TestMulAddFused(t *testing.T) {
	if runtime.GOARCH == "wasm" && !simd.Emulated() {
		t.Skip("wasm hardware SIMD rounds x*y before adding z")
	}

	// Lanes test both double rounding (exact product differs after rounding)
	// and intermediate overflow avoidance across all vector lanes.
	a32 := []float32{1 + 0x1p-23, 3e38, 1 + 0x1p-23, 3e38}
	b32 := []float32{1 + 0x1p-23, 2, 1 + 0x1p-23, 2}
	c32 := []float32{-(1 + 0x1p-22), -3e38, -(1 + 0x1p-22), -3e38}
	want32 := []float32{0x1p-46, 3e38, 0x1p-46, 3e38}

	A32, _ := simd.LoadFloat32sPart(a32)
	B32, _ := simd.LoadFloat32sPart(b32)
	C32, _ := simd.LoadFloat32sPart(c32)
	got32 := make([]float32, 4)
	mulAdd(A32, B32, C32).StorePart(got32)
	for i := range got32 {
		if got32[i] != want32[i] || math.IsInf(float64(got32[i]), 0) {
			t.Errorf("Float32s.MulAdd lane %d = %g, want %g", i, got32[i], want32[i])
		}
	}

	a64 := []float64{1 + 0x1p-52, 1e308}
	b64 := []float64{1 + 0x1p-52, 2}
	c64 := []float64{-(1 + 0x1p-51), -1e308}
	want64 := []float64{0x1p-104, 1e308}

	A64, _ := simd.LoadFloat64sPart(a64)
	B64, _ := simd.LoadFloat64sPart(b64)
	C64, _ := simd.LoadFloat64sPart(c64)
	got64 := make([]float64, 2)
	mulAdd64(A64, B64, C64).StorePart(got64)
	for i := range got64 {
		if got64[i] != want64[i] || math.IsInf(got64[i], 0) {
			t.Errorf("Float64s.MulAdd lane %d = %g, want %g", i, got64[i], want64[i])
		}
	}
}
