// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build goexperiment.simdstable && amd64

package simd_test

import (
	"simd/archsimd"
	"testing"
)

// The compiler inserts VZEROUPPER before the calls and returns of functions
// that use 256- or 512-bit vectors. The codegen test
// test/codegen/simd_vzeroupper.go checks where it puts them. These tests
// run code to catch the two ways a misplaced VZEROUPPER breaks a program:
// clearing the upper half of a vector argument or result that is live in a
// register, and executing on a CPU without AVX, where VZEROUPPER faults.

//go:noinline
func vzuScalar(n int) int { return n + 1 }

// vzuAdd takes and returns 256-bit vectors in registers.
//
//go:noinline
func vzuAdd(x, y archsimd.Int32x8) archsimd.Int32x8 { return x.Add(y) }

// vzuCalls passes 256-bit vectors to and from vzuAdd, and keeps them live
// across a call to non-SIMD code.
//
//go:noinline
func vzuCalls(a, b *[8]int32) (out [8]int32, n int) {
	x := archsimd.LoadInt32x8Array(a)
	y := archsimd.LoadInt32x8Array(b)
	n = vzuScalar(1)
	vzuAdd(x, y).StoreArray(&out)
	return out, n
}

func TestVZEROUPPERArgsAndResults(t *testing.T) {
	if !archsimd.X86.AVX2() {
		t.Skip("requires AVX2")
	}
	a := [8]int32{1, 2, 3, 4, 5, 6, 7, 8}
	b := [8]int32{10, 20, 30, 40, 50, 60, 70, 80}
	got, n := vzuCalls(&a, &b)
	var want [8]int32
	for i := range want {
		want[i] = a[i] + b[i]
	}
	checkSlices(t, got[:], want[:])
	if n != 2 {
		t.Errorf("got n = %d, want 2", n)
	}
}

// vzuLoop adds a to dst in 256-bit vectors, as far as whole vectors go.
// Nothing before the loop checks for AVX, so the return after it can run on
// a CPU without AVX, if there are fewer than 8 elements.
//
//go:noinline
func vzuLoop(dst, a []int32) {
	for len(dst) >= 8 && len(a) >= 8 {
		archsimd.LoadInt32x8(dst).Add(archsimd.LoadInt32x8(a)).Store(dst)
		dst, a = dst[8:], a[8:]
	}
}

var vzuHaveAVX2 = archsimd.X86.AVX2()

// vzuDispatch adds a to dst, in 256-bit vectors if the CPU has AVX2. It
// checks a variable, so the compiler can't tell that the vector code runs
// only with AVX2, and the call and return after it run on any CPU.
//
//go:noinline
func vzuDispatch(dst, a []int32) int {
	if vzuHaveAVX2 {
		for len(dst) >= 8 && len(a) >= 8 {
			archsimd.LoadInt32x8(dst).Add(archsimd.LoadInt32x8(a)).Store(dst)
			dst, a = dst[8:], a[8:]
		}
	}
	for i := range min(len(dst), len(a)) {
		dst[i] += a[i]
	}
	return vzuScalar(0)
}

// TestVZEROUPPERWithoutAVX runs functions that contain 256-bit vector code
// but run it only if the CPU supports it. They must not execute VZEROUPPER
// on a CPU without AVX. The test is only interesting on such a CPU, for
// example with
//
//	go test -exec 'qemu-x86_64 -cpu Nehalem' -run VZEROUPPER simd/archsimd/internal/simd_test
//
// That has to be without GOEXPERIMENT=simd, because with it, TestMain skips
// every test on a CPU without AVX.
func TestVZEROUPPERWithoutAVX(t *testing.T) {
	t.Logf("AVX = %v, AVX2 = %v", archsimd.X86.AVX(), archsimd.X86.AVX2())

	const n = 27
	a := make([]int32, n)
	want := make([]int32, n)
	for i := range a {
		a[i] = int32(i + 1)
		want[i] = int32(1000*i) + a[i]
	}
	newDst := func() []int32 {
		dst := make([]int32, n)
		for i := range dst {
			dst[i] = int32(1000 * i)
		}
		return dst
	}

	dst := newDst()
	vzuLoop(dst[:7], a[:7])
	checkSlices(t, dst, newDst())

	dst = newDst()
	if got := vzuDispatch(dst, a); got != 1 {
		t.Errorf("vzuDispatch returned %d, want 1", got)
	}
	checkSlices(t, dst, want)
}
