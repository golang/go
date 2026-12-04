// asmcheck

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// These tests check that a function that uses vectors wider than 128 bits
// clears the upper bits of the vector registers with VZEROUPPER before its
// returns and calls, unless they hold a result or an argument, and that
// other functions are left alone.

//go:build goexperiment.simdstable && amd64

package codegen

import "simd/archsimd"

// Wide vector loop that may execute zero iterations: nothing proves AVX is
// available at the return, so VZEROUPPER needs a run-time AVX check on v1/v2
// and is emitted unconditionally on v3/v4 where GOAMD64 guarantees AVX.
func vzeroupperLoop(dst, a, b []float32) {
	for len(dst) >= 8 && len(a) >= 8 && len(b) >= 8 {
		archsimd.LoadFloat32x8(a).Add(archsimd.LoadFloat32x8(b)).Store(dst)
		dst, a, b = dst[8:], a[8:], b[8:]
	}
	// amd64/v1:`CMPB runtime\.x86HasAVX\(SB\), [$]1` `JNE` `VZEROUPPER`
	// amd64/v2:`CMPB runtime\.x86HasAVX\(SB\), [$]1` `JNE` `VZEROUPPER`
	// amd64/v3:`VZEROUPPER` -`.*x86HasAVX` -`JNE`
	// amd64/v4:`VZEROUPPER` -`.*x86HasAVX` -`JNE`
	return
}

// Unconditional wide vector use: AVX is guaranteed at the return, so
// VZEROUPPER is emitted without a run-time AVX check even on v1/v2.
func vzeroupperKnownAVX(p *[8]int32) {
	x := archsimd.LoadInt32x8Array(p)
	x.Add(x).StoreArray(p)
	// amd64:`VZEROUPPER` -`.*x86HasAVX` -`JNE`
	return
}

// Feature-gated AVX2 dispatch with a scalar fallback. Checks that the AVX2
// path proves AVX and emits a bare VZEROUPPER, while the scalar fallback
// still emits a runtime-checked VZEROUPPER on v1/v2 (since the function uses
// wide vectors, and the fallback can run on a CPU without AVX; on v3+, the
// fallback is dead code).
func vzeroupperDispatch(dst, a []int32) int {
	if archsimd.X86.AVX2() {
		for len(dst) >= 8 && len(a) >= 8 {
			archsimd.LoadInt32x8(a).Add(archsimd.LoadInt32x8(dst)).Store(dst)
			dst, a = dst[8:], a[8:]
		}
		// amd64:`VZEROUPPER` -`.*x86HasAVX`
		return 1
	}
	for i := range min(len(dst), len(a)) {
		dst[i] += a[i]
	}
	// amd64/v1:`CMPB runtime\.x86HasAVX\(SB\), [$]1` `JNE` `VZEROUPPER`
	// amd64/v2:`CMPB runtime\.x86HasAVX\(SB\), [$]1` `JNE` `VZEROUPPER`
	return 0
}

// Returning a wide vector directly in a register: checks that VZEROUPPER is
// omitted before RET so the upper bits of the return register are preserved.
func vzeroupperWideResult(x, y archsimd.Int32x8) archsimd.Int32x8 {
	// amd64:-`VZEROUPPER`
	return x.Add(y)
}

type vzeroupperPair struct {
	n int
	v [1]archsimd.Float64x4
}

// Returning a struct containing a wide vector passed in registers: checks
// that VZEROUPPER is omitted before RET even when the wide vector is nested
// inside an aggregate result.
func vzeroupperWideResultInStruct(p *[4]float64) vzeroupperPair {
	x := archsimd.LoadFloat64x4Array(p)
	// amd64:-`VZEROUPPER`
	return vzeroupperPair{1, [1]archsimd.Float64x4{x.Add(x)}}
}

// Taking a wide vector parameter and returning nothing: checks that
// VZEROUPPER is emitted before RET to clear upper bits for the caller.
func vzeroupperWideArg(x archsimd.Int32x8, p *[8]int32) {
	x.StoreArray(p)
	// amd64:`VZEROUPPER`
	return
}

// Unused wide vector parameter: the caller left the upper bits dirty when
// passing x in a register, so checks that VZEROUPPER is still emitted before
// RET even though the function body never touches x.
func vzeroupperUnusedWideArg(x archsimd.Int32x8) {
	// amd64:`VZEROUPPER`
	return
}

// 128-bit vector operations only: XMM instructions never dirty upper bits,
// so checks that no VZEROUPPER is emitted.
func vzeroupperNarrow(p *[4]int32) archsimd.Int32x4 {
	x := archsimd.LoadInt32x4Array(p)
	x = x.Add(x)
	x.StoreArray(p)
	// amd64:-`VZEROUPPER`
	return x
}

// Scalar floating-point code only: no wide vector registers are used, so
// checks that no VZEROUPPER is emitted.
func vzeroupperScalar(p *[4]float32) float32 {
	s := float32(0)
	for _, v := range p {
		s += v
	}
	// amd64:-`VZEROUPPER`
	return s
}

// Helper callees used by the call-site tests below.

//go:noinline
func vzeroupperWideCallee(x, y archsimd.Int32x8) archsimd.Int32x8 {
	return x.Add(y)
}

//go:noinline
func vzeroupperWideSink(x archsimd.Int32x8, p *[8]int32) {
	x.StoreArray(p)
}

//go:noinline
func vzeroupperWideSource() archsimd.Int32x8 {
	return archsimd.BroadcastInt32x8(1)
}

//go:noinline
func vzeroupperNarrowCallee(x archsimd.Int32x4) archsimd.Int32x4 {
	return x.Add(x)
}

//go:noinline
func vzeroupperScalarCallee(n int) int {
	return n + 1
}

// Call sites in a function that uses wide vectors: checks that VZEROUPPER is
// omitted when passing a wide vector parameter (WideSink, WideCallee) and
// emitted before calls that only return a wide vector (WideSource) or pass
// scalar/128-bit arguments (direct, narrow, closure, and interface calls),
// as well as before RET.
func vzeroupperCalls(p *[8]int32, n int, f func(int) int, i interface{ M(int) int }) int {
	x := archsimd.LoadInt32x8Array(p)
	// The upper bits of the wide parameter are live.
	// amd64:-`VZEROUPPER`
	vzeroupperWideSink(x, p)
	// amd64:-`VZEROUPPER`
	x = vzeroupperWideCallee(x, x)
	// A wide result is no reason to leave the upper bits dirty. The
	// callee may run non-SIMD code before it uses a wide register.
	// amd64:`VZEROUPPER`
	x = x.Add(vzeroupperWideSource())
	// amd64:`VZEROUPPER`
	n = vzeroupperScalarCallee(n)
	// amd64:`VZEROUPPER`
	y := vzeroupperNarrowCallee(x.Lo())
	// amd64:`VZEROUPPER`
	n += f(n)
	// amd64:`VZEROUPPER`
	n += i.M(n)
	x.SetLo(y).StoreArray(p)
	// amd64:`VZEROUPPER`
	return n
}

// Function ending in a call to a scalar callee: checks that VZEROUPPER is
// emitted before the call.
func vzeroupperTailCall(p *[8]int32, n int) int {
	x := archsimd.LoadInt32x8Array(p)
	x.Add(x).StoreArray(p)
	// amd64:`VZEROUPPER`
	return vzeroupperScalarCallee(n)
}

// Panic path (BlockExit) in a function using wide vectors: checks that the
// panic call site omits VZEROUPPER (runtime.gopanic clears on entry), while
// the normal return still emits VZEROUPPER.
func vzeroupperPanic(p *[8]int32, i int) {
	x := archsimd.LoadInt32x8Array(p)
	if i < 0 {
		// amd64:`CALL runtime\.gopanic` -`VZEROUPPER`
		panic("negative")
	}
	x.Add(x).StoreArray(p)
	// amd64:`VZEROUPPER`
	return
}
