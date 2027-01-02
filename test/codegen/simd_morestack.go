// asmcheck

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// These tests check that a function that takes a vector wider than 128
// bits in a register clears the upper bits of the vector registers before
// it calls morestack, and that other functions don't.

//go:build goexperiment.simdstable && amd64

package codegen

import "simd/archsimd"

//go:noinline
func morestackCallee(p *[8]int32) { p[0]++ }

// The prologue spills x, then clears the upper bits, then calls morestack.
// No check for AVX is needed: spilling x already needed it.
//
// amd64:`VMOVDQU Y0, ` `VZEROUPPER` `CALL runtime\.morestack` -`x86HasAVX`
func morestackWideArg(x archsimd.Int32x8, p *[8]int32) {
	morestackCallee(p)
	x.StoreArray(p)
}

// amd64:`VMOVDQU64 Z0, ` `VZEROUPPER` `CALL runtime\.morestack`
func morestackWideArg512(x archsimd.Int32x16, p *[16]int32) {
	morestackCallee((*[8]int32)(p[:8]))
	x.StoreArray(p)
}

// A 128-bit vector argument doesn't use the upper bits.
//
// amd64:`CALL runtime\.morestack` -`VZEROUPPER`
func morestackNarrowArg(x archsimd.Int32x4, p *[8]int32) {
	morestackCallee(p)
	x.StoreArray((*[4]int32)(p[:4]))
}

// amd64:`CALL runtime\.morestack` -`VZEROUPPER`
func morestackScalarArgs(p *[8]int32, f float64) {
	morestackCallee(p)
	p[1] = int32(f)
}
