// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build amd64 && goexperiment.simd

package boundary

import (
	"simd/archsimd"
	"strings"
	"testing"
)

// Keep the return boundary. Only an integer result crosses it, so clearing
// the upper register bits before returning would be safe.
//
//go:noinline
func zeroMask32(p *[32]byte) uint32 {
	return archsimd.LoadUint8x32Array(p).Equal(archsimd.Uint8x32{}).ToBits()
}

//go:noinline
func scalarIndex(s string, target byte) int {
	for i := 0; i < len(s); i++ {
		if s[i] == target {
			return i
		}
	}
	return -1
}

// Run from the repository root on amd64:
//
//	GOEXPERIMENT=simd GOAMD64=v1 go test -cpu=1 -count=10 -bench=AVX2Boundary -benchmem logos-doc/measurements/avx2-sse/boundary_amd64_test.go
//
// On Go 1.27 the 24-byte IndexByte path uses legacy SSE. Compare each
// consumer with and without the explicit clear on the same CPU. Check the
// generated instructions before attributing a difference to the transition.
func BenchmarkAVX2Boundary(b *testing.B) {
	if !archsimd.X86.AVX2() {
		b.Skip("requires AVX2")
	}
	input := [32]byte{1}
	const text = "abcdefghijklmnopqrstuvw\xfe"
	const target = 0xfe // Low byte of the zero mask for input.
	mask := zeroMask32(&input)
	archsimd.ClearAVXUpperBits()
	if mask != 0xfffffffe || strings.IndexByte(text, target) != 23 || scalarIndex(text, target) != 23 {
		b.Fatal("unexpected mask or byte index")
	}

	b.Run("MaskOnly", func(b *testing.B) {
		for b.Loop() {
			zeroMask32(&input)
		}
	})
	b.Run("IndexByteOnly", func(b *testing.B) {
		for b.Loop() {
			strings.IndexByte(text, target)
		}
	})
	b.Run("Scalar/Default", func(b *testing.B) {
		for b.Loop() {
			m := zeroMask32(&input)
			scalarIndex(text, byte(m))
		}
	})
	b.Run("Scalar/Clear", func(b *testing.B) {
		for b.Loop() {
			m := zeroMask32(&input)
			archsimd.ClearAVXUpperBits()
			scalarIndex(text, byte(m))
		}
	})
	b.Run("IndexByte/Default", func(b *testing.B) {
		for b.Loop() {
			m := zeroMask32(&input)
			strings.IndexByte(text, byte(m))
		}
	})
	b.Run("IndexByte/Clear", func(b *testing.B) {
		for b.Loop() {
			m := zeroMask32(&input)
			archsimd.ClearAVXUpperBits()
			strings.IndexByte(text, byte(m))
		}
	})
}
