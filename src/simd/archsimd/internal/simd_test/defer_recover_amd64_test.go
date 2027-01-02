// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build goexperiment.simdstable && amd64

package simd_test

import (
	"simd/archsimd"
	"testing"
)

//go:noinline
func deferRecover256(p *[8]int32, i int) (r archsimd.Int32x8) {
	defer func() {
		recover()
		r = r.Add(r)
	}()
	r = archsimd.LoadInt32x8Array(p)
	r = r.Add(archsimd.BroadcastInt32x8(p[i]))
	return r
}

// TestDeferRecoverWideResult checks that open-coded defer recovery reloads
// a wide SIMD register result at its full width (Y0, not X0).
// Regression test for go.dev/issue/83708.
func TestDeferRecoverWideResult(t *testing.T) {
	if !archsimd.X86.AVX2() {
		t.Skip("requires AVX2")
	}
	in := [8]int32{1, 2, 3, 4, 5, 6, 7, 8}
	want := [8]int32{2, 4, 6, 8, 10, 12, 14, 16}
	var got [8]int32
	deferRecover256(&in, len(in)).StoreArray(&got)
	checkSlices(t, got[:], want[:])
}
