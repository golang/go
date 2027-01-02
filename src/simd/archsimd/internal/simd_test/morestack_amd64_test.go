// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build goexperiment.simdstable && amd64

package simd_test

import (
	"runtime"
	"simd/archsimd"
	"testing"
)

// The prologue of a function that takes a 256-bit vector in a register
// clears the upper bits of the vector registers before it calls morestack
// to grow the stack. It is safe only because it first spills the register
// arguments, and reloads them in full afterwards. TestMorestackWideArg
// checks that the vector argument survives: if the VZEROUPPER came before
// the spill, or the reload didn't restore all 256 bits, the upper half of
// the argument would be lost.
//
// morestackWide is the function under test. Its large frame makes each
// level of recursion use a lot of stack, so recursing in a new goroutine,
// whose stack starts small, makes the stack grow at several depths, each
// time calling morestack with x in a register. Each level adds 1 to every
// lane of x, so the result shows whether any lane was lost on the way.
//
//go:noinline
func morestackWide(x archsimd.Int32x8, n int) archsimd.Int32x8 {
	// Grow the stack quickly.
	var pad [512]byte
	runtime.KeepAlive(&pad)
	if n == 0 {
		return x
	}
	return morestackWide(x.Add(archsimd.BroadcastInt32x8(1)), n-1)
}

func TestMorestackWideArg(t *testing.T) {
	if !archsimd.X86.AVX2() {
		t.Skip("requires AVX2")
	}
	const depth = 200
	// Construct the test input vector and the expected output vector.
	var in, got, want [8]int32
	for i := range in {
		in[i] = int32(1000*i + 1)
		want[i] = in[i] + depth
	}
	done := make(chan struct{})
	go func() {
		defer close(done)
		morestackWide(archsimd.LoadInt32x8Array(&in), depth).StoreArray(&got)
	}()
	<-done
	checkSlices(t, got[:], want[:])
}
