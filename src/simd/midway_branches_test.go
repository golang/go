// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build goexperiment.simdstable

package simd_test

import (
	"iter"
	"simd"
	"slices"
	"testing"
)

// Package-level func vars prevent inlining so calling stackClobber reuses and
// overwrites the stack frame left behind by a previous call.
var stackClobberInner = func(fill uint64) uint64 {
	var buf [64]uint64
	for i := range buf {
		buf[i] = fill
	}
	var idx int
	return buf[idx]
}

var stackClobber = func(fill uint64) uint64 {
	return stackClobberInner(fill)
}

func seqOnce(yield func(int) bool) {
	_ = yield(1)
}

func seqN(n int) iter.Seq[int] {
	return func(yield func(int) bool) {
		for i := range n {
			if !yield(i) {
				return
			}
		}
	}
}

// makeReturnSliceSIMD reproduces the failure mode when midway's DeepCopier
// drops BranchStmt.Target: rangefunc leaves the unlabeled break inside the
// range-over-func loop unrewritten, so after inlining it breaks out of the
// enclosing switch and skips the return statement (and its stack-to-heap slice
// evacuation), returning a slice backed by this function's stack frame.
func makeReturnSliceSIMD(val uint64) (ret []uint64) {
	var v simd.Int32s
	_ = v.Add(v)
	ret = append(ret, val)
	ret = append(ret, val)
	switch {
	default:
		for x := range seqOnce {
			if x == 1 {
				break
			}
		}
		return ret
	}
}

// matchIndicesRef is the scalar reference for matchIndicesSIMD.
func matchIndicesRef(data []int32, target int32) iter.Seq[int] {
	return func(yield func(int) bool) {
		for i, x := range data {
			if x != target {
				continue
			}
			if !yield(i) {
				return
			}
		}
	}
}

// matchIndicesSIMD yields every index i where data[i] == target using a single
// chunked LoadInt32sPart loop. Checking tz >= n ignores zero-padded trailing
// lanes when target == 0, and advancing i = idx + 1 yields the same indices in
// the same order regardless of simd.VectorBits() or emulation.
func matchIndicesSIMD(data []int32, target int32) iter.Seq[int] {
	return func(yield func(int) bool) {
		tv := simd.BroadcastInt32s(target)
	chunkLoop:
		for i := 0; i < len(data); {
			v, n := simd.LoadInt32sPart(data[i:])
			m := v.Equal(tv)
			tz := m.TrailingZeros()
			if m.None() || tz >= n {
				i += n
				continue chunkLoop
			}
			idx := i + tz
			i = idx + 1
			if !yield(idx) {
				break chunkLoop
			}
		}
	}
}

// matrixScanRef and matrixScanSIMD exercise labeled continue/break across a
// switch and a LoadInt32sPart-backed rangefunc iterator, backward goto retry,
// forward goto done, and a named slice return checked after stackClobber.
func matrixScanRef(mat [][]int32, target int32) (coords []int) {
	retries := 1
retry:
	coords = coords[:0]
outer:
	for r, row := range mat {
		switch {
		default:
			for c := range matchIndicesRef(row, target) {
				coords = append(coords, r*100+c)
				if c%3 == 0 {
					continue outer
				}
				if len(coords) >= 3 {
					if retries > 0 {
						retries--
						goto retry
					}
					break outer
				}
			}
			if r == len(mat)-1 {
				goto done
			}
		}
	}
done:
	return
}

func matrixScanSIMD(mat [][]int32, target int32) (coords []int) {
	tv := simd.BroadcastInt32s(target)
	retries := 1
retry:
	coords = coords[:0]
outer:
	for r, row := range mat {
		hasMatch := false
	scan:
		for i := 0; i < len(row); {
			v, n := simd.LoadInt32sPart(row[i:])
			m := v.Equal(tv)
			if m.None() {
				i += n
				continue
			}
			if m.TrailingZeros() < n {
				hasMatch = true
				break scan
			}
			i += n
		}
		if !hasMatch {
			continue outer
		}
		switch {
		default:
			for c := range matchIndicesSIMD(row, target) {
				coords = append(coords, r*100+c)
				if c%3 == 0 {
					continue outer
				}
				if len(coords) >= 3 {
					if retries > 0 {
						retries--
						goto retry
					}
					break outer
				}
			}
			if r == len(mat)-1 {
				goto done
			}
		}
	}
done:
	return
}

// Top-level initializers with rangefunc loops and branch exits:
// initBranchSIMD is a non-SIMD ("boundary") var rewritten via @simdinit
// proxies, while initBranchVec is specialized into per-width SIMD vars.
var (
	initBranchSIMD = func() int {
		v := simd.BroadcastInt32s(10)
		s := 0
	L0:
		switch {
		default:
			for x := range seqN(4) {
				s += x
				if x == 2 {
					break L0
				}
			}
			s += 100
		}
		return s + int(v.ReduceMax())
	}()

	initBranchVec simd.Int32s = func() simd.Int32s {
		v := simd.BroadcastInt32s(1)
		for x := range seqN(4) {
			v = v.Add(simd.BroadcastInt32s(int32(x)))
			if x == 2 {
				break
			}
		}
		return v
	}()
)

func TestMidwayBranchTargets(t *testing.T) {
	const good = uint64(0x12345678)
	const bad = uint64(0xdeadbeef)

	got := makeReturnSliceSIMD(good)
	_ = stackClobber(bad)
	if !slices.Equal(got, []uint64{good, good}) {
		t.Fatalf("makeReturnSliceSIMD returned %#x after stack clobber, want [%#x %#x]", got, good, good)
	}

	if initBranchSIMD != 13 {
		t.Errorf("initBranchSIMD = %d, want 13", initBranchSIMD)
	}
	if got := initBranchVec.ReduceMax(); got != 4 {
		t.Errorf("initBranchVec.ReduceMax() = %d, want 4", got)
	}

	mat := [][]int32{
		{1, 2, 3, 4, 5, 6, 7, 8, 9},
		{0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7},
		{7, 1, 2, 3, 4, 5, 7, 8, 9, 10, 7},
		{2, 7, 7, 2, 7},
	}
	for _, target := range []int32{0, 7, 99} {
		want := matrixScanRef(mat, target)
		_ = stackClobber(bad)
		got := matrixScanSIMD(mat, target)
		_ = stackClobber(bad)
		if !slices.Equal(got, want) {
			t.Errorf("matrixScanSIMD(target=%d) = %v, want %v", target, got, want)
		}
	}

	// Verify rangefunc iterator inside defer and goroutine in a SIMD function.
	ch := make(chan int, 1)
	func() {
		v := simd.BroadcastInt32s(5)
		defer func() {
			s := 0
			switch {
			default:
				for x := range seqN(5) {
					s += x
					if x == 3 {
						break
					}
				}
				ch <- s + int(v.ReduceMax())
			}
		}()
		done := make(chan int, 1)
		go func() {
			g := 0
			for x := range seqN(5) {
				g += x
				if x == 2 {
					break
				}
			}
			done <- g + int(v.ReduceMax())
		}()
		if gv := <-done; gv != 8 {
			t.Errorf("goroutine rangefunc = %d, want 8", gv)
		}
	}()
	if dv := <-ch; dv != 11 {
		t.Errorf("defer rangefunc = %d, want 11", dv)
	}
}
