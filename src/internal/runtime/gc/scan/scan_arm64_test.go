// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build arm64

package scan_test

import (
	"internal/goarch"
	"internal/runtime/gc"
	"internal/runtime/gc/scan"
	"math/rand/v2"
	"slices"
	"testing"
	"unsafe"
)

func TestScanSpanPackedARM64(t *testing.T) {
	testScanSpanPacked(t, scan.ScanSpanPackedARM64)
}

func TestScanSpanPackedARM64WithNil(t *testing.T) {
	mem, free := makeMem(t, 1)
	defer free()
	rnd := rand.New(rand.NewPCG(99, 99))
	for i := range mem {
		if rnd.IntN(3) == 0 {
			mem[i] = 0
		} else {
			mem[i] = uintptr(int(gc.PageSize) + i + 1)
		}
	}
	var ptrs gc.PtrMask
	for i := range ptrs {
		ptrs[i] = uintptr(rnd.Uint64())
	}
	bufF := make([]uintptr, gc.PageWords)
	bufR := make([]uintptr, gc.PageWords)
	for sc := 1; sc < gc.NumSizeClasses && gc.SizeClassToSize[sc] <= gc.MinSizeForMallocHeader; sc++ {
		var objs gc.ObjMask
		nObj := gc.PageSize / int(gc.SizeClassToSize[sc])
		for i := range nObj {
			if rnd.IntN(2) == 0 {
				objs[i/goarch.PtrBits] |= 1 << (i % goarch.PtrBits)
			}
		}
		nF := scan.ScanSpanPackedARM64(unsafe.Pointer(&mem[0]), &bufF[0], &objs, uintptr(sc), &ptrs)
		nR := scan.ScanSpanPackedReference(unsafe.Pointer(&mem[0]), &bufR[0], &objs, uintptr(sc), &ptrs)
		if nF != nR || !slices.Equal(bufF[:nF], bufR[:nR]) {
			t.Fatalf("sc=%d: got count=%d, want count=%d", sc, nF, nR)
		}
	}
}

func TestScanSpanPackedARM64Branches(t *testing.T) {
	const canary = uintptr(0xdeadbeefcafebabe)

	mem, free := makeMem(t, 1)
	defer free()

	guardedBuf := make([]uintptr, 2+gc.PageWords+2)
	bufF := guardedBuf[2 : 2+gc.PageWords]
	bufR := make([]uintptr, gc.PageWords)

	check := func(label string, sc int, objs *gc.ObjMask, ptrs *gc.PtrMask) {
		t.Helper()
		guardedBuf[0], guardedBuf[1] = canary, canary
		guardedBuf[2+gc.PageWords], guardedBuf[3+gc.PageWords] = canary, canary
		nF := scan.ScanSpanPackedARM64(unsafe.Pointer(&mem[0]), &bufF[0], objs, uintptr(sc), ptrs)
		nR := scan.ScanSpanPackedReference(unsafe.Pointer(&mem[0]), &bufR[0], objs, uintptr(sc), ptrs)
		if nF != nR || !slices.Equal(bufF[:nF], bufR[:nR]) {
			t.Fatalf("%s (sc=%d): got count=%d, want count=%d", label, sc, nF, nR)
		}
		if guardedBuf[0] != canary || guardedBuf[1] != canary ||
			guardedBuf[2+gc.PageWords] != canary || guardedBuf[3+gc.PageWords] != canary {
			t.Fatalf("%s (sc=%d): out-of-bounds write corrupted bufp canary", label, sc)
		}
	}

	var allPtrs, zeroPtrs gc.PtrMask
	for i := range allPtrs {
		allPtrs[i] = ^uintptr(0)
	}

	for i := range mem {
		mem[i] = uintptr(int(gc.PageSize) + i + 1)
	}
	for sc := 1; sc < gc.NumSizeClasses && gc.SizeClassToSize[sc] <= gc.MinSizeForMallocHeader; sc++ {
		var emptyObjs, dirtyTailObjs, fullObjs gc.ObjMask
		nObj := gc.PageSize / int(gc.SizeClassToSize[sc])
		for i := nObj; i < len(dirtyTailObjs)*goarch.PtrBits; i++ {
			dirtyTailObjs[i/goarch.PtrBits] |= 1 << (i % goarch.PtrBits)
		}
		for i := range nObj {
			fullObjs[i/goarch.PtrBits] |= 1 << (i % goarch.PtrBits)
		}
		if got := scan.ScanSpanPackedARM64(unsafe.Pointer(&mem[0]), nil, &emptyObjs, uintptr(sc), &allPtrs); got != 0 {
			t.Fatalf("empty nil-bufp (sc=%d): got %d, want 0", sc, got)
		}
		check("empty", sc, &emptyObjs, &allPtrs)
		if got := scan.ScanSpanPackedARM64(unsafe.Pointer(&mem[0]), &bufF[0], &dirtyTailObjs, uintptr(sc), &allPtrs); got != 0 {
			t.Fatalf("dirtyTailOnly (sc=%d): got %d, want 0", sc, got)
		}
		check("vcntZero", sc, &fullObjs, &zeroPtrs)
		check("fullPageNoNil", sc, &fullObjs, &allPtrs)
	}

	for _, tc := range []struct {
		sc     int
		counts []int
	}{
		{1, []int{1, 319, 320, gc.PageWords}},
		{2, []int{1, 319, 320, gc.PageWords}},
		{3, []int{1, 319, 320, 1023}},
		{4, []int{1, 79, 80, gc.PageWords}},
		{5, []int{1, 79, 80, 1020}},
		{6, []int{1, 79, 80, gc.PageWords}},
		{int(gc.SizeToSizeClass8[gc.MinSizeForMallocHeader/gc.SmallSizeDiv]), []int{1, 79, 80, gc.PageWords}},
	} {
		nObj := gc.PageSize / int(gc.SizeClassToSize[tc.sc])
		var allObjs gc.ObjMask
		for i := range nObj {
			allObjs[i/goarch.PtrBits] |= 1 << (i % goarch.PtrBits)
		}
		for _, targetActive := range tc.counts {
			var ptrs gc.PtrMask
			for w := range targetActive {
				ptrs[w/goarch.PtrBits] |= 1 << (w % goarch.PtrBits)
			}
			for i := range mem {
				mem[i] = uintptr(0x10000 + i)
			}
			check("thresholdNoNil", tc.sc, &allObjs, &ptrs)

			mem[targetActive-1] = 0
			check("thresholdOneNil", tc.sc, &allObjs, &ptrs)

			for i := range mem {
				mem[i] = 0
			}
			check("thresholdAllNil", tc.sc, &allObjs, &ptrs)
		}
	}

	// Exhaustively exercise all 15 non-zero 32B frame masks (0x1..0xf) inside
	// dense_init (both pair_frame_loop and odd-count tail_frame), including
	// chunks where the sole nil pointer resides in tail_frame.
	for _, sc := range []int{2, 4, 6} {
		nObj := gc.PageSize / int(gc.SizeClassToSize[sc])
		var allObjs gc.ObjMask
		for i := range nObj {
			allObjs[i/goarch.PtrBits] |= 1 << (i % goarch.PtrBits)
		}
		var densePtrs gc.PtrMask
		for chunk := range 8 {
			nib := uintptr(chunk + 1) // 0x1..0x8: 3 active frames (odd -> nib<<36 hits tail_frame)
			densePtrs[chunk] = nib | (nib << 12) | (nib << 36)
		}
		for chunk := 8; chunk < 15; chunk++ {
			nib := uintptr(chunk + 1) // 0x9..0xf: 2 + 6 + 1 = 9 active frames (odd -> nib<<60 hits tail_frame)
			densePtrs[chunk] = nib | (nib << 12) | 0x00ff_ffff_0000_0000 | (nib << 60)
		}
		densePtrs[15] = ^uintptr(0) // bring page active total to 328 >= 320 even for sc=2
		for i := range mem {
			mem[i] = uintptr(0x20000 + i)
		}
		check("denseAllNibblesNoNil", sc, &allObjs, &densePtrs)
		mem[36] = 0
		check("denseTailFrameSoleNil", sc, &allObjs, &densePtrs)
	}

	firstUnpacked := uintptr(gc.SizeToSizeClass8[gc.MinSizeForMallocHeader/gc.SmallSizeDiv]) + 1
	for _, badSC := range []uintptr{0, firstUnpacked, gc.NumSizeClasses, ^uintptr(0)} {
		func() {
			defer func() {
				if recover() == nil {
					t.Fatalf("ScanSpanPackedARM64(sc=%d) did not panic", badSC)
				}
			}()
			var objs gc.ObjMask
			scan.ScanSpanPackedARM64(unsafe.Pointer(&mem[0]), &bufF[0], &objs, badSC, &allPtrs)
		}()
	}
}
