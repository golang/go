// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build arm64 && (darwin || linux)

// Gated on darwin || linux because stdlib syscall does not export Mprotect on
// all BSD targets. allocTailGuarded intentionally places slices flush against
// a PROT_NONE page to catch any 1-byte out-of-bounds read or write at page end.

package scan_test

import (
	"internal/goarch"
	"internal/runtime/gc"
	"internal/runtime/gc/scan"
	"slices"
	"syscall"
	"testing"
	"unsafe"
)

func allocTailGuarded(t *testing.T, nWords int) ([]uintptr, func()) {
	pageBytes := syscall.Getpagesize()
	needBytes := nWords * goarch.PtrSize
	dataPages := (needBytes + pageBytes - 1) / pageBytes
	totalBytes := (dataPages + 1) * pageBytes
	raw, err := syscall.Mmap(-1, 0, totalBytes, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANON)
	if err != nil {
		t.Fatalf("mmap failed: %v", err)
	}
	guardStart := dataPages * pageBytes
	if err := syscall.Mprotect(raw[guardStart:], syscall.PROT_NONE); err != nil {
		syscall.Munmap(raw)
		t.Fatalf("mprotect PROT_NONE failed: %v", err)
	}
	sliceStart := guardStart - needBytes
	s := unsafe.Slice((*uintptr)(unsafe.Pointer(&raw[sliceStart])), nWords)
	return s, func() { syscall.Munmap(raw) }
}

func TestARM64GuardPageBoundaries(t *testing.T) {
	for n := 1; n <= 137; n++ {
		buf, free := allocTailGuarded(t, n)
		var want []uintptr
		for i := range n {
			if i%3 == 0 {
				buf[i] = 0
			} else {
				v := uintptr(0x2000 + i)
				buf[i] = v
				want = append(want, v)
			}
		}
		gotN := scan.FilterNilARM64(&buf[0], int32(n))
		if !slices.Equal(buf[:gotN], want) {
			t.Fatalf("FilterNilARM64 guard n=%d: mismatch", n)
		}
		free()
	}

	mem, freeMem := allocTailGuarded(t, gc.PageWords)
	defer freeMem()
	bufF, freeBuf := allocTailGuarded(t, gc.PageWords)
	defer freeBuf()
	bufR := make([]uintptr, gc.PageWords)

	var allPtrs gc.PtrMask
	for i := range allPtrs {
		allPtrs[i] = ^uintptr(0)
	}

	for _, withNil := range []bool{false, true} {
		for i := range mem {
			if withNil && i%7 == 0 {
				mem[i] = 0
			} else {
				mem[i] = uintptr(0x8000 + i)
			}
		}
		for sc := 1; sc < gc.NumSizeClasses && gc.SizeClassToSize[sc] <= gc.MinSizeForMallocHeader; sc++ {
			var fullObjs gc.ObjMask
			nObj := gc.PageSize / int(gc.SizeClassToSize[sc])
			for i := range nObj {
				fullObjs[i/goarch.PtrBits] |= 1 << (i % goarch.PtrBits)
			}
			nF := scan.ScanSpanPackedARM64(unsafe.Pointer(&mem[0]), &bufF[0], &fullObjs, uintptr(sc), &allPtrs)
			nR := scan.ScanSpanPackedReference(unsafe.Pointer(&mem[0]), &bufR[0], &fullObjs, uintptr(sc), &allPtrs)
			if nF != nR || !slices.Equal(bufF[:nF], bufR[:nR]) {
				t.Fatalf("guard sc=%d withNil=%v: got %d, want %d", sc, withNil, nF, nR)
			}
		}
	}

	// Worst-case 3-padding-slot 32B VST1 at frame 255 (1020 + 1 active words ->
	// 32B store ending at guardStart-1) plus sparse tail reads at word 1023.
	var allObjsSC1 gc.ObjMask
	for i := range allObjsSC1 {
		allObjsSC1[i] = ^uintptr(0)
	}
	var pad3Ptrs, sparse1Ptr, sparse4Ptrs gc.PtrMask
	for i := range 15 {
		pad3Ptrs[i] = ^uintptr(0)
	}
	pad3Ptrs[15] = 0x8fff_ffff_ffff_ffff
	sparse1Ptr[15] = 1 << 63
	sparse4Ptrs[15] = 0xf << 60
	for _, lastNil := range []bool{false, true} {
		for i := range mem {
			mem[i] = uintptr(0x9000 + i)
		}
		if lastNil {
			mem[gc.PageWords-1] = 0
		}
		for _, mask := range []*gc.PtrMask{&pad3Ptrs, &sparse1Ptr, &sparse4Ptrs} {
			nF := scan.ScanSpanPackedARM64(unsafe.Pointer(&mem[0]), &bufF[0], &allObjsSC1, 1, mask)
			nR := scan.ScanSpanPackedReference(unsafe.Pointer(&mem[0]), &bufR[0], &allObjsSC1, 1, mask)
			if nF != nR || !slices.Equal(bufF[:nF], bufR[:nR]) {
				t.Fatalf("guard edge lastNil=%v: got %d, want %d", lastNil, nF, nR)
			}
		}
	}
}
