// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package scan

import (
	"internal/runtime/gc"
	"unsafe"
)

func ScanSpanPacked(mem unsafe.Pointer, bufp *uintptr, objMarks *gc.ObjMask, sizeClass uintptr, ptrMask *gc.PtrMask) (count int32) {
	return ScanSpanPackedARM64(mem, bufp, objMarks, sizeClass, ptrMask)
}

func HasFastScanSpanPacked() bool {
	return true
}

// ScanSpanPackedARM64 scans a single-page span of packed small objects using
// baseline ARMv8.0 NEON bit-mask expansion and pointer compaction, writing
// non-nil pointers found in marked objects into bufp and returning the count.
func ScanSpanPackedARM64(mem unsafe.Pointer, bufp *uintptr, objMarks *gc.ObjMask, sizeClass uintptr, ptrMask *gc.PtrMask) (count int32) {
	if !validPackedSizeClass(sizeClass) {
		panic("invalid size class")
	}
	n := scanSpanPackedARM64(mem, bufp, objMarks, sizeClass, ptrMask)
	if n < 0 {
		return FilterNilARM64(bufp, -n)
	}
	return n
}

// scanSpanPackedARM64 extracts candidate pointers into bufp, returning count >= 0
// when all extracted pointers are already non-nil, or -rawCount < 0 when at least
// one nil pointer was extracted and requires FilterNilARM64 cleanup.
//
//go:noescape
func scanSpanPackedARM64(mem unsafe.Pointer, bufp *uintptr, objMarks *gc.ObjMask, sizeClass uintptr, ptrMask *gc.PtrMask) (count int32)
