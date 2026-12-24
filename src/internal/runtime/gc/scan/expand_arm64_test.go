// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build arm64

package scan_test

import (
	"internal/goarch"
	"internal/runtime/gc"
	"internal/runtime/gc/scan"
	"testing"
)

func TestExpandARM64(t *testing.T) {
	testExpand(t, scan.ExpandARM64)

	// Verify that dirty trailing bits beyond nObj in ObjMask are masked out
	// cleanly across all single-page packed size classes.
	for sc := 1; sc < gc.NumSizeClasses; sc++ {
		size := int(gc.SizeClassToSize[sc])
		if size > gc.MinSizeForMallocHeader {
			break
		}
		nObj := gc.PageSize / size
		var dirty gc.ObjMask
		for i := nObj; i < len(dirty)*goarch.PtrBits; i++ {
			dirty[i/goarch.PtrBits] |= 1 << (i % goarch.PtrBits)
		}
		var got, want gc.PtrMask
		scan.ExpandARM64(sc, &dirty, &got)
		scan.ExpandReference(sc, &dirty, &want)
		if got != want {
			t.Fatalf("sc=%d: dirty trailing bits leaked into expanded mask", sc)
		}
	}

	firstUnpacked := int(gc.SizeToSizeClass8[gc.MinSizeForMallocHeader/gc.SmallSizeDiv]) + 1
	for _, badSC := range []int{-1, 0, firstUnpacked, gc.NumSizeClasses} {
		func() {
			defer func() {
				if recover() == nil {
					t.Fatalf("ExpandARM64(%d) did not panic", badSC)
				}
			}()
			var objs gc.ObjMask
			var out gc.PtrMask
			scan.ExpandARM64(badSC, &objs, &out)
		}()
	}
}
