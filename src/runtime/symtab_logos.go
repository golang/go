// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package runtime

// wasmFindFuncIdx resolves a Wasm function index offset pcOff = (pc - md.text) >> 16
// directly against datap.ftab without materializing the sparse 16-bucket-per-function
// runtime.findfunctab table.
//
//go:nosplit
func wasmFindFuncIdx(datap *moduledata, pcOff uint32) (uint32, bool) {
	n := uint32(len(datap.ftab))
	if n <= 1 {
		return 0, false
	}
	last := n - 1
	if pcOff >= datap.ftab[last].entryoff {
		return last - 1, true
	}
	if pcOff < last && datap.ftab[pcOff].entryoff <= pcOff && pcOff < datap.ftab[pcOff+1].entryoff {
		return pcOff, true
	}
	if pcOff > 0 && pcOff-1 < last && datap.ftab[pcOff-1].entryoff <= pcOff && pcOff < datap.ftab[pcOff].entryoff {
		return pcOff - 1, true
	}
	lo, hi := uint32(0), last
	for lo+1 < hi {
		mid := lo + (hi-lo)/2
		if datap.ftab[mid].entryoff <= pcOff {
			lo = mid
		} else {
			hi = mid
		}
	}
	return lo, true
}
