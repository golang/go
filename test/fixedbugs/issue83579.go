// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Issue 83579: on riscv64, the sign extension done by a narrow load
// was lost when the loaded value was spilled and restored.

package main

//go:noinline
func spillBarrier() {}

//go:noinline
func loadBtoH(b *uint8) int64 {
	x := uint16(int8(*b))
	spillBarrier()
	return int64(int16(x))
}

//go:noinline
func loadBtoW(b *uint8) int64 {
	x := uint32(int8(*b))
	spillBarrier()
	return int64(int32(x))
}

//go:noinline
func loadHtoW(h *uint16) int64 {
	x := uint32(int16(*h))
	spillBarrier()
	return int64(int32(x))
}

func main() {
	b := uint8(0x80)
	h := uint16(0x8000)

	if loadBtoH(&b) != -128 {
		panic("loadBtoH: wrong sign extension after spill")
	}
	if loadBtoW(&b) != -128 {
		panic("loadBtoW: wrong sign extension after spill")
	}
	if loadHtoW(&h) != -32768 {
		panic("loadHtoW: wrong sign extension after spill")
	}
}
