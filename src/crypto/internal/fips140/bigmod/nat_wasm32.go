// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !purego

package bigmod

import "unsafe"

// Like wasm (which is 64-bit), wasm32 has no intrinsic support for
// 64x64->128 bit multiplication or 64-bit add-with-carry, and must
// implement this in terms of 32x32->64 bit operations.
// On wasm32 a uint is 32 bits, but 64-bit integer arithmetic is "natively"
// efficient. A single 32x32->64 bit multiply-add with carry never overflows
// uint64: (2^32-1)*(2^32-1) + (2^32-1) + (2^32-1) = 2^64 - 1.

func addMulVVWWasm32(z, x *uint, y uint, nBytes uint64) (carry uint) {

	// Each loop iteration processes 16 limbs (64 bytes) with no branches inside
	// the loop body, avoiding the per-iteration Wasm loop dispatch overhead.
	// nBytes must be a multiple of 64 (128, 192, and 256 for 1024-, 1536-,
	// and 2048-bit numbers).  This choice was benchmarked of the choices
	// tried, was the winner on both wasm32-on-amd64 and wasm32-on-arm64.

	y64 := uint64(y)
	var c uint64
	for i := uint64(0); i < nBytes; i += 64 {
		xp := (*[16]uint)(unsafe.Add(unsafe.Pointer(x), uintptr(i)))
		zp := (*[16]uint)(unsafe.Add(unsafe.Pointer(z), uintptr(i)))

		t := uint64(xp[0])*y64 + uint64(zp[0]) + c
		zp[0] = uint(t)
		t = uint64(xp[1])*y64 + uint64(zp[1]) + (t >> 32)
		zp[1] = uint(t)
		t = uint64(xp[2])*y64 + uint64(zp[2]) + (t >> 32)
		zp[2] = uint(t)
		t = uint64(xp[3])*y64 + uint64(zp[3]) + (t >> 32)
		zp[3] = uint(t)
		t = uint64(xp[4])*y64 + uint64(zp[4]) + (t >> 32)
		zp[4] = uint(t)
		t = uint64(xp[5])*y64 + uint64(zp[5]) + (t >> 32)
		zp[5] = uint(t)
		t = uint64(xp[6])*y64 + uint64(zp[6]) + (t >> 32)
		zp[6] = uint(t)
		t = uint64(xp[7])*y64 + uint64(zp[7]) + (t >> 32)
		zp[7] = uint(t)
		t = uint64(xp[8])*y64 + uint64(zp[8]) + (t >> 32)
		zp[8] = uint(t)
		t = uint64(xp[9])*y64 + uint64(zp[9]) + (t >> 32)
		zp[9] = uint(t)
		t = uint64(xp[10])*y64 + uint64(zp[10]) + (t >> 32)
		zp[10] = uint(t)
		t = uint64(xp[11])*y64 + uint64(zp[11]) + (t >> 32)
		zp[11] = uint(t)
		t = uint64(xp[12])*y64 + uint64(zp[12]) + (t >> 32)
		zp[12] = uint(t)
		t = uint64(xp[13])*y64 + uint64(zp[13]) + (t >> 32)
		zp[13] = uint(t)
		t = uint64(xp[14])*y64 + uint64(zp[14]) + (t >> 32)
		zp[14] = uint(t)
		t = uint64(xp[15])*y64 + uint64(zp[15]) + (t >> 32)
		zp[15] = uint(t)
		c = t >> 32
	}
	return uint(c)
}

func addMulVVW1024(z, x *uint, y uint) (c uint) {
	return addMulVVWWasm32(z, x, y, 1024/8)
}

func addMulVVW1536(z, x *uint, y uint) (c uint) {
	return addMulVVWWasm32(z, x, y, 1536/8)
}

func addMulVVW2048(z, x *uint, y uint) (c uint) {
	return addMulVVWWasm32(z, x, y, 2048/8)
}
