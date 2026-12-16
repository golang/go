// compile

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Fails on arm64 and loong64 with CL 833045 patchset 22.

package p

func rot16u8(x uint16, k uint8) uint16 {
	k &= 15
	return x>>k | x<<(16-k)
}

func rot16u16(x uint16, k uint16) uint16 {
	k &= 15
	return x>>k | x<<(16-k)
}

func rot16u32(x uint16, k uint32) uint16 {
	k &= 15
	return x>>k | x<<(16-k)
}

func rot8u8(x uint8, k uint8) uint8 {
	k &= 7
	return x>>k | x<<(8-k)
}
