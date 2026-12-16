// compile

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Fails on amd64 with CL 833045 patchset 22.

package p

func shl64(x uint64, n uint8) uint64 {
	rem := (64 - n) & 63
	return x << (64 - uint32(rem))
}

func shl32(x uint32, n uint8) uint32 {
	rem := (32 - n) & 31
	return x << (32 - uint32(rem))
}
