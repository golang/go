// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test that bounded narrow shift counts with nonzero upper bits that
// become constant during lowering are masked modulo 64 rather than
// clamped to zero or 63.

package main

import (
	"fmt"
	"os"
)

//go:noinline
func shl8Zero(x uint64) uint64 {
	s := "\x00\x01\x20"
	y := uint8(uint64(s[0]) | uint64(s[1])<<8)
	if y < 64 {
		return x << y
	}
	return 999
}

//go:noinline
func shl8One(x uint64) uint64 {
	s := "\x00\x01\x20"
	y := uint8(uint64(s[1]) | uint64(s[1])<<8)
	if y < 64 {
		return x << y
	}
	return 999
}

//go:noinline
func shl8By32(x uint64) uint64 {
	s := "\x00\x01\x20"
	y := uint8(uint64(s[2]) | uint64(s[1])<<8)
	if y < 64 {
		return x << y
	}
	return 999
}

//go:noinline
func shr8Zero(x uint64) uint64 {
	s := "\x00\x01\x20"
	y := uint8(uint64(s[0]) | uint64(s[1])<<8)
	if y < 64 {
		return x >> y
	}
	return 999
}

//go:noinline
func shr8One(x uint64) uint64 {
	s := "\x00\x01\x20"
	y := uint8(uint64(s[1]) | uint64(s[1])<<8)
	if y < 64 {
		return x >> y
	}
	return 999
}

//go:noinline
func shr8By32(x uint64) uint64 {
	s := "\x00\x01\x20"
	y := uint8(uint64(s[2]) | uint64(s[1])<<8)
	if y < 64 {
		return x >> y
	}
	return 999
}

//go:noinline
func sar8Zero(x int64) int64 {
	s := "\x00\x01\x20"
	y := uint8(uint64(s[0]) | uint64(s[1])<<8)
	if y < 64 {
		return x >> y
	}
	return 999
}

//go:noinline
func sar8One(x int64) int64 {
	s := "\x00\x01\x20"
	y := uint8(uint64(s[1]) | uint64(s[1])<<8)
	if y < 64 {
		return x >> y
	}
	return 999
}

//go:noinline
func sar8By32(x int64) int64 {
	s := "\x00\x01\x20"
	y := uint8(uint64(s[2]) | uint64(s[1])<<8)
	if y < 64 {
		return x >> y
	}
	return 999
}

//go:noinline
func shl16One(x uint64) uint64 {
	s := "\x01\x01"
	y := uint16(uint64(s[0]) | uint64(s[1])<<16)
	if y < 64 {
		return x << y
	}
	return 999
}

//go:noinline
func shr32One(x uint64) uint64 {
	s := "\x01\x01"
	y := uint32(uint64(s[0]) | uint64(s[1])<<32)
	if y < 64 {
		return x >> y
	}
	return 999
}

//go:noinline
func shl64Unbounded(x uint64) uint64 { s := "@A"; return x << uint64(s[0]) }

//go:noinline
func shr64Unbounded(x uint64) uint64 { s := "@A"; return x >> uint64(s[0]) }

//go:noinline
func sar64Unbounded(x int64) int64 { s := "@A"; return x >> uint64(s[0]) }

//go:noinline
func sar64UnboundedLarge(x int64) int64 { s := "@A"; return x >> (uint64(s[0]) << 32) }

// 32-bit width variants: loong64 has dedicated mod-32 shift
// instructions (SLL/SRL/SRA) in addition to the mod-64 ones
// (SLLV/SRLV/SRAV). Their constant-count folding must mask
// modulo 32 rather than clamp at >=32.

//go:noinline
func shl32x8Zero(x uint32) uint32 {
	s := "\x00\x01\x20"
	y := uint8(uint64(s[0]) | uint64(s[1])<<8)
	if y < 32 {
		return x << y
	}
	return 999
}

//go:noinline
func shl32x8One(x uint32) uint32 {
	s := "\x00\x01\x20"
	y := uint8(uint64(s[1]) | uint64(s[1])<<8)
	if y < 32 {
		return x << y
	}
	return 999
}

//go:noinline
func shr32x8Zero(x uint32) uint32 {
	s := "\x00\x01\x20"
	y := uint8(uint64(s[0]) | uint64(s[1])<<8)
	if y < 32 {
		return x >> y
	}
	return 999
}

//go:noinline
func shr32x8One(x uint32) uint32 {
	s := "\x00\x01\x20"
	y := uint8(uint64(s[1]) | uint64(s[1])<<8)
	if y < 32 {
		return x >> y
	}
	return 999
}

//go:noinline
func sar32x8Zero(x int32) int32 {
	s := "\x00\x01\x20"
	y := uint8(uint64(s[0]) | uint64(s[1])<<8)
	if y < 32 {
		return x >> y
	}
	return 999
}

//go:noinline
func sar32x8One(x int32) int32 {
	s := "\x00\x01\x20"
	y := uint8(uint64(s[1]) | uint64(s[1])<<8)
	if y < 32 {
		return x >> y
	}
	return 999
}

var failed bool

func check[T comparable](name string, got, want T) {
	if got != want {
		fmt.Printf("%s: got %v, want %v\n", name, got, want)
		failed = true
	}
}

func main() {
	check("shl8Zero", shl8Zero(3), 3)
	check("shl8One", shl8One(3), 6)
	check("shl8By32", shl8By32(3), uint64(3)<<32)
	check("shr8Zero", shr8Zero(6), 6)
	check("shr8One", shr8One(6), 3)
	check("shr8By32", shr8By32(uint64(6)<<32), 6)
	check("sar8Zero", sar8Zero(-4), -4)
	check("sar8One", sar8One(-4), -2)
	check("sar8By32", sar8By32(int64(-4)<<32), -4)
	check("shl16One", shl16One(3), 6)
	check("shr32One", shr32One(6), 3)

	check("shl64Unbounded", shl64Unbounded(3), 0)
	check("shr64Unbounded", shr64Unbounded(6), 0)
	check("sar64Unbounded", sar64Unbounded(-4), -1)
	check("sar64UnboundedLarge", sar64UnboundedLarge(-4), -1)

	check("shl32x8Zero", shl32x8Zero(3), 3)
	check("shl32x8One", shl32x8One(3), 6)
	check("shr32x8Zero", shr32x8Zero(6), 6)
	check("shr32x8One", shr32x8One(6), 3)
	check("sar32x8Zero", sar32x8Zero(-4), -4)
	check("sar32x8One", sar32x8One(-4), -2)

	if failed {
		os.Exit(1)
	}
}
