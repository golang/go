// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main
import "fmt"

//go:noinline
func nop() {}

// sccpConst returns c while delaying constant propagation until the sccp pass,
// which runs after late opt and just before memcombine (with no opt pass in
// between). Step by step:
//  1. A plain constant shift is folded to 0 by opt before memcombine runs,
//     whereas returning c from a noinline helper hides the constant from
//     memcombine too (peelShift requires a Const64 shift count).
//  2. The loop creates cyclic Phi nodes for k and c that opt, middle opt, and
//     late opt cannot simplify.
//  3. k's reachable/syntactic values {0, 3} span [0, 3] (both signed and
//     unsigned) and differ in both low bits, so range and known-bits analyses
//     cannot rule out k == 1.
//  4. Calling noinline nop() inside the if prevents branchelim from turning
//     the branch into CondSelects, keeping the dead CFG edge intact for sccp.
//     (Making the condition itself a noinline call would hide it from sccp too.)
//  5. sccp optimistically assumes loop backedges are unreachable, folds
//     k == 1 to false, and replaces the Phi for c with Const64[-8] right
//     before memcombine inspects the shift.
func sccpConst(c uint64, n int) uint64 {
	k := 0
	for range n {
		if k == 1 {
			nop()
			c = 8
			k = 3
		}
	}
	return c
}

//go:noinline
func loadLE16(b []byte, n int) uint64 {
	_ = b[1]
	s := sccpConst(^uint64(7), n) // signed AuxInt == -8
	return (uint64(b[0]) << s) | uint64(b[1])
}

//go:noinline
func loadBE32(b []byte, n int) uint64 {
	_ = b[3]
	s := sccpConst(^uint64(7), n)
	return (uint64(b[0]) << 16) | (uint64(b[1]) << 8) | uint64(b[2]) | (uint64(b[3]) << s)
}

//go:noinline
func loadBE64(b []byte, n int) uint64 {
	_ = b[7]
	s := sccpConst(^uint64(7), n)
	return (uint64(b[0]) << 48) |
		(uint64(b[1]) << 40) |
		(uint64(b[2]) << 32) |
		(uint64(b[3]) << 24) |
		(uint64(b[4]) << 16) |
		(uint64(b[5]) << 8) |
		uint64(b[6]) |
		(uint64(b[7]) << s)
}


var (
	testBuf   = []byte{0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0}
	testIters = 2
)

func main() {
	TestMemcombineNegativeShiftLoad()
}

func TestMemcombineNegativeShiftLoad() {
	if got, want := loadLE16(testBuf, testIters), uint64(0x34); got != want {
		fmt.Printf("FAIL: loadLE16: got %#04x, want %#04x\n", got, want)
	}
	if got, want := loadBE32(testBuf, testIters), uint64(0x123456); got != want {
		fmt.Printf("FAIL: loadBE32: got %#06x, want %#06x\n", got, want)
	}
	if got, want := loadBE64(testBuf, testIters), uint64(0x123456789abcde); got != want {
		fmt.Printf("FAIL: loadBE64: got %#014x, want %#014x\n", got, want)
	}
}
