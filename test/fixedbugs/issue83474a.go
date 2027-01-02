// compile

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

//go:noinline
func nop() {}

// triggerSplitPtrICE delays constant folding of s (^uint64(0), signed
// AuxInt == -1) until sccp, which runs after late opt and just before
// memcombine (with no opt pass in between):
//  1. A plain constant shift is folded to 0 by opt before memcombine runs,
//     whereas returning s from a noinline helper hides it from memcombine too.
//  2. The loop creates cyclic Phi nodes for k and s that opt passes cannot fold.
//  3. k's values {0, 3} span [0, 3] (signed and unsigned) and differ in both
//     low bits, so range and known-bits analyses cannot rule out k == 1.
//  4. Calling noinline nop() inside the if prevents branchelim from replacing
//     the branch with CondSelects, keeping the dead CFG edge for sccp.
//  5. sccp folds k == 1 to false and exposes Const64[-1] to memcombine's
//     splitPtr -> peelShift, panicking with "negative shift amount".
func triggerSplitPtrICE(b []byte, x int, n int) uint16 {
	k := 0
	s := ^uint64(0) // signed AuxInt == -1
	for range n {
		if k == 1 {
			nop()
			s = 1
			k = 3
		}
	}
	idx := int(uint64(x+1) << s)
	return uint16(b[idx]) | (uint16(b[idx+1]) << 8)
}

func main() {}
