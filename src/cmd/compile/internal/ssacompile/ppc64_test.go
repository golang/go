// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssacompile

import (
	"testing"

	"cmd/compile/internal/ssa"
	"cmd/compile/internal/ssa/rewrite/ppc64"
	"cmd/compile/internal/ssa/ssaop"
)

// Issue 83419: an AND of a 32-bit rotate with -1 caused a panic.
func TestPPC64RotateWordMaskAllOnes(t *testing.T) {
	c := testConfigArch(t, "ppc64le")
	u32 := c.config.Types.UInt32
	f := c.Fun("entry",
		Bloc("entry",
			Valu("x", ssaop.OpPPC64MOVDconst, u32, 5, nil),
			Valu("m", ssaop.OpPPC64MOVDconst, u32, -1, nil),
			Valu("r", ssaop.OpPPC64ROTLWconst, u32, 27, nil, "x"),
			Valu("a", ssaop.OpPPC64AND, u32, 0, nil, "m", "r"),
			Valu("rv", ssaop.OpPPC64ROTLW, u32, 0, nil, "x", "x"),
			Valu("av", ssaop.OpPPC64AND, u32, 0, nil, "m", "rv"),
			Goto("exit")),
		Bloc("exit", Exit("")),
	)
	for _, tc := range []struct {
		name   string
		op     ssaop.Op
		rotate int64
	}{
		{"a", ssaop.OpPPC64RLWINM, 27},
		{"av", ssaop.OpPPC64RLWNM, 0},
	} {
		v := f.values[tc.name]
		ppc64.RewriteValue(v)
		if v.Op != tc.op || v.AuxInt != ssa.EncodePPC64RotateMask(tc.rotate, 0xffffffff, 32) {
			t.Errorf("%s: got %s", tc.name, v.LongString())
		}
	}
}
