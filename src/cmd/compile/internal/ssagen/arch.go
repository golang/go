// Copyright 2009 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssagen

import (
	"cmd/compile/internal/ir"
	"cmd/compile/internal/objw"
	"cmd/compile/internal/ssa"
	"cmd/compile/internal/types"
	"cmd/internal/obj"
)

var Arch ArchInfo

// interface to back end

type ArchInfo struct {
	LinkArch *obj.LinkArch

	REGSP     int
	MAXWIDTH  int64
	SoftFloat bool

	PadFrame func(int64) int64

	// ZeroRange zeroes a range of memory the on stack.
	//  - it is only called at function entry
	//  - it is ok to clobber (non-arg) registers.
	//  - currently used only for small things, so it can be simple.
	//    - pointers to heap-allocated return values
	//    - open-coded deferred functions
	// (Max size in make.bash is 40 bytes.)
	ZeroRange func(*objw.Progs, *obj.Prog, int64, int64, *uint32) *obj.Prog

	Ginsnop func(*objw.Progs) *obj.Prog

	// SSAMarkMoves marks any MOVXconst ops that need to avoid clobbering flags.
	SSAMarkMoves func(*State, *ssa.Block)

	// SSAGenBlockStart, if non-nil, emits Progs at the start of a block,
	// before its values. Used on Wasm to open structured control flow
	// before the first block.
	SSAGenBlockStart func(*State, *ssa.Block)

	// SSAGenValue emits Prog(s) for the Value.
	SSAGenValue func(*State, *ssa.Value)

	// SSAGenBlock emits end-of-block Progs. SSAGenValue should be called
	// for all values in the block before SSAGenBlock.
	SSAGenBlock func(s *State, b, next *ssa.Block)

	// SIMDObjReg, if non-nil, converts a base arch register number to the
	// obj register operand needed for SIMD type t. Many SIMD architectures
	// alias registers of different widths (such as Xn/Yn/Zn on amd64, Fn/Zn
	// on arm64 SVE, or Fn/VSn on ppc64 VSX), so SSA tracks each register by
	// a single base ObjNum and relies on SIMDObjReg to select the right obj
	// register for t.
	SIMDObjReg func(reg int16, t *types.Type) int16

	// LoadRegResult emits instructions that loads register-assigned result
	// at n+off (n is PPARAMOUT) to register reg. The result is already in
	// memory. Used in open-coded defer return path.
	LoadRegResult func(s *State, f *ssa.Func, t *types.Type, reg int16, n *ir.Name, off int64) *obj.Prog

	// SpillArgReg emits instructions that spill reg to n+off.
	SpillArgReg func(pp *objw.Progs, p *obj.Prog, f *ssa.Func, t *types.Type, reg int16, n *ir.Name, off int64) *obj.Prog

	// SSAGenFinish, if non-nil, is called after all of a function's Progs
	// have been generated and defframe has run: branch and jump-table
	// targets are resolved and the frame size is final. It allows the
	// backend to run a last Prog-level pass. Used on arm64 to fuse adjacent
	// spill/reload MOVDs into STP/LDP.
	SSAGenFinish func(pp *objw.Progs)
}
