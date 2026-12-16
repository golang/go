// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package amd64

import (
	"cmd/compile/internal/abi"
	"cmd/compile/internal/bitvec"
	"cmd/compile/internal/ir"
	"cmd/compile/internal/ssa"
	"cmd/compile/internal/ssa/block"
	"cmd/compile/internal/ssa/ssaop"
	"cmd/compile/internal/ssagen"
	"cmd/compile/internal/types"
	"cmd/internal/obj"
	"cmd/internal/obj/x86"
	"internal/buildcfg"
)

// vzeroupper emits a VZEROUPPER instruction, which zeroes the bits above
// the low 128 of Y0-Y15 and Z0-Z15. It leaves the low 128 bits alone, as
// well as X16-X31, the K registers, and the flags.
//
// Most Go code, including the runtime's assembly, uses legacy SSE encodings
// for scalar floating point and for zeroing and copying memory. Those
// instructions preserve the upper bits of the registers they write, so if
// the upper bits of any vector register are in use ("dirty"), they run with
// a false dependency on the register's old value, and on many Intel CPUs
// they pay a large penalty for switching between the two states. See
// go.dev/issue/83344. So a function that uses vector registers wider than
// 128 bits clears them with VZEROUPPER before each of its returns and
// calls, wherever they may be dirty (see findUpperDirty), unless they hold
// a result or an argument.
//
// VZEROUPPER needs AVX, and a function that uses wide vectors can still run
// on a CPU without it, as long as it doesn't execute the code that uses
// them. avxEnsured reports whether AVX is known to be available at this
// point in the function. If it isn't, the VZEROUPPER is emitted under a
// run-time check for AVX, which clobbers the flags.
func vzeroupper(s *ssagen.State, avxEnsured bool) {
	if avxEnsured || buildcfg.GOAMD64 >= 3 {
		s.Prog(x86.AVZEROUPPER)
		return
	}
	// AVX may not be available, check before using it, as in zeroX15.
	p := s.Prog(x86.ACMPB)
	p.From.Type = obj.TYPE_MEM
	p.From.Name = obj.NAME_EXTERN
	p.From.Sym = ir.Syms.X86HasAVX
	p.To.Type = obj.TYPE_CONST
	p.To.Offset = 1
	jmp := s.Prog(x86.AJNE)
	jmp.To.Type = obj.TYPE_BRANCH
	s.Prog(x86.AVZEROUPPER)
	end := s.Prog(obj.ANOP)
	jmp.To.SetTarget(end)
}

// vzeroupperBeforeCall emits a VZEROUPPER immediately before call, if the
// upper bits of the vector registers may be dirty and clearing them is safe
// and useful. It must be called just before the instructions for the call
// are generated.
//
// Emitting VZEROUPPER here is safe whenever no call parameter is passed in
// a wide vector register: all registers are caller-saved, so the only live
// register values at the call are its parameters, the zero value of X15,
// and any closure pointer or indirect call target. VZEROUPPER preserves all
// of those (including scalar floating-point and 128-bit vector parameters).
// The call clobbers the flags, so a run-time AVX check is safe here too.
func vzeroupperBeforeCall(s *ssagen.State, call *ssa.Value) {
	if !upperDirtyAtCall(s, call) {
		// There is nothing to clear.
		return
	}
	if call.Block.Kind == block.BlockExit {
		// The call is on a non-returning path (a panic, throw, or
		// select{}). runtime.gopanic and runtime.block clear the
		// upper bits themselves. Shifting the VZEROUPPER from
		// BlockExit call sites to gopanic and block eliminates the
		// majority of VZEROUPPER instructions in std (as of this
		// writing, thousands of cold panic sites in simd/archsimd
		// and simd/internal/bridge).
		return
	}
	if paramsUseWideVecReg(call.Aux.(*ssa.AuxCall).ABIInfo().InParams()) {
		// A parameter is passed in a wide vector register, and
		// VZEROUPPER here would corrupt it. The callee uses wide
		// vectors, so it will VZEROUPPER when appropriate itself.
		//
		// Note: we still clear before a call that only returns a
		// wide vector, because the callee may run non-SIMD code
		// before touching a wide register.
		return
	}
	vzeroupper(s, hasAVX(call))
}

// vzeroupperBeforeRet emits a VZEROUPPER immediately before returning from
// block b, if one is called for.
func vzeroupperBeforeRet(s *ssagen.State, b *ssa.Block) {
	if !upperDirtyAtEnd(s, b) {
		// There is nothing to clear.
		return
	}
	if paramsUseWideVecReg(b.Func.OwnAux.ABIInfo().OutParams()) {
		// A result is returned in a wide vector register, and
		// VZEROUPPER here would corrupt it. The caller uses wide
		// vectors, so it will VZEROUPPER when appropriate itself.
		return
	}
	vzeroupper(s, b.CPUfeatures.HasFeature(ssa.CPUavx))
}

// upperDirtyAtCall reports whether the upper bits of the vector registers
// may be dirty immediately before the call v.
func upperDirtyAtCall(s *ssagen.State, v *ssa.Value) bool {
	findUpperDirty(s, v.Block.Func)
	return s.UpperDirtyAtCall.N != 0 && s.UpperDirtyAtCall.Get(int32(v.ID))
}

// upperDirtyAtEnd reports whether the upper bits of the vector registers
// may be dirty at the end of b.
func upperDirtyAtEnd(s *ssagen.State, b *ssa.Block) bool {
	findUpperDirty(s, b.Func)
	return s.UpperDirtyAtEnd.N != 0 && s.UpperDirtyAtEnd.Get(int32(b.ID))
}

// findUpperDirty computes where in f the upper bits of the vector registers
// may be dirty, and records the result in s for upperDirtyAtCall and
// upperDirtyAtEnd. It does the work once per function.
//
// This only decides where a VZEROUPPER would be useful, not where it is
// safe (see vzeroupperBeforeCall and vzeroupperBeforeRet).
func findUpperDirty(s *ssagen.State, f *ssa.Func) {
	if s.UpperDirtyValid {
		return
	}
	s.UpperDirtyValid = true
	if !funcUsesWideVecs(f) {
		// Never dirty. This is the usual case.
		return
	}

	// Forward may-be-dirty dataflow analysis. Because dirty only ever
	// spreads (false -> true), repeat until a pass reaches a fixed point
	// (loops may take more than one pass).
	atCall := bitvec.New(int32(f.NumValues()))
	atEnd := bitvec.New(int32(f.NumBlocks()))
	entry := paramsUseWideVecReg(f.OwnAux.ABIInfo().InParams())
	for changed := true; changed; {
		changed = false
		for _, b := range f.Blocks {
			// Dirty on entry if a parameter is passed in a wide
			// vector register.
			dirty := b == f.Entry && entry
			for _, e := range b.Preds {
				p := e.Block()
				// Dirty if any predecessor ends dirty, or on the
				// recovery edge (edge 1) of a BlockDefer: deferproc
				// returns a second time after a deferred call
				// recovers a panic from anywhere in or below f.
				if atEnd.Get(int32(p.ID)) || p.Kind == block.BlockDefer && e.Index() == 1 {
					dirty = true
				}
			}
			for _, v := range b.Values {
				switch v.Op {
				case ssaop.OpAMD64CALLstatic, ssaop.OpAMD64CALLclosure, ssaop.OpAMD64CALLinter,
					ssaop.OpAMD64CALLtail, ssaop.OpAMD64CALLtailinter:
					if dirty {
						atCall.Set(int32(v.ID))
					}
					// After a call, upper bits are dirty iff the
					// callee returns a result in a wide vector
					// register; otherwise the callee either didn't
					// use wide registers or cleared them before
					// returning (assembly functions are assumed to
					// do so as well).
					dirty = paramsUseWideVecReg(v.Aux.(*ssa.AuxCall).ABIInfo().OutParams())
				case ssaop.OpAMD64VZEROUPPER, ssaop.OpAMD64VZEROALL:
					dirty = false
				default:
					// Conservatively treat any instruction that touches a
					// wide vector register — whether writing or reading it,
					// including register-allocator spills, restores, and
					// copies — as leaving the upper bits dirty. Even though
					// a read-only wide instruction doesn't modify any vector
					// register, Intel's pre-Skylake transition table doesn't
					// exempt read-only 256-bit instructions, and nearly
					// every read follows a write that already marked dirty
					// true anyway. The main case where a read occurs while
					// the upper bits are clean is when storing the ABI zero
					// register to memory after a call (Zero256/Zero512 on
					// X15 emits no code and survives across calls, e.g.,
					// VMOVDQU Y15, (CX)).
					if usesWideReg(v) {
						dirty = true
					}
				}
			}
			if dirty && !atEnd.Get(int32(b.ID)) {
				atEnd.Set(int32(b.ID))
				changed = true
			}
		}
	}
	s.UpperDirtyAtCall = atCall
	s.UpperDirtyAtEnd = atEnd
}

// usesWideReg reports whether v has a wide vector result or operand, meaning
// its instructions may use a vector register wider than 128 bits.
func usesWideReg(v *ssa.Value) bool {
	if isWideVec(v.Type) {
		return true
	}
	for _, a := range v.Args {
		if isWideVec(a.Type) {
			return true
		}
	}
	return false
}

// funcUsesWideVecs reports whether f uses vector registers wider than 128
// bits: that is, whether it may write to a Y or Z register, or be called
// with or call something that returns with the upper bits of one in use.
// It must run on f's final values, because lowering can introduce wide
// vectors.
func funcUsesWideVecs(f *ssa.Func) bool {
	// We have to check the parameters and results in addition to the
	// Values. If a parameter is unused or the function doesn't return,
	// it won't show up in the Values.
	info := f.OwnAux.ABIInfo()
	if paramsUseWideVecReg(info.InParams()) || paramsUseWideVecReg(info.OutParams()) {
		return true
	}
	for _, b := range f.Blocks {
		for _, v := range b.Values {
			// Any SSA instruction that uses a Y or Z register either
			// produces a wide-typed value (checked here) or takes one
			// as an operand (which is itself a value in f, or a
			// function parameter checked above). Value.Reg (via
			// simdObjReg) picks the register width from the value's
			// type.
			if isWideVec(v.Type) {
				return true
			}
			switch v.Op {
			case ssaop.OpAMD64CALLstatic, ssaop.OpAMD64CALLclosure, ssaop.OpAMD64CALLinter,
				ssaop.OpAMD64CALLtail, ssaop.OpAMD64CALLtailinter:
				// An unused result has no Value, but still dirties a
				// wide vector register.
				if paramsUseWideVecReg(v.Aux.(*ssa.AuxCall).ABIInfo().OutParams()) {
					return true
				}
			}
		}
	}
	return false
}

// isWideVec reports whether t is a vector type wider than 128 bits, whose
// values live in Y or Z registers.
func isWideVec(t *types.Type) bool {
	return t.IsSIMD() && t.Size() > 16
}

// paramsUseWideVecReg reports whether any of params (the parameters or
// results of a function) is passed or returned in a vector register wider
// than 128 bits, in whole or in part.
func paramsUseWideVecReg(params []abi.ABIParamAssignment) bool {
	for i := range params {
		p := &params[i]
		if len(p.Registers) == 0 || p.Type.Size() <= 16 {
			// Passed on the stack, or too small to hold a wide vector.
			continue
		}
		rts, _ := p.RegisterTypesAndOffsets()
		for _, t := range rts {
			if isWideVec(t) {
				return true
			}
		}
	}
	return false
}
