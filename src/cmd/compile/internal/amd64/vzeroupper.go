// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package amd64

import (
	"cmd/compile/internal/abi"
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
// 128 bits (see usesWideVecs) clears them with VZEROUPPER before each of
// its returns and calls, unless they hold a result or an argument.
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
// function uses wide vector registers and clearing them is safe and useful.
// It must be called just before the instructions for the call are generated.
//
// Emitting VZEROUPPER here is safe whenever no call parameter is passed in
// a wide vector register: all registers are caller-saved, so the only live
// register values at the call are its parameters, the zero value of X15,
// and any closure pointer or indirect call target. VZEROUPPER preserves all
// of those (including scalar floating-point and 128-bit vector parameters).
// The call clobbers the flags, so a run-time AVX check is safe here too.
func vzeroupperBeforeCall(s *ssagen.State, call *ssa.Value) {
	if !usesWideVecs(s, call.Block.Func) {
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
	if !usesWideVecs(s, b.Func) {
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

// usesWideVecs reports whether f, the function that s is generating code
// for, uses vector registers wider than 128 bits: that is, whether it may
// write to a Y or Z register, or be called with or call something that
// returns with the upper bits of one in use.
func usesWideVecs(s *ssagen.State, f *ssa.Func) bool {
	if !s.WideVecsValid {
		s.WideVecs = funcUsesWideVecs(f)
		s.WideVecsValid = true
	}
	return s.WideVecs
}

// funcUsesWideVecs computes usesWideVecs for f. It must run on f's final
// values, because lowering can introduce wide vectors.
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
			// function parameter checked above); see simdReg.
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
