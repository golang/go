// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package wasm

import (
	"cmd/compile/internal/ssa"
	"cmd/compile/internal/ssa/block"
	"cmd/compile/internal/ssagen"
	"cmd/internal/obj"
	"cmd/internal/obj/wasm"
)

// genStructuredBlock emits the end of block b under structured control flow.
// It emits no ARESUMEPOINT or JMP, so cmd/internal/obj/wasm builds no
// dispatch loop for the function.
func genStructuredBlock(s *ssagen.State, b *ssa.Block, ws *ssa.WasmStructure) {
	switch b.Kind {
	case block.BlockRet:
		s.Prog(obj.ARET)
	case block.BlockExit:
		// The block ends in a call that doesn't return. Trap if it
		// does, instead of running into the code that follows.
		s.Prog(obj.AUNDEF)
	case block.BlockPlain, block.BlockIf, block.BlockDefer, block.BlockRetJmp, block.BlockJumpTable:
	default:
		b.Fatalf("unexpected block b%d, kind=%v", b.ID, b.Kind)
	}
	genStructured(s, b, ws, ws.After[b.ID])
}

// genStructured emits insns for block b (either ws.Prologue before the
// entry block or ws.After[b.ID] after b). WasmIf (unless Never is set)
// and WasmBrIf test b's condition.
func genStructured(s *ssagen.State, b *ssa.Block, ws *ssa.WasmStructure, insns []ssa.WasmInsn) {
	for _, in := range insns {
		switch in.Op {
		case ssa.WasmBlock:
			s.Prog(wasm.ABlock)
		case ssa.WasmLoop:
			s.Prog(wasm.ALoop)
		case ssa.WasmIf:
			if in.Never {
				p := s.Prog(wasm.AI32Const)
				p.From = obj.Addr{Type: obj.TYPE_CONST, Offset: 0}
			} else {
				genCondition(s, b, in.Negate)
			}
			s.Prog(wasm.AIf)
		case ssa.WasmElse:
			s.Prog(wasm.AElse)
		case ssa.WasmEnd:
			s.Prog(wasm.AEnd)
		case ssa.WasmBr:
			p := s.Prog(wasm.ABr)
			p.To = obj.Addr{Type: obj.TYPE_CONST, Offset: int64(in.Depth)}
		case ssa.WasmBrIf:
			genCondition(s, b, in.Negate)
			p := s.Prog(wasm.ABrIf)
			p.To = obj.Addr{Type: obj.TYPE_CONST, Offset: int64(in.Depth)}
		case ssa.WasmBrTable:
			getValue32(s, b.Controls[0])
			p := s.Prog(wasm.ABrTable)
			p.To = obj.Addr{Val: ws.Tables[in.Depth]}
		default:
			b.Fatalf("bad structured control-flow instruction %v", in.Op)
		}
	}
}

// genCondition pushes the condition of the BlockIf b, or its negation.
func genCondition(s *ssagen.State, b *ssa.Block, negate bool) {
	if b.Kind != block.BlockIf {
		b.Fatalf("conditional branch at the end of b%d, kind=%v", b.ID, b.Kind)
	}
	getValue32(s, b.Controls[0])
	if negate {
		s.Prog(wasm.AI32Eqz)
	}
}
