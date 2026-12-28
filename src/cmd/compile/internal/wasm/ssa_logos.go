// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package wasm

import (
	"math"

	"cmd/compile/internal/ir"
	"cmd/compile/internal/ssa"
	"cmd/compile/internal/ssagen"
	"cmd/internal/obj"
	"cmd/internal/obj/wasm"
	"cmd/internal/objabi"
)

func symCanAddr32(sym *obj.LSym) bool {
	if sym == nil || sym.Type == objabi.STEXT || sym.Type == objabi.STLSBSS || sym.Func() != nil {
		return false
	}
	return true
}

func nameOnSP(ptr *ssa.Value) bool {
	if len(ptr.Args) == 0 || ptr.Args[0].OnWasmStack || ptr.Args[0].Reg() != wasm.REG_SP {
		return false
	}
	n, ok := ptr.Aux.(*ir.Name)
	if !ok || n == nil {
		return false
	}
	switch n.Class {
	case ir.PAUTO, ir.PPARAM, ir.PPARAMOUT:
		return true
	default:
		return false
	}
}

func emitAddr32Sym(s *ssagen.State, sym *obj.LSym, off int64) {
	p := s.Prog(wasm.AI32Const)
	p.Mark |= wasm.WasmAddr32
	p.From = obj.Addr{
		Type:   obj.TYPE_ADDR,
		Name:   obj.NAME_EXTERN,
		Sym:    sym,
		Offset: off,
	}
}

// logosGenLoad folds OnWasmStack LoweredAddr and I64AddConst operands directly
// into Wasm Load instructions, avoiding 64-bit address arithmetic and i32.wrap_i64.
func logosGenLoad(s *ssagen.State, v *ssa.Value) bool {
	ptr := v.Args[0]
	if !ptr.OnWasmStack || (ptr.Op != ssa.OpWasmLoweredAddr && ptr.Op != ssa.OpWasmI64AddConst) {
		return false
	}
	if ptr.AuxInt < 0 {
		return false
	}
	combined := v.AuxInt + ptr.AuxInt
	if combined < 0 || combined > math.MaxInt32 {
		return false
	}
	if ptr.Op == ssa.OpWasmI64AddConst {
		s.OnWasmStackSkipped--
		getValue32(s, ptr.Args[0])
		p := s.Prog(v.Op.Asm())
		p.From = obj.Addr{Type: obj.TYPE_CONST, Offset: combined}
		return true
	}
	switch aux := ptr.Aux.(type) {
	case nil:
		if len(ptr.Args) == 0 {
			return false
		}
		s.OnWasmStackSkipped--
		getValue32(s, ptr.Args[0])
		p := s.Prog(v.Op.Asm())
		p.From = obj.Addr{Type: obj.TYPE_CONST, Offset: combined}
		return true
	case *ir.Name:
		if !nameOnSP(ptr) {
			return false
		}
		s.OnWasmStackSkipped--
		p := s.Prog(v.Op.Asm())
		p.From = obj.Addr{Type: obj.TYPE_MEM, Reg: wasm.REG_SP}
		ssagen.AddAux2(&p.From, ptr, combined)
		return true
	case *obj.LSym:
		if len(ptr.Args) == 0 || ptr.Args[0].OnWasmStack || ptr.Args[0].Op != ssa.OpSB || !symCanAddr32(aux) {
			return false
		}
		s.OnWasmStackSkipped--
		emitAddr32Sym(s, aux, combined)
		p := s.Prog(v.Op.Asm())
		p.From = obj.Addr{Type: obj.TYPE_CONST, Offset: 0}
		return true
	}
	return false
}

// logosGenStore folds OnWasmStack LoweredAddr and I64AddConst operands directly
// into Wasm Store instructions, avoiding 64-bit address arithmetic and i32.wrap_i64.
func logosGenStore(s *ssagen.State, v *ssa.Value, isV128 bool) bool {
	ptr := v.Args[0]
	if !ptr.OnWasmStack || (ptr.Op != ssa.OpWasmLoweredAddr && ptr.Op != ssa.OpWasmI64AddConst) {
		return false
	}
	if ptr.AuxInt < 0 {
		return false
	}
	combined := v.AuxInt + ptr.AuxInt
	if combined < 0 || combined > math.MaxInt32 {
		return false
	}
	if ptr.Op == ssa.OpWasmI64AddConst {
		s.OnWasmStackSkipped--
		getValue32(s, ptr.Args[0])
		if isV128 {
			getValue128(s, v.Args[1])
		} else {
			getValue64(s, v.Args[1])
		}
		p := s.Prog(v.Op.Asm())
		p.To = obj.Addr{Type: obj.TYPE_CONST, Offset: combined}
		return true
	}
	switch aux := ptr.Aux.(type) {
	case nil:
		if len(ptr.Args) == 0 {
			return false
		}
		s.OnWasmStackSkipped--
		getValue32(s, ptr.Args[0])
		if isV128 {
			getValue128(s, v.Args[1])
		} else {
			getValue64(s, v.Args[1])
		}
		p := s.Prog(v.Op.Asm())
		p.To = obj.Addr{Type: obj.TYPE_CONST, Offset: combined}
		return true
	case *ir.Name:
		if !nameOnSP(ptr) {
			return false
		}
		s.OnWasmStackSkipped--
		getReg(s, wasm.REG_SP)
		if isV128 {
			getValue128(s, v.Args[1])
		} else {
			getValue64(s, v.Args[1])
		}
		p := s.Prog(v.Op.Asm())
		p.To = obj.Addr{Type: obj.TYPE_MEM, Reg: wasm.REG_SP}
		ssagen.AddAux2(&p.To, ptr, combined)
		return true
	case *obj.LSym:
		if len(ptr.Args) == 0 || ptr.Args[0].OnWasmStack || ptr.Args[0].Op != ssa.OpSB || !symCanAddr32(aux) {
			return false
		}
		s.OnWasmStackSkipped--
		emitAddr32Sym(s, aux, combined)
		if isV128 {
			getValue128(s, v.Args[1])
		} else {
			getValue64(s, v.Args[1])
		}
		p := s.Prog(v.Op.Asm())
		p.To = obj.Addr{Type: obj.TYPE_CONST, Offset: 0}
		return true
	}
	return false
}

// logosGetValue32 lowers 32-bit Wasm values directly as native i32 operations
// whenever the value is OnWasmStack and its upper 32 bits are discarded.
func logosGetValue32(s *ssagen.State, v *ssa.Value) bool {
	if !v.OnWasmStack {
		return false
	}
	switch v.Op {
	case ssa.OpWasmI64Const:
		s.OnWasmStackSkipped--
		i32Const(s, int32(v.AuxInt))
		return true
	case ssa.OpWasmI64AddConst:
		s.OnWasmStackSkipped--
		getValue32(s, v.Args[0])
		if off := int32(v.AuxInt); off != 0 {
			i32Const(s, off)
			s.Prog(wasm.AI32Add)
		}
		return true
	case ssa.OpWasmI64Add:
		s.OnWasmStackSkipped--
		getValue32(s, v.Args[0])
		getValue32(s, v.Args[1])
		s.Prog(wasm.AI32Add)
		return true
	case ssa.OpWasmI64Sub:
		s.OnWasmStackSkipped--
		getValue32(s, v.Args[0])
		getValue32(s, v.Args[1])
		s.Prog(wasm.AI32Sub)
		return true
	case ssa.OpWasmI64Mul:
		s.OnWasmStackSkipped--
		getValue32(s, v.Args[0])
		getValue32(s, v.Args[1])
		s.Prog(wasm.AI32Mul)
		return true
	case ssa.OpWasmI64And:
		s.OnWasmStackSkipped--
		getValue32(s, v.Args[0])
		getValue32(s, v.Args[1])
		s.Prog(wasm.AI32And)
		return true
	case ssa.OpWasmI64Or:
		s.OnWasmStackSkipped--
		getValue32(s, v.Args[0])
		getValue32(s, v.Args[1])
		s.Prog(wasm.AI32Or)
		return true
	case ssa.OpWasmI64Xor:
		s.OnWasmStackSkipped--
		getValue32(s, v.Args[0])
		getValue32(s, v.Args[1])
		s.Prog(wasm.AI32Xor)
		return true
	case ssa.OpWasmLoweredAddr:
		if v.Aux == nil {
			s.OnWasmStackSkipped--
			getValue32(s, v.Args[0])
			if off := int32(v.AuxInt); off != 0 {
				i32Const(s, off)
				s.Prog(wasm.AI32Add)
			}
			return true
		}
		if sym, ok := v.Aux.(*obj.LSym); ok && len(v.Args) > 0 && !v.Args[0].OnWasmStack && v.Args[0].Op == ssa.OpSB && symCanAddr32(sym) && v.AuxInt >= 0 && v.AuxInt <= math.MaxInt32 {
			s.OnWasmStackSkipped--
			emitAddr32Sym(s, sym, v.AuxInt)
			return true
		}
	}
	return false
}
