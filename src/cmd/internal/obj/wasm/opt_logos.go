// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package wasm

import (
	"cmd/internal/obj"
)

const (
	// WasmAddr32 marks an AI32Const symbol reference that must fit in
	// non-text 32-bit linear memory and emit R_WASMADDR32.
	WasmAddr32 = 1 << 1
)

func isIgnorableProg(as obj.As) bool {
	switch as {
	case obj.ANOP, ANop, obj.ATEXT, obj.AFUNCDATA, obj.APCDATA:
		return true
	default:
		return false
	}
}

func nextRealProg(p *obj.Prog) *obj.Prog {
	for p != nil && isIgnorableProg(p.As) {
		p = p.Link
	}
	return p
}

// pruneDeadResumePoints unlinks unreferenced fallthrough ARESUMEPOINT Progs
// before maymorestack and ACALL resume points are inserted.
// Every AJMP TYPE_BRANCH target and every explicit resume point preceding
// runtime.deferreturn is preserved.
func pruneDeadResumePoints(ctxt *obj.Link, s *obj.LSym) {
	if !ctxt.WasmProfile || ctxt.IsAsm || s.Func() == nil || s.Func().WasmImport != nil || s.Func().WasmExport != nil {
		return
	}
	jmpTargets := make(map[*obj.Prog]bool)
	for p := s.Func().Text; p != nil; p = p.Link {
		if p.As == obj.AJMP && p.To.Type == obj.TYPE_BRANCH {
			if target, ok := p.To.Val.(*obj.Prog); ok && target != nil {
				jmpTargets[target] = true
			}
		}
	}
	var prev *obj.Prog
	for p := s.Func().Text; p != nil; p = p.Link {
		if p.As != ARESUMEPOINT {
			prev = p
			continue
		}
		keep := jmpTargets[p]
		q := p.Link
		var qPrev = p
		for q != nil && (isIgnorableProg(q.As) || q.As == ARESUMEPOINT) {
			if jmpTargets[q] {
				keep = true
			}
			if q.As == ARESUMEPOINT && !jmpTargets[q] {
				// Coalesce consecutive resume points separated only by metadata/nops.
				qPrev.Link = q.Link
				q = q.Link
				continue
			}
			qPrev = q
			q = q.Link
		}
		if q != nil {
			if jmpTargets[q] {
				keep = true
			}
			if q.As == obj.ACALL && q.To.Sym != nil && q.To.Sym.Name == "runtime.deferreturn" {
				keep = true
			}
		}
		if !keep && prev != nil {
			prev.Link = p.Link
			continue
		}
		prev = p
	}
}

// fuseAddr32Get checks if an AGet TYPE_ADDR on REG_SP (NAME_AUTO or NAME_PARAM)
// is immediately followed by AI32WrapI64, and lowers it directly in 32-bit.
func fuseAddr32Get(p *obj.Prog, get obj.Prog, appendp func(p *obj.Prog, as obj.As, args ...obj.Addr) *obj.Prog) (*obj.Prog, bool) {
	if get.From.Reg != REG_SP {
		return p, false
	}
	nxt := nextRealProg(p.Link)
	if nxt == nil || nxt.As != AI32WrapI64 {
		return p, false
	}
	nxt.As = obj.ANOP
	p = appendp(p, AGet, regAddr(REG_SP))
	if get.From.Offset != 0 {
		p = appendp(p, AI32Const, constAddr(int64(int32(get.From.Offset))))
		p = appendp(p, AI32Add)
	}
	return p, true
}

// peepholeProgs eliminates redundant i64-extend/const + i32-wrap pairs before
// bytecode assembly.
func peepholeProgs(s *obj.LSym) {
	for p := s.Func().Text; p != nil; p = p.Link {
		switch p.As {
		case AI64ExtendI32U, AI64ExtendI32S:
			if nxt := nextRealProg(p.Link); nxt != nil && nxt.As == AI32WrapI64 {
				p.As = obj.ANOP
				nxt.As = obj.ANOP
			}
		case AI64Const:
			if p.From.Name == obj.NAME_NONE && p.From.Type == obj.TYPE_CONST {
				if nxt := nextRealProg(p.Link); nxt != nil && nxt.As == AI32WrapI64 {
					p.As = AI32Const
					p.From.Offset = int64(int32(p.From.Offset))
					nxt.As = obj.ANOP
				}
			}
		}
	}
}

// needsLocalSP reports whether caching global SP (global 0) in local 1 saves
// work without bloating the function body. Because global.get 0 and local.get 1
// are both 2 bytes while local SP caching adds local declarations, entry reloads,
// local.tee 1 on writes, and 4-byte reloads after every call, only cache local SP
// in call-free functions that read SP multiple times in backward loops.
func needsLocalSP(s *obj.LSym) bool {
	spGets := 0
	hasLoop := false
	for p := s.Func().Text; p != nil; p = p.Link {
		switch p.As {
		case ACall, ACallIndirect:
			return false
		case ALoop:
			hasLoop = true
		case AGet:
			if p.From.Type == obj.TYPE_REG && p.From.Reg == REG_SP {
				spGets++
			}
		}
	}
	return hasLoop && spGets >= 4
}

// isDeadLocalSPBeforeReturn reports whether an ASet REG_SP immediately precedes
// function return, making a local.tee 1 into local SP dead.
func isDeadLocalSPBeforeReturn(p *obj.Prog) bool {
	nxt := nextRealProg(p.Link)
	if nxt == nil {
		return false
	}
	if nxt.As == AReturn {
		return true
	}
	if nxt.As == AI32Const && nxt.From.Name == obj.NAME_NONE {
		if nxt2 := nextRealProg(nxt.Link); nxt2 != nil && nxt2.As == AReturn {
			return true
		}
	}
	return false
}
