// Copyright 2018 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package wasm

import (
	"bytes"
	"cmd/internal/obj"
	"cmd/internal/objabi"
	"cmd/internal/sys"
	"encoding/binary"
	"fmt"
	"internal/abi"
	"internal/buildcfg"
	"io"
	"math"
)

var Register = map[string]int16{
	"SP":    REG_SP,
	"CTXT":  REG_CTXT,
	"g":     REG_g,
	"RET0":  REG_RET0,
	"RET1":  REG_RET1,
	"RET2":  REG_RET2,
	"RET3":  REG_RET3,
	"PAUSE": REG_PAUSE,

	"R0":  REG_R0,
	"R1":  REG_R1,
	"R2":  REG_R2,
	"R3":  REG_R3,
	"R4":  REG_R4,
	"R5":  REG_R5,
	"R6":  REG_R6,
	"R7":  REG_R7,
	"R8":  REG_R8,
	"R9":  REG_R9,
	"R10": REG_R10,
	"R11": REG_R11,
	"R12": REG_R12,
	"R13": REG_R13,
	"R14": REG_R14,
	"R15": REG_R15,

	"F0":  REG_F0,
	"F1":  REG_F1,
	"F2":  REG_F2,
	"F3":  REG_F3,
	"F4":  REG_F4,
	"F5":  REG_F5,
	"F6":  REG_F6,
	"F7":  REG_F7,
	"F8":  REG_F8,
	"F9":  REG_F9,
	"F10": REG_F10,
	"F11": REG_F11,
	"F12": REG_F12,
	"F13": REG_F13,
	"F14": REG_F14,
	"F15": REG_F15,

	"F16": REG_F16,
	"F17": REG_F17,
	"F18": REG_F18,
	"F19": REG_F19,
	"F20": REG_F20,
	"F21": REG_F21,
	"F22": REG_F22,
	"F23": REG_F23,
	"F24": REG_F24,
	"F25": REG_F25,
	"F26": REG_F26,
	"F27": REG_F27,
	"F28": REG_F28,
	"F29": REG_F29,
	"F30": REG_F30,
	"F31": REG_F31,

	"V0":  REG_V0,
	"V1":  REG_V1,
	"V2":  REG_V2,
	"V3":  REG_V3,
	"V4":  REG_V4,
	"V5":  REG_V5,
	"V6":  REG_V6,
	"V7":  REG_V7,
	"V8":  REG_V8,
	"V9":  REG_V9,
	"V10": REG_V10,
	"V11": REG_V11,
	"V12": REG_V12,
	"V13": REG_V13,
	"V14": REG_V14,
	"V15": REG_V15,

	"PC_B": REG_PC_B,
}

// GoFuncTypeIndex is the type section index of the Go function signature
// (PC_B i32) -> (i32). Must match newTypes in cmd/link/internal/wasm.
const GoFuncTypeIndex = 0

// EmptyFuncTypeIndex is the type section index of the function signature
// () -> (), used for all tags and as the underlying function type of
// ContinuationTypeIndex under GOWASM=stackswitch.
// Must match initStackSwitchingTypes in cmd/link/internal/wasm.
const EmptyFuncTypeIndex = 1

// ContinuationTypeIndex is the type section index of the continuation type
// (cont $EmptyFuncTypeIndex) under GOWASM=stackswitch.
// Must match initStackSwitchingTypes in cmd/link/internal/wasm.
const ContinuationTypeIndex = 2

// Wasm tag indices declared by the linker under GOWASM=stackswitch. Throw and
// TryTable take ExitTagIndex as a required constant operand; Suspend takes
// YieldTagIndex. Must match wasmYieldTag and wasmExitTag in
// runtime/stackswitch_wasmx.go.
const (
	// YieldTagIndex is the index of the $yield tag, which Suspend and
	// Resume use to switch goroutine continuations.
	YieldTagIndex = 0
	// ExitTagIndex is the index of the $exit tag, which Throw raises to
	// unwind to an enclosing TryTable and return to the host.
	ExitTagIndex = 1
	// NumTags is the number of Wasm tags declared under GOWASM=stackswitch.
	NumTags = 2
)

// tagOperand validates and returns the tag index in p.From of instruction p
// (Throw, TryTable, or Suspend), which must be wantTag. If the operand is
// missing, non-constant, not wantTag, or followed by extra operands,
// tagOperand reports a diagnostic and returns 0.
func tagOperand(ctxt *obj.Link, p *obj.Prog, wantTag uint64) uint64 {
	switch {
	case p.From.Type == obj.TYPE_NONE:
		ctxt.Diag("%v: missing tag operand", p)
	case p.To.Type != obj.TYPE_NONE || p.Reg != 0 || len(p.RestArgs) > 0:
		ctxt.Diag("%v: unexpected extra operand", p)
	case p.From.Type != obj.TYPE_CONST:
		ctxt.Diag("%v: tag operand must be a constant", p)
	case p.From.Offset < 0 || p.From.Offset >= NumTags:
		ctxt.Diag("%v: bad tag %d", p, p.From.Offset)
	case uint64(p.From.Offset) != wantTag:
		ctxt.Diag("%v: bad tag %d (want %d)", p, p.From.Offset, wantTag)
	default:
		return uint64(p.From.Offset)
	}
	return 0
}

var registerNames []string

func init() {
	obj.RegisterRegister(MINREG, MAXREG, rconv)
	obj.RegisterOpcode(obj.ABaseWasm, Anames)

	registerNames = make([]string, MAXREG-MINREG)
	for name, reg := range Register {
		registerNames[reg-MINREG] = name
	}
	registerNames[REG_FRAMEOFF-MINREG] = "FRAMEOFF" // not available to assembly
}

func rconv(r int) string {
	return registerNames[r-MINREG]
}

var unaryDst = map[obj.As]bool{
	ASet:          true,
	ATee:          true,
	ACall:         true,
	ACallIndirect: true,
	ABr:           true,
	ABrIf:         true,
	ABrTable:      true,
	AI32Store:     true,
	AI64Store:     true,
	AF32Store:     true,
	AF64Store:     true,
	AI32Store8:    true,
	AI32Store16:   true,
	AI64Store8:    true,
	AI64Store16:   true,
	AI64Store32:   true,
	AV128Store:    true,
	ACALLNORESUME: true,
}

var Linkwasm = obj.LinkArch{
	Arch:       sys.ArchWasm,
	Init:       instinit,
	Preprocess: preprocess,
	Assemble:   assemble,
	UnaryDst:   unaryDst,
}

// Linkwasm32 uses the wasm backend with 32-bit pointers.
var Linkwasm32 = obj.LinkArch{
	Arch:       sys.ArchWasm32,
	Init:       instinit,
	Preprocess: preprocess,
	Assemble:   assemble,
	UnaryDst:   unaryDst,
}

var (
	morestack             *obj.LSym
	morestackNoCtxt       *obj.LSym
	sigpanic              *obj.LSym
	deferreturn           *obj.LSym
	panicStart            *obj.LSym
	wasm_unwind_stop      *obj.LSym
	wasmGoexitResume      *obj.LSym
	wasmUnwindOff         *obj.LSym
	wasm_pc_f_loop_export *obj.LSym
	wasmExportCall        *obj.LSym
	runtimeNotInitialized *obj.LSym

	// Pending recoveries across host calls, under GOWASM=stackswitch
	// (see runtime.wasmHostLevel).
	wasmUnwindPending *obj.LSym
	wasmImportPending *obj.LSym
)

const (
	/* mark flags */
	WasmImport = 1 << 0
)

type wasmPCRelocMarker struct{}

func wasmPCAddr(s *obj.LSym, offset int64) obj.Addr {
	return obj.Addr{
		Type:   obj.TYPE_ADDR,
		Name:   obj.NAME_EXTERN,
		Sym:    s,
		Offset: offset,
		Val:    wasmPCRelocMarker{},
	}
}

const (
	// This is a special wasm module name that when used as the module name
	// in //go:wasmimport will cause the generated code to pass the stack pointer
	// directly to the imported function. In other words, any function that
	// uses the gojs module understands the internal Go WASM ABI directly.
	GojsModule = "gojs"
)

func instinit(ctxt *obj.Link) {
	morestack = ctxt.Lookup("runtime.morestack")
	morestackNoCtxt = ctxt.Lookup("runtime.morestack_noctxt")
	sigpanic = ctxt.LookupABI("runtime.sigpanic", obj.ABIInternal)
	deferreturn = ctxt.LookupABI("runtime.deferreturn", obj.ABIInternal)
	panicStart = ctxt.LookupABI("runtime.(*_panic).start", obj.ABIInternal)
	wasm_unwind_stop = ctxt.Lookup("wasm_unwind_stop")
	wasmGoexitResume = ctxt.LookupABI("runtime.wasmGoexitResume", obj.ABIInternal)
	wasmUnwindOff = ctxt.Lookup("runtime.wasmUnwindOff")
	wasm_pc_f_loop_export = ctxt.Lookup("wasm_pc_f_loop_export")
	// Looked up in every build, like wasm_pc_f_loop_export; only
	// GOWASM=stackswitch builds refer to it.
	wasmExportCall = ctxt.Lookup("wasm_export_call")
	runtimeNotInitialized = ctxt.Lookup("runtime.notInitialized")
	wasmUnwindPending = ctxt.Lookup("runtime.wasmUnwindPending")
	wasmImportPending = ctxt.Lookup("runtime.wasmImportPending")
}

func preprocess(ctxt *obj.Link, s *obj.LSym, newprog obj.ProgAlloc) {
	appendp := func(p *obj.Prog, as obj.As, args ...obj.Addr) *obj.Prog {
		if p.As != obj.ANOP {
			p2 := obj.Appendp(p, newprog)
			p2.Pc = p.Pc
			p = p2
		}
		p.As = as
		switch len(args) {
		case 0:
			p.From = obj.Addr{}
			p.To = obj.Addr{}
		case 1:
			if unaryDst[as] {
				p.From = obj.Addr{}
				p.To = args[0]
			} else {
				p.From = args[0]
				p.To = obj.Addr{}
			}
		case 2:
			p.From = args[0]
			p.To = args[1]
		default:
			panic("bad args")
		}
		return p
	}
	appendIndirectIndex := func(p *obj.Prog) *obj.Prog {
		if ctxt.Arch.PtrSize == 4 {
			// wasm32 function values contain non-zero call_indirect handles.
			return appendp(p, AI32WrapI64)
		}
		p = appendp(p, AI64Const, constAddr(16))
		p = appendp(p, AI64ShrU)
		return appendp(p, AI32WrapI64)
	}

	framesize := s.Func().Text.To.Offset
	if framesize < 0 {
		panic("bad framesize")
	}
	s.Func().Args = s.Func().Text.To.Val.(int32)
	s.Func().Locals = int32(framesize)

	// If the function exists just to call out to a wasmimport, then
	// generate the code to translate from our internal Go-stack
	// based call convention to the native webassembly call convention.
	if s.Func().WasmImport != nil {
		genWasmImportWrapper(ctxt, s, appendp)

		// It should be 0 already, but we'll set it to 0 anyway just to be sure
		// that the code below which adds frame expansion code to the function body
		// isn't run. We don't want the frame expansion code because our function
		// body is just the code to translate and call the imported function.
		framesize = 0
	} else if s.Func().WasmExport != nil {
		genWasmExportWrapper(ctxt, s, appendp)
	}

	// frameStart is the last instruction of the prologue's frame setup,
	// after which SP points to this frame. Without a frame to allocate, it is
	// the TEXT instruction: SP at entry points to this frame, and there is no
	// stack check, since framesize 0 implies NOSPLIT (below).
	frameStart := s.Func().Text
	if framesize > 0 && s.Func().WasmExport == nil { // genWasmExportWrapper has its own prologue generation
		p := s.Func().Text
		p = appendp(p, AGet, regAddr(REG_SP))
		p = appendp(p, AI32Const, constAddr(framesize))
		p = appendp(p, AI32Sub)
		p = appendp(p, ASet, regAddr(REG_SP))
		p.Spadj = int32(framesize)
		frameStart = p
	}

	// If the framesize is 0, then imply nosplit because it's a specially
	// generated function.
	needMoreStack := framesize > 0 && !s.Func().Text.From.Sym.NoSplit()

	// If the maymorestack debug option is enabled, insert the
	// call to maymorestack *before* processing resume points so
	// we can construct a resume point after maymorestack for
	// morestack to resume at.
	var pMorestack = s.Func().Text
	if needMoreStack && ctxt.Flag_maymorestack != "" {
		p := pMorestack

		// Save REGCTXT on the stack.
		const tempFrame = 8
		p = appendp(p, AGet, regAddr(REG_SP))
		p = appendp(p, AI32Const, constAddr(tempFrame))
		p = appendp(p, AI32Sub)
		p = appendp(p, ASet, regAddr(REG_SP))
		p.Spadj = tempFrame
		ctxtp := obj.Addr{
			Type:   obj.TYPE_MEM,
			Reg:    REG_SP,
			Offset: 0,
		}
		p = appendp(p, AMOVD, regAddr(REGCTXT), ctxtp)

		// maymorestack must not itself preempt because we
		// don't have full stack information, so this can be
		// ACALLNORESUME.
		p = appendp(p, ACALLNORESUME, constAddr(0))
		// See ../x86/obj6.go
		sym := ctxt.LookupABI(ctxt.Flag_maymorestack, s.ABI())
		p.To = obj.Addr{Type: obj.TYPE_MEM, Name: obj.NAME_EXTERN, Sym: sym}

		// Restore REGCTXT.
		p = appendp(p, AMOVD, ctxtp, regAddr(REGCTXT))
		p = appendp(p, AGet, regAddr(REG_SP))
		p = appendp(p, AI32Const, constAddr(tempFrame))
		p = appendp(p, AI32Add)
		p = appendp(p, ASet, regAddr(REG_SP))
		p.Spadj = -tempFrame

		// Add an explicit ARESUMEPOINT after maymorestack for
		// morestack to resume at. Under GOWASM=stackswitch,
		// morestack returns to the stack check instead, which
		// needs no resume point, only a PC after the SP
		// adjustment above: the NOP gets one, and the first
		// instruction of the stack check replaces it.
		if buildcfg.GOWASM.StackSwitch {
			pMorestack = appendp(p, obj.ANOP)
		} else {
			pMorestack = appendp(p, ARESUMEPOINT)
		}
	}

	// Introduce resume points for CALL instructions (except under
	// GOWASM=stackswitch) and collect explicit resume points.
	numResumePoints := 0
	var opens []*obj.Prog // explicit Block, Loop, If, or TryTable; innermost last
	openTryTables := 0    // the number of TryTables in opens
	pc := int64(0)        // pc is only incremented when necessary, this avoids bloat of the BrTable instruction
	var tableIdxs []uint64
	tablePC := int64(0)
	var unwindTargetProg, goexitTarget *obj.Prog
	base := ctxt.PosTable.Pos(s.Func().Text.Pos).Base()
	for p := s.Func().Text; p != nil; p = p.Link {
		prevBase := base
		base = ctxt.PosTable.Pos(p.Pos).Base()
		switch p.As {
		case ATryTable:
			// TryTable's catch clause branches to label 0, the construct
			// immediately enclosing the TryTable, which must be an explicit
			// Block with the empty block type (no parameters, no results).
			if n := len(opens); n == 0 || opens[n-1].As != ABlock || opens[n-1].From.Offset != 0 {
				ctxt.Diag("%v: TryTable must be directly inside a Block with no parameters or results", p)
			}
			opens = append(opens, p)
			openTryTables++

		case ABlock, ALoop, AIf:
			opens = append(opens, p)

		case AEnd:
			if len(opens) == 0 {
				ctxt.Diag("%v: End without block", p)
				continue
			}
			if opens[len(opens)-1].As == ATryTable {
				openTryTables--
			}
			opens = opens[:len(opens)-1]

		case ARESUMEPOINT:
			if len(opens) != 0 {
				ctxt.Diag("%v: RESUMEPOINT can only be used on toplevel", p)
				// Drop it: assemble runs despite errors (see obj.Flushplist)
				// and cannot encode RESUMEPOINT.
				p.As = obj.ANOP
				continue
			}
			p.As = AEnd
			for tablePC <= pc {
				tableIdxs = append(tableIdxs, uint64(numResumePoints))
				tablePC++
			}
			numResumePoints++
			pc++

		case obj.ACALL:
			// Under GOWASM=stackswitch, nothing re-enters a function after
			// a call: a goroutine switch suspends the Wasm stack instead of
			// unwinding it, and a recovered panic runs the function's exit
			// sequence in its handler. So a call needs no resume point, and
			// may be in a block. It still advances the PC (below), so that
			// return addresses and pc-value tables stay the same.
			//
			// A call may not be inside a TryTable: if the TryTable caught
			// a $exit thrown by the callee, execution would continue after
			// the TryTable without the call's unwind check, and with the
			// callee's frame and the return address still on the Go stack.
			if !buildcfg.GOWASM.StackSwitch {
				if len(opens) != 0 {
					ctxt.Diag("%v: CALL can only be used on toplevel, try CALLNORESUME instead", p)
					// Drop it: lowering a CALL needs the resume point after it.
					p.As = obj.ANOP
					continue
				}
				appendp(p, ARESUMEPOINT)
			} else if openTryTables != 0 {
				ctxt.Diag("%v: CALL cannot be used inside TryTable", p)
				continue
			}
			// Record the instruction targeted by runtime.recovery when unwinding
			// a recovered panic: the first deferreturn call, which the linker's
			// computeDeferReturn records in _func.deferreturn, or the
			// instruction after Goexit's call to _panic.start. Under
			// GOWASM=stackswitch the function gets an unwind handler for it
			// (see appendUnwindHandler).
			if p.To.Sym == deferreturn {
				if goexitTarget != nil && buildcfg.GOWASM.StackSwitch {
					ctxt.Diag("%v: %s has more than one panic recovery target", p, s.Name)
				}
				if unwindTargetProg == nil {
					unwindTargetProg = p
				}
			} else if p.To.Sym == panicStart && s.Name == "runtime.Goexit" {
				if unwindTargetProg != nil && buildcfg.GOWASM.StackSwitch {
					ctxt.Diag("%v: %s has more than one panic recovery target", p, s.Name)
				}
				goexitTarget = p.Link
				unwindTargetProg = goexitTarget
			}

		case ABrTable:
			if p.To.Type == obj.TYPE_BRANCH && len(opens) != 0 {
				ctxt.Diag("%v: jump table can only be used on toplevel", p)
				p.As = obj.ANOP
				continue
			}
		}

		p.Pc = pc

		// Increase pc whenever some pc-value table needs a new entry. Don't increase it
		// more often to avoid bloat of the BrTable instruction.
		// The "base != prevBase" condition detects inlined instructions. They are an
		// implicit call, so entering and leaving this section affects the stack trace.
		if p.As == ACALLNORESUME || p.As == obj.ANOP || p.As == ANop || p.Spadj != 0 || base != prevBase ||
			p.As == obj.ACALL && buildcfg.GOWASM.StackSwitch {
			pc++
			if p.To.Sym == sigpanic {
				// The panic stack trace expects the PC at the call of sigpanic,
				// not the next one. However, runtime.Caller subtracts 1 from the
				// PC. To make both PC and PC-1 work (have the same line number),
				// we advance the PC by 2 at sigpanic.
				pc++
			}
		}
	}
	if len(opens) != 0 {
		ctxt.Diag("%v: unclosed %v", opens[len(opens)-1], opens[len(opens)-1].As)
	}
	tableIdxs = append(tableIdxs, uint64(numResumePoints))
	if buildcfg.GOWASM.StackSwitch && s.Name == "runtime.Goexit" && goexitTarget == nil {
		// Without it, a panic recovered by a deferred call that Goexit
		// runs would not resume Goexit.
		ctxt.Diag("%s: no call to runtime.(*_panic).start", s.Name)
	}
	// Under GOWASM=stackswitch, append a self-contained unwind handler (with
	// PCs after the body) for functions with a recovery target, and record
	// the frame's stack offset in FRAMEOFF after the prologue.
	hasUnwind := unwindTargetProg != nil && buildcfg.GOWASM.StackSwitch
	var handler *obj.Prog
	if hasUnwind {
		last := s.Func().Text
		for last.Link != nil {
			last = last.Link
		}
		handler, pc = appendUnwindHandler(ctxt, s, last, unwindTargetProg, goexitTarget != nil, pc+1, newprog)

		// FRAMEOFF = g.stack.hi - SP. Linear memory addresses fit in 32
		// bits on Wasm, so loading the low 32 bits of g.stack.hi is enough.
		// Give these instructions next.Pc so pcsp reflects the post-prologue
		// SP delta (at frameStart.Pc, pcsp still reflects the caller's SP).
		next := frameStart.Link
		p := frameStart
		p = appendp(p, AGet, regAddr(REGG))
		p = appendp(p, AI32WrapI64)
		p = appendp(p, AI32Load, constAddr(int64(ctxt.Arch.PtrSize))) // g.stack.hi
		p = appendp(p, AGet, regAddr(REG_SP))
		p = appendp(p, AI32Sub)
		p = appendp(p, ASet, regAddr(REG_FRAMEOFF))
		if next != nil {
			for q := frameStart.Link; q != next; q = q.Link {
				q.Pc = next.Pc
			}
		}
	}

	s.Size = pc + 1
	if ctxt.Arch.PtrSize == 4 {
		// Keep the standard PC-to-function table's minimum function spacing.
		s.Size = max(s.Size, abi.MINFUNC)
	}
	if pc >= 1<<16 {
		ctxt.Diag("function too big: %s exceeds 65536 blocks", s)
	}

	if needMoreStack {
		p := pMorestack

		// With GOWASM=stackswitch, morestack returns to the
		// prologue, which loops to check again, as on other
		// architectures (CALL morestack; JMP start).
		var loop *obj.Prog
		if buildcfg.GOWASM.StackSwitch {
			p = appendp(p, ALoop)
			loop = p
		}

		if framesize <= abi.StackSmall {
			// small stack: SP <= stackguard
			// Get SP
			// Get g
			// I32WrapI64
			// I32Load $stackguard0
			// I32GtU

			p = appendp(p, AGet, regAddr(REG_SP))
			p = appendp(p, AGet, regAddr(REGG))
			p = appendp(p, AI32WrapI64)
			p = appendp(p, AI32Load, constAddr(2*int64(ctxt.Arch.PtrSize))) // G.stackguard0
			p = appendp(p, AI32LeU)
		} else {
			// large stack: SP-framesize <= stackguard-StackSmall
			//              SP <= stackguard+(framesize-StackSmall)
			// Get SP
			// Get g
			// I32WrapI64
			// I32Load $stackguard0
			// I32Const $(framesize-StackSmall)
			// I32Add
			// I32GtU

			p = appendp(p, AGet, regAddr(REG_SP))
			p = appendp(p, AGet, regAddr(REGG))
			p = appendp(p, AI32WrapI64)
			p = appendp(p, AI32Load, constAddr(2*int64(ctxt.Arch.PtrSize))) // G.stackguard0
			p = appendp(p, AI32Const, constAddr(framesize-abi.StackSmall))
			p = appendp(p, AI32Add)
			p = appendp(p, AI32LeU)
		}
		// TODO(neelance): handle wraparound case

		p = appendp(p, AIf)
		// This CALL does *not* have a resume point after it
		// (we already inserted all of the resume points).
		// Without GOWASM=stackswitch, morestack resumes at
		// the *previous* resume point (typically, the
		// beginning of the function) and performs the
		// morestack check again, so we don't need an explicit
		// loop like other architectures.
		p = appendp(p, obj.ACALL, constAddr(0))
		if s.Func().Text.From.Sym.NeedCtxt() {
			p.To = obj.Addr{Type: obj.TYPE_MEM, Name: obj.NAME_EXTERN, Sym: morestack}
		} else {
			p.To = obj.Addr{Type: obj.TYPE_MEM, Name: obj.NAME_EXTERN, Sym: morestackNoCtxt}
		}
		if loop != nil {
			p = appendp(p, ABr)
			p.To = obj.Addr{Type: obj.TYPE_BRANCH, Val: loop}
		}
		p = appendp(p, AEnd)
		if loop != nil {
			p = appendp(p, AEnd)
		}
	}

	resumeIdx := func(p *obj.Prog) uint64 {
		return tableIdxs[min(p.Pc, int64(len(tableIdxs)-1))] // the last entry is the default
	}

	// record the branches targeting the entry loop and the unwind exit,
	// their targets will be filled in later
	var entryPointLoopBranches []*obj.Prog
	var unwindExitBranches []*obj.Prog
	var handlerBranches []*obj.Prog // the unwind branches of calls in the handler
	inHandler := false
	currentExplicitDepth := 0
	for p := s.Func().Text; p != nil; p = p.Link {
		if p == handler {
			inHandler = true
		}
		switch p.As {
		case ABlock, ALoop, AIf, ATryTable:
			currentExplicitDepth++
		case AEnd:
			// A resume point is an End at depth 0. Its Block is added later.
			if currentExplicitDepth > 0 {
				currentExplicitDepth--
			}
		}

		switch p.As {
		case obj.AJMP:
			jmp := *p
			p.As = obj.ANOP

			if jmp.To.Type == obj.TYPE_BRANCH {
				// jump to basic block
				target := jmp.To.Val.(*obj.Prog)
				if idx, here := resumeIdx(target), resumeIdx(p); idx > here {
					// Branch out of the currentExplicitDepth explicit blocks,
					// then over the idx-here-1 resume points before the target.
					p = appendp(p, ABr, constAddr(int64(currentExplicitDepth)+int64(idx-here-1)))
					break
				}
				p = appendp(p, AI32Const, constAddr(target.Pc))
				p = appendp(p, ASet, regAddr(REG_PC_B)) // write next basic block to PC_B
				p = appendp(p, ABr)                     // jump to beginning of entryPointLoop
				entryPointLoopBranches = append(entryPointLoopBranches, p)
				break
			}

			// low-level WebAssembly call to function
			switch jmp.To.Type {
			case obj.TYPE_MEM:
				if !notUsePC_B[jmp.To.Sym.Name] {
					// Set PC_B parameter to function entry.
					p = appendp(p, AI32Const, constAddr(0))
				}
				p = appendp(p, ACall, jmp.To)

			case obj.TYPE_NONE:
				// (target PC is on stack)
				p = appendIndirectIndex(p)

				// Set PC_B parameter to function entry.
				// We need to push this before pushing the table index,
				// so temporarily pop the index, using REG_PC_B as a
				// scratch register, and push it back after pushing 0.
				p = appendp(p, ASet, regAddr(REG_PC_B))
				p = appendp(p, AI32Const, constAddr(0))
				p = appendp(p, AGet, regAddr(REG_PC_B))

				p = appendp(p, ACallIndirect)

			default:
				panic("bad target for JMP")
			}

			p = appendp(p, AReturn)

		case ABrTable:
			if p.To.Type != obj.TYPE_BRANCH {
				break
			}

			// jump table, one BrTable for each basic block
			var targets []*obj.Prog
			last := p
			badTarget := false
			for q := p; q != nil && q.As == ABrTable && q.To.Type == obj.TYPE_BRANCH; q = q.Link {
				target, ok := q.To.Val.(*obj.Prog)
				if !ok || target == nil {
					ctxt.Diag("%v: BrTable target is not a valid branch", q)
					badTarget = true
				} else {
					targets = append(targets, target)
				}
				last = q
			}
			p.Link = last.Link
			p.As = obj.ANOP
			if badTarget {
				break
			}
			if numResumePoints == 0 {
				ctxt.Diag("%v: BrTable is not supported in assembly", p)
				break
			}

			// Branch directly to the basic blocks after the jump table, the
			// Blocks ending at their resume points are still open. The basic
			// blocks before it can only be reached via entryPointLoop.
			here := resumeIdx(p)
			var loopTargets []*obj.Prog
			loopIdxs := make(map[uint64]uint64) // resume index -> index in loopTargets
			for _, target := range targets {
				idx := resumeIdx(target)
				if idx > here {
					continue
				}
				if _, ok := loopIdxs[idx]; !ok {
					loopIdxs[idx] = uint64(len(loopTargets))
					loopTargets = append(loopTargets, target)
				}
			}
			idxs := make([]uint64, len(targets))
			for i, target := range targets {
				idx := resumeIdx(target)
				if idx > here {
					idxs[i] = uint64(len(loopTargets)) + idx - here - 1
				} else {
					idxs[i] = loopIdxs[idx]
				}
			}

			if len(loopTargets) > 0 {
				// keep the index in PC_B while entering the Blocks
				p = appendp(p, ASet, regAddr(REG_PC_B))
				for range loopTargets {
					p = appendp(p, ABlock)
				}
				p = appendp(p, AGet, regAddr(REG_PC_B))
			}
			p = appendp(p, ABrTable, obj.Addr{Val: idxs})
			for _, target := range loopTargets {
				p = appendp(p, AEnd)
				p = appendp(p, AI32Const, constAddr(target.Pc))
				p = appendp(p, ASet, regAddr(REG_PC_B)) // write next basic block to PC_B
				p = appendp(p, ABr)                     // jump to beginning of entryPointLoop
				entryPointLoopBranches = append(entryPointLoopBranches, p)
			}

		case obj.ACALL, ACALLNORESUME:
			call := *p
			p.As = obj.ANOP

			// A call that ends the function's body (under
			// GOWASM=stackswitch, a CALL has no resume point after it)
			// is followed by nothing, or by the unwind handler, whose PCs
			// start one past the body's (see appendUnwindHandler). Its
			// return address is call.Pc+1 either way: a call advances
			// the PC by one, and sigpanic advances it by two but expects
			// one less, as below.
			pcAfterCall := call.Pc + 1
			if call.Link != nil && call.Link != handler {
				pcAfterCall = call.Link.Pc
				if call.To.Sym == sigpanic {
					pcAfterCall-- // sigpanic expects to be called without advancing the pc
				}
			}

			// SP -= 8
			p = appendp(p, AGet, regAddr(REG_SP))
			p = appendp(p, AI32Const, constAddr(8))
			p = appendp(p, AI32Sub)
			p = appendp(p, ASet, regAddr(REG_SP))

			// write return address to Go stack
			p = appendp(p, AGet, regAddr(REG_SP))
			p = appendp(p, AI64Const, wasmPCAddr(s, pcAfterCall))
			p = appendp(p, AI64Store, constAddr(0))

			// low-level WebAssembly call to function
			switch call.To.Type {
			case obj.TYPE_MEM:
				if !notUsePC_B[call.To.Sym.Name] {
					// Set PC_B parameter to function entry.
					p = appendp(p, AI32Const, constAddr(0))
				}
				p = appendp(p, ACall, call.To)

			case obj.TYPE_NONE:
				// (target PC is on stack)
				p = appendIndirectIndex(p)

				// Set PC_B parameter to function entry.
				// We need to push this before pushing the table index,
				// so temporarily pop the index, using PC_B as a
				// scratch register, and push it back after pushing 0.
				p = appendp(p, ASet, regAddr(REG_PC_B))
				p = appendp(p, AI32Const, constAddr(0))
				p = appendp(p, AGet, regAddr(REG_PC_B))

				p = appendp(p, ACallIndirect)

			default:
				panic("bad target for CALL")
			}

			// return value of call is on the top of the stack, indicating whether to unwind the WebAssembly stack
			if call.As == ACALLNORESUME && call.To.Sym != sigpanic { // sigpanic unwinds the stack, but it never resumes
				// trying to unwind WebAssembly stack but call has no resume point, terminate with error
				p = appendp(p, AIf)
				p = appendp(p, obj.AUNDEF)
				p = appendp(p, AEnd)
			} else {
				// On unwind (callee returned 1), branch to the handler loop or unwindExit.
				p = appendp(p, ABrIf)
				if inHandler {
					handlerBranches = append(handlerBranches, p)
				} else {
					unwindExitBranches = append(unwindExitBranches, p)
				}
			}

		case obj.ARET, ARETUNWIND:
			ret := *p
			p.As = obj.ANOP

			if framesize > 0 {
				// SP += framesize
				p = appendp(p, AGet, regAddr(REG_SP))
				p = appendp(p, AI32Const, constAddr(framesize))
				p = appendp(p, AI32Add)
				p = appendp(p, ASet, regAddr(REG_SP))
				// TODO(neelance): This should theoretically set Spadj, but it only works without.
				// p.Spadj = int32(-framesize)
			}

			if ret.To.Type == obj.TYPE_MEM {
				// Set PC_B parameter to function entry.
				p = appendp(p, AI32Const, constAddr(0))

				// low-level WebAssembly call to function
				p = appendp(p, ACall, ret.To)
				p = appendp(p, AReturn)
				break
			}

			// SP += 8
			p = appendp(p, AGet, regAddr(REG_SP))
			p = appendp(p, AI32Const, constAddr(8))
			p = appendp(p, AI32Add)
			p = appendp(p, ASet, regAddr(REG_SP))

			if ret.As == ARETUNWIND {
				// function needs to unwind the WebAssembly stack, return 1
				p = appendp(p, AI32Const, constAddr(1))
				p = appendp(p, AReturn)
				break
			}

			// not unwinding the WebAssembly stack, return 0
			p = appendp(p, AI32Const, constAddr(0))
			p = appendp(p, AReturn)
		}
	}

	for p := s.Func().Text; p != nil; p = p.Link {
		switch p.From.Name {
		case obj.NAME_AUTO:
			p.From.Offset += framesize
		case obj.NAME_PARAM:
			p.From.Reg = REG_SP
			p.From.Offset += framesize + 8 // parameters are after the frame and the 8-byte return address
		}

		switch p.To.Name {
		case obj.NAME_AUTO:
			p.To.Offset += framesize
		case obj.NAME_PARAM:
			p.To.Reg = REG_SP
			p.To.Offset += framesize + 8 // parameters are after the frame and the 8-byte return address
		}

		switch p.As {
		case AGet:
			if p.From.Type == obj.TYPE_ADDR {
				get := *p
				p.As = obj.ANOP

				switch get.From.Name {
				case obj.NAME_EXTERN:
					p = appendp(p, AI64Const, get.From)
				case obj.NAME_AUTO, obj.NAME_PARAM:
					p = appendp(p, AGet, regAddr(get.From.Reg))
					if get.From.Reg == REG_SP {
						p = appendp(p, AI64ExtendI32U)
					}
					if get.From.Offset != 0 {
						p = appendp(p, AI64Const, constAddr(get.From.Offset))
						p = appendp(p, AI64Add)
					}
				default:
					panic("bad Get: invalid name")
				}
			}

		case AI32Load, AI64Load, AF32Load, AF64Load, AI32Load8S, AI32Load8U, AI32Load16S, AI32Load16U,
			AI64Load8S, AI64Load8U, AI64Load16S, AI64Load16U, AI64Load32S, AI64Load32U, AV128Load,
			AV128Load8x8S, AV128Load8x8U, AV128Load16x4S, AV128Load16x4U, AV128Load32x2S, AV128Load32x2U,
			AV128Load8Splat, AV128Load16Splat, AV128Load32Splat, AV128Load64Splat, AV128Load32Zero, AV128Load64Zero:
			if p.From.Type == obj.TYPE_MEM {
				as := p.As
				from := p.From

				p.As = AGet
				p.From = regAddr(from.Reg)

				if from.Reg != REG_SP {
					p = appendp(p, AI32WrapI64)
				}

				p = appendp(p, as, constAddr(from.Offset))
			}

		case AMOVB, AMOVH, AMOVW, AMOVD:
			mov := *p
			p.As = obj.ANOP

			var loadAs obj.As
			var storeAs obj.As
			switch mov.As {
			case AMOVB:
				loadAs = AI64Load8U
				storeAs = AI64Store8
			case AMOVH:
				loadAs = AI64Load16U
				storeAs = AI64Store16
			case AMOVW:
				loadAs = AI64Load32U
				storeAs = AI64Store32
			case AMOVD:
				loadAs = AI64Load
				storeAs = AI64Store
			}

			appendValue := func() {
				switch mov.From.Type {
				case obj.TYPE_CONST:
					p = appendp(p, AI64Const, constAddr(mov.From.Offset))

				case obj.TYPE_ADDR:
					switch mov.From.Name {
					case obj.NAME_NONE, obj.NAME_PARAM, obj.NAME_AUTO:
						p = appendp(p, AGet, regAddr(mov.From.Reg))
						if mov.From.Reg == REG_SP {
							p = appendp(p, AI64ExtendI32U)
						}
						p = appendp(p, AI64Const, constAddr(mov.From.Offset))
						p = appendp(p, AI64Add)
					case obj.NAME_EXTERN:
						p = appendp(p, AI64Const, mov.From)
					default:
						panic("bad name for MOV")
					}

				case obj.TYPE_REG:
					p = appendp(p, AGet, mov.From)
					if mov.From.Reg == REG_SP {
						p = appendp(p, AI64ExtendI32U)
					}

				case obj.TYPE_MEM:
					p = appendp(p, AGet, regAddr(mov.From.Reg))
					if mov.From.Reg != REG_SP {
						p = appendp(p, AI32WrapI64)
					}
					p = appendp(p, loadAs, constAddr(mov.From.Offset))

				default:
					panic("bad MOV type")
				}
			}

			switch mov.To.Type {
			case obj.TYPE_REG:
				appendValue()
				if mov.To.Reg == REG_SP {
					p = appendp(p, AI32WrapI64)
				}
				p = appendp(p, ASet, mov.To)

			case obj.TYPE_MEM:
				switch mov.To.Name {
				case obj.NAME_NONE, obj.NAME_PARAM:
					p = appendp(p, AGet, regAddr(mov.To.Reg))
					if mov.To.Reg != REG_SP {
						p = appendp(p, AI32WrapI64)
					}
				case obj.NAME_EXTERN:
					p = appendp(p, AI32Const, obj.Addr{Type: obj.TYPE_ADDR, Name: obj.NAME_EXTERN, Sym: mov.To.Sym})
				default:
					panic("bad MOV name")
				}
				appendValue()
				p = appendp(p, storeAs, constAddr(mov.To.Offset))

			default:
				panic("bad MOV type")
			}
		}
	}

	{
		if hasUnwind {
			for _, b := range handlerBranches {
				b.To = obj.Addr{Type: obj.TYPE_BRANCH, Val: handler}
			}
		}
		p := s.Func().Text
		if len(unwindExitBranches) > 0 || hasUnwind {
			p = appendp(p, ABlock) // unwindExit: enters unwind handler (if hasUnwind) or returns 1
			for _, b := range unwindExitBranches {
				b.To = obj.Addr{Type: obj.TYPE_BRANCH, Val: p}
			}
		}
		if len(entryPointLoopBranches) > 0 {
			p = appendp(p, ALoop) // entryPointLoop, used to jump between basic blocks
			for _, b := range entryPointLoopBranches {
				b.To = obj.Addr{Type: obj.TYPE_BRANCH, Val: p}
			}
		}
		if numResumePoints > 0 {
			// Add Block instructions for resume points and BrTable to jump to selected resume point.
			for i := 0; i < numResumePoints+1; i++ {
				p = appendp(p, ABlock)
			}
			p = appendp(p, AGet, regAddr(REG_PC_B)) // read next basic block from PC_B
			p = appendp(p, ABrTable, obj.Addr{Val: tableIdxs})
			p = appendp(p, AEnd) // end of Block
		}
		if hasUnwind {
			// Stop before the handler, which follows unwindExit so a call
			// returning 1 enters it; the handler returns 1 unless this is
			// the recovering frame.
			if handler == nil {
				panic("no unwind handler")
			}
			for p.Link != handler {
				p = p.Link
			}
		} else {
			for p.Link != nil {
				p = p.Link // function instructions
			}
		}
		if len(entryPointLoopBranches) > 0 {
			p = appendp(p, AEnd) // end of entryPointLoop
		}
		p = appendp(p, obj.AUNDEF)
		if hasUnwind {
			p = appendp(p, AEnd) // end of unwindExit
			for p.Link != nil {
				p = p.Link // the handler
			}
			p = appendp(p, obj.AUNDEF)
		} else if len(unwindExitBranches) > 0 {
			p = appendp(p, AEnd) // end of unwindExit
			p = appendp(p, AI32Const, constAddr(1))
		}
	}

	currentDepth := 0
	blockDepths := make(map[*obj.Prog]int)
	for p := s.Func().Text; p != nil; p = p.Link {
		switch p.As {
		case ABlock, ALoop, AIf, ATryTable:
			currentDepth++
			blockDepths[p] = currentDepth
		case AEnd:
			currentDepth--
		}

		switch p.As {
		case ABr, ABrIf:
			if p.To.Type == obj.TYPE_BRANCH {
				blockDepth, ok := blockDepths[p.To.Val.(*obj.Prog)]
				if !ok {
					panic("label not at block")
				}
				p.To = constAddr(int64(currentDepth - blockDepth))
			}
		}
	}
}

// Generate function body for wasmimport wrapper function.
func genWasmImportWrapper(ctxt *obj.Link, s *obj.LSym, appendp func(p *obj.Prog, as obj.As, args ...obj.Addr) *obj.Prog) {
	wi := s.Func().WasmImport
	wi.CreateAuxSym()
	p := s.Func().Text
	if p.Link != nil {
		panic("wrapper functions for WASM imports should not have a body")
	}
	to := obj.Addr{
		Type: obj.TYPE_MEM,
		Name: obj.NAME_EXTERN,
		Sym:  s,
	}

	// If the module that the import is for is our magic "gojs" module, then this
	// indicates that the called function understands the Go stack-based call convention
	// so we just pass the stack pointer to it, knowing it will read the params directly
	// off the stack and push the results into memory based on the stack pointer.
	if wi.Module == GojsModule {
		// The called function has a signature of 'func(sp int)'. It has access to the memory
		// value somewhere to be able to address the memory based on the "sp" value.

		p = appendp(p, AGet, regAddr(REG_SP))
		p = appendp(p, ACall, to)

		p.Mark = WasmImport
		p = appendPendingUnwind(p, appendp)
	} else {
		if len(wi.Results) > 1 {
			// TODO(evanphx) implement support for the multi-value proposal:
			// https://github.com/WebAssembly/multi-value/blob/master/proposals/multi-value/Overview.md
			panic("invalid results type") // impossible until multi-value proposal has landed
		}
		for _, f := range wi.Params {
			// Each load instructions will consume the value of sp on the stack, so
			// we need to read sp for each param. WASM appears to not have a stack dup instruction
			// (a strange omission for a stack-based VM), if it did, we'd be using the dup here.
			p = appendp(p, AGet, regAddr(REG_SP))

			// Offset is the location of the param on the Go stack (ie relative to sp).
			// Because of our call convention, the parameters are located an additional 8 bytes
			// from sp because we store the return address as an int64 at the bottom of the stack.
			// Ie the stack looks like [return_addr, param3, param2, param1, etc]

			// Ergo, we add 8 to the true byte offset of the param to skip the return address.
			loadOffset := f.Offset + 8

			// We're reading the value from the Go stack onto the WASM stack and leaving it there
			// for CALL to pick them up.
			switch f.Type {
			case obj.WasmI32:
				p = appendp(p, AI32Load, constAddr(loadOffset))
			case obj.WasmI64:
				p = appendp(p, AI64Load, constAddr(loadOffset))
			case obj.WasmF32:
				p = appendp(p, AF32Load, constAddr(loadOffset))
			case obj.WasmF64:
				p = appendp(p, AF64Load, constAddr(loadOffset))
			case obj.WasmV128:
				p = appendp(p, AV128Load, constAddr(loadOffset))
			case obj.WasmPtr:
				p = appendp(p, AI32Load, constAddr(loadOffset))
			case obj.WasmBool:
				p = appendp(p, AI32Load8U, constAddr(loadOffset))
			default:
				panic("bad param type")
			}
		}

		// The call instruction is marked as being for a wasm import so that a later phase
		// will generate relocation information that allows us to patch this with then
		// offset of the imported function in the wasm imports.
		p = appendp(p, ACall, to)
		p.Mark = WasmImport
		p = appendPendingUnwind(p, appendp)

		if len(wi.Results) == 1 {
			f := wi.Results[0]

			// Much like with the params, we need to adjust the offset we store the result value
			// to by 8 bytes to account for the return address on the Go stack.
			storeOffset := f.Offset + 8

			// We need to push SP on the Wasm stack for the Store instruction, which needs to
			// be pushed before the value (call result). So we pop the value into a register,
			// push SP, and push the value back.
			// We cannot get the SP onto the stack before the call, as if the host function
			// calls back into Go, the Go stack may have moved.
			switch f.Type {
			case obj.WasmI32:
				// PC_B is no longer needed after the import returns. Reuse
				// its i32 local without widening the result to an i64 local.
				p = appendp(p, ASet, regAddr(REG_PC_B))
				p = appendp(p, AGet, regAddr(REG_SP))
				p = appendp(p, AGet, regAddr(REG_PC_B))
				p = appendp(p, AI32Store, constAddr(storeOffset))
			case obj.WasmI64:
				p = appendp(p, ASet, regAddr(REG_R0))
				p = appendp(p, AGet, regAddr(REG_SP))
				p = appendp(p, AGet, regAddr(REG_R0))
				p = appendp(p, AI64Store, constAddr(storeOffset))
			case obj.WasmF32:
				p = appendp(p, ASet, regAddr(REG_F0))
				p = appendp(p, AGet, regAddr(REG_SP))
				p = appendp(p, AGet, regAddr(REG_F0))
				p = appendp(p, AF32Store, constAddr(storeOffset))
			case obj.WasmF64:
				p = appendp(p, ASet, regAddr(REG_F16))
				p = appendp(p, AGet, regAddr(REG_SP))
				p = appendp(p, AGet, regAddr(REG_F16))
				p = appendp(p, AF64Store, constAddr(storeOffset))
			case obj.WasmV128:
				p = appendp(p, ASet, regAddr(REG_V0))
				p = appendp(p, AGet, regAddr(REG_SP))
				p = appendp(p, AGet, regAddr(REG_V0))
				p = appendp(p, AV128Store, constAddr(storeOffset))
			case obj.WasmPtr:
				if ctxt.Arch.PtrSize == 4 {
					p = appendp(p, ASet, regAddr(REG_PC_B))
					p = appendp(p, AGet, regAddr(REG_SP))
					p = appendp(p, AGet, regAddr(REG_PC_B))
					p = appendp(p, AI32Store, constAddr(storeOffset))
					break
				}
				p = appendp(p, AI64ExtendI32U)
				p = appendp(p, ASet, regAddr(REG_R0))
				p = appendp(p, AGet, regAddr(REG_SP))
				p = appendp(p, AGet, regAddr(REG_R0))
				p = appendp(p, AI64Store, constAddr(storeOffset))
			case obj.WasmBool:
				p = appendp(p, ASet, regAddr(REG_PC_B))
				p = appendp(p, AGet, regAddr(REG_SP))
				p = appendp(p, AGet, regAddr(REG_PC_B))
				p = appendp(p, AI32Store8, constAddr(storeOffset))
			default:
				panic("bad result type")
			}
		}
	}

	p = appendp(p, obj.ARET)
}

// appendUnwindHandler appends to s, after last, the unwind handler entered on
// an unwind (see runtime.wasmPrepareUnwind), and returns its first
// instruction and its last PC (numbered from pc).
//
// A recovered panic unwinds frames above the recovering one by returning 1,
// so each call branches to unwindExit, which in s enters this handler. The
// handler returns 1 unless FRAMEOFF is non-zero and equals wasmUnwindOff;
// checking FRAMEOFF == 0 prevents a false match on non-recovery unwinds
// (such as dead-frame reuse or PAUSE), when wasmUnwindOff == 0. Wasm locals
// start at zero; FRAMEOFF is set after the prologue's stack check and frame
// allocation (SP -= framesize), and a live frame's offset is never 0. (A
// frame on g0, whose stack.hi may be 0, has a non-zero FRAMEOFF too, and is
// never the recovering frame.) The handler is self-contained, so that a
// recovered panic doesn't re-enter the function's body:
//
//	loop $h
//	    wasmUnwindOff != FRAMEOFF || FRAMEOFF == 0
//	    if i32.const 1; return end ;; not the recovering frame
//	    i64.const s+target; call wasm_unwind_stop ;; check it, end the unwinding
//	    <the exit sequence> ;; its calls' unwinding branches to $h
//	end
//
// s+target is the PC of target, where runtime.recovery resumes the frame:
// wasm_unwind_stop checks it against the PC that recovery recorded.
//
// For a function that calls deferreturn, the exit sequence is a copy of the
// straight-line code from its first call to deferreturn (target, the one in
// _func.deferreturn) up to its RET, with the PCDATA in effect at the call.
// The compiler emits only the result loads and the epilogue there (see
// ssagen's state.exit, and the open-coded defer exit in genssa), and a
// function with any other control flow there is rejected. A deferred call
// the exit sequence runs may panic again, and a recovery into this frame
// re-enters the handler at $h. For runtime.Goexit (goexit), whose deferred
// call recovered a panic, it is a call to runtime.wasmGoexitResume, which
// continues Goexit's defer loop: Goexit's code after its call to
// _panic.start is that loop, which has control flow and cannot be copied.
func appendUnwindHandler(ctxt *obj.Link, s *obj.LSym, last, target *obj.Prog, goexit bool, pc int64, newprog obj.ProgAlloc) (*obj.Prog, int64) {
	q := last
	add := func(as obj.As, args ...obj.Addr) *obj.Prog {
		q = obj.Appendp(q, newprog)
		q.As = as
		q.Pc = pc
		q.Pos = target.Pos
		switch len(args) {
		case 1:
			if unaryDst[as] {
				q.To = args[0]
			} else {
				q.From = args[0]
			}
		case 2:
			q.From, q.To = args[0], args[1]
		}
		return q
	}
	loop := add(ALoop)
	add(AI32Const, obj.Addr{Type: obj.TYPE_ADDR, Name: obj.NAME_EXTERN, Sym: wasmUnwindOff})
	add(AI32Load, constAddr(0))
	add(AGet, regAddr(REG_FRAMEOFF))
	add(AI32Ne)
	add(AGet, regAddr(REG_FRAMEOFF))
	add(AI32Eqz)
	add(AI32Or)
	add(AIf)
	add(AI32Const, constAddr(1))
	add(AReturn)
	add(AEnd)
	add(AI64Const, wasmPCAddr(s, target.Pc))
	add(ACall, obj.Addr{Type: obj.TYPE_MEM, Name: obj.NAME_EXTERN, Sym: wasm_unwind_stop})

	// The PCDATA in effect at the target: the stack map and unsafe-point
	// indexes, which the exit sequence's calls need, and the inline tree
	// index. Copying all of them is safe: the exit sequence runs at the
	// target's SP, with the target's live values, so each table's value at
	// the target holds for it too. PCDATA within the exit sequence is copied
	// with it.
	pcdata := map[int64]*obj.Prog{}
	var order []int64
	for p := s.Func().Text; p != target && p != nil; p = p.Link {
		if p.As == obj.APCDATA {
			if _, ok := pcdata[p.From.Offset]; !ok {
				order = append(order, p.From.Offset)
			}
			pcdata[p.From.Offset] = p
		}
	}
	for _, i := range order {
		add(obj.APCDATA, pcdata[i].From, pcdata[i].To)
	}

	if goexit {
		c := add(obj.ACALL)
		c.To = obj.Addr{Type: obj.TYPE_MEM, Name: obj.NAME_EXTERN, Sym: wasmGoexitResume}
		pc++
		add(obj.AUNDEF)
	} else {
		ret := false
		for p := target; p != nil && !ret; p = p.Link {
			switch {
			case p.As == obj.ANOP || p.As == obj.AFUNCDATA:
				continue
			case p.To.Type == obj.TYPE_BRANCH,
				p.As == ABlock, p.As == ALoop, p.As == AIf, p.As == AElse, p.As == AEnd,
				p.As == ABr, p.As == ABrIf, p.As == ABrTable:
				// The copied exit sequence must be straight-line code
				// inside the handler's loop. Under GOWASM=stackswitch,
				// calls no longer insert a trailing ARESUMEPOINT (AEnd),
				// so reject AEnd along with other control flow between
				// deferreturn and RET.
				ctxt.Diag("%v: %s: the exit sequence after deferreturn has control flow", p, s.Name)
				return loop, pc
			}
			c := add(p.As)
			c.From, c.To, c.Reg, c.Pos, c.Spadj = p.From, p.To, p.Reg, p.Pos, p.Spadj
			c.RestArgs = append([]obj.AddrPos(nil), p.RestArgs...)
			if p.As == obj.ACALL || p.As == ACALLNORESUME {
				pc++ // the return address
			}
			ret = p.As == obj.ARET
		}
		if !ret {
			ctxt.Diag("%s: no RET after deferreturn", s.Name)
			return loop, pc
		}
	}
	add(AEnd) // end of Loop
	return loop, pc
}

// appendPendingUnwind appends the post-call pending-action check for a host
// import wrapper under GOWASM=stackswitch (see runtime.wasmHostLevel). If an
// action is pending at some level, the wrapper calls
// runtime.wasmImportPending, which returns 1 if this level has one: a
// recovered panic or runtime.Goexit in a nested host callback during this
// import. Then the wrapper returns 1 too, to unwind this continuation (to the
// recovering frame, to wasm_goentry for a Goexit, or after the continuation
// of an abandoned host level is reused). It returns 0 if this level was
// entered after the action became pending: the import continues normally.
//
// The wrapper calls runtime.wasmImportPending with a Wasm call, without
// pushing a return address, so that its SP is the wrapper's, and so that the
// check costs a few instructions in each wrapper.
func appendPendingUnwind(p *obj.Prog, appendp func(p *obj.Prog, as obj.As, args ...obj.Addr) *obj.Prog) *obj.Prog {
	if !buildcfg.GOWASM.StackSwitch {
		return p
	}
	p = appendp(p, AI32Const, obj.Addr{Type: obj.TYPE_ADDR, Name: obj.NAME_EXTERN, Sym: wasmUnwindPending})
	p = appendp(p, AI32Load, constAddr(0))
	p = appendp(p, AIf)
	p = appendp(p, AI32Const, constAddr(0)) // PC_B
	p = appendp(p, ACall, obj.Addr{Type: obj.TYPE_MEM, Name: obj.NAME_EXTERN, Sym: wasmImportPending})
	p = appendp(p, AIf)
	p = appendp(p, AI32Const, constAddr(1))
	p = appendp(p, AReturn)
	p = appendp(p, AEnd)
	p = appendp(p, AEnd)
	return p
}

// Generate function body for wasmexport wrapper function.
func genWasmExportWrapper(ctxt *obj.Link, s *obj.LSym, appendp func(p *obj.Prog, as obj.As, args ...obj.Addr) *obj.Prog) {
	we := s.Func().WasmExport
	we.CreateAuxSym()
	p := s.Func().Text
	framesize := p.To.Offset
	for p.Link != nil && p.Link.As == obj.AFUNCDATA {
		p = p.Link
	}
	if p.Link != nil {
		panic("wrapper functions for WASM export should not have a body")
	}

	// Detect and error out if called before runtime initialization
	// SP is 0 if not initialized
	p = appendp(p, AGet, regAddr(REG_SP))
	p = appendp(p, AI32Eqz)
	p = appendp(p, AIf)
	p = appendp(p, ACall, obj.Addr{Type: obj.TYPE_MEM, Name: obj.NAME_EXTERN, Sym: runtimeNotInitialized})
	p = appendp(p, AEnd)

	// Now that we've checked the SP, generate the prologue
	if framesize > 0 {
		p = appendp(p, AGet, regAddr(REG_SP))
		p = appendp(p, AI32Const, constAddr(framesize))
		p = appendp(p, AI32Sub)
		p = appendp(p, ASet, regAddr(REG_SP))
		p.Spadj = int32(framesize)
	}

	// Store args
	for i, f := range we.Params {
		p = appendp(p, AGet, regAddr(REG_SP))
		p = appendp(p, AGet, regAddr(REG_R0+int16(i)))
		switch f.Type {
		case obj.WasmI32:
			p = appendp(p, AI32Store, constAddr(f.Offset))
		case obj.WasmI64:
			p = appendp(p, AI64Store, constAddr(f.Offset))
		case obj.WasmF32:
			p = appendp(p, AF32Store, constAddr(f.Offset))
		case obj.WasmF64:
			p = appendp(p, AF64Store, constAddr(f.Offset))
		case obj.WasmV128:
			p = appendp(p, AV128Store, constAddr(f.Offset))
		case obj.WasmPtr:
			if ctxt.Arch.PtrSize == 4 {
				// On wasm32 a pointer param slot is 4 bytes wide.
				p = appendp(p, AI32Store, constAddr(f.Offset))
			} else {
				p = appendp(p, AI64ExtendI32U)
				p = appendp(p, AI64Store, constAddr(f.Offset))
			}
		case obj.WasmBool:
			p = appendp(p, AI32Store8, constAddr(f.Offset))
		default:
			panic("bad param type")
		}
	}

	if buildcfg.GOWASM.StackSwitch && len(we.Results) == 1 {
		// A recovery across host calls may abandon the call (see
		// runtime.wasmHostLevel). The host then gets this result slot,
		// which the Go function never wrote: make it zero.
		f := we.Results[0]
		switch f.Type {
		case obj.WasmI64, obj.WasmF64:
			p = appendp(p, AGet, regAddr(REG_SP))
			p = appendp(p, AI64Const, constAddr(0))
			p = appendp(p, AI64Store, constAddr(f.Offset))
		case obj.WasmV128:
			for off := f.Offset; off < f.Offset+16; off += 8 {
				p = appendp(p, AGet, regAddr(REG_SP))
				p = appendp(p, AI64Const, constAddr(0))
				p = appendp(p, AI64Store, constAddr(off))
			}
		case obj.WasmBool:
			p = appendp(p, AGet, regAddr(REG_SP))
			p = appendp(p, AI32Const, constAddr(0))
			p = appendp(p, AI32Store8, constAddr(f.Offset))
		default: // WasmI32, WasmF32, WasmPtr: a 4-byte result
			p = appendp(p, AGet, regAddr(REG_SP))
			p = appendp(p, AI32Const, constAddr(0))
			p = appendp(p, AI32Store, constAddr(f.Offset))
		}
	}

	// Call the Go function.
	// XXX maybe use ACALL and let later phase expand? But we don't use PC_B. Maybe we should?
	// Go calling convention expects we push a return PC before call.
	// SP -= 8
	p = appendp(p, AGet, regAddr(REG_SP))
	p = appendp(p, AI32Const, constAddr(8))
	p = appendp(p, AI32Sub)
	p = appendp(p, ASet, regAddr(REG_SP))
	// write return address to Go stack
	p = appendp(p, AGet, regAddr(REG_SP))
	retAddr := wasmPCAddr(s, 1) // PC_B=1, past the prologue, so we have the right SP delta
	if framesize == 0 {
		// Frameless function, no prologue.
		retAddr.Offset = 0
	}
	p = appendp(p, AI64Const, retAddr)
	p = appendp(p, AI64Store, constAddr(0))
	if buildcfg.GOWASM.StackSwitch {
		if ctxt.Arch.PtrSize == 4 {
			ctxt.Diag("%s: GOWASM=stackswitch requires 64-bit PCs for //go:wasmexport", s.Name)
		}
		// The Go function may suspend to switch goroutines, so it cannot
		// run on the host's Wasm stack. wasm_export_call runs it from its
		// entry PC in a continuation under wasm_host_loop until it returns
		// to this wrapper.
		p = appendp(p, AI64Const, obj.Addr{Type: obj.TYPE_ADDR, Name: obj.NAME_EXTERN, Sym: we.WrappedSym})
		p = appendp(p, ACall, obj.Addr{Type: obj.TYPE_MEM, Name: obj.NAME_EXTERN, Sym: wasmExportCall})
	} else {
		// Set PC_B parameter to function entry
		p = appendp(p, AI32Const, constAddr(0))
		p = appendp(p, ACall, obj.Addr{Type: obj.TYPE_MEM, Name: obj.NAME_EXTERN, Sym: we.WrappedSym})
		// Return value is on the top of the stack, indicating whether to unwind the Wasm stack.
		// In the unwinding case, we call wasm_pc_f_loop_export to handle stack switch and rewinding,
		// until a normal return (non-unwinding) back to this function.
		p = appendp(p, AIf)
		if ctxt.Arch.PtrSize == 4 {
			// Stop at this exact logical continuation token.
			p = appendp(p, AI32Const, retAddr)
		} else {
			p = appendp(p, AI64Const, retAddr)
			p = appendp(p, AI64Const, constAddr(16))
			p = appendp(p, AI64ShrU)
			p = appendp(p, AI32WrapI64)
		}
		p = appendp(p, ACall, obj.Addr{Type: obj.TYPE_MEM, Name: obj.NAME_EXTERN, Sym: wasm_pc_f_loop_export})
		p = appendp(p, AEnd)
	}

	// Load result
	if len(we.Results) > 1 {
		panic("invalid results type")
	} else if len(we.Results) == 1 {
		p = appendp(p, AGet, regAddr(REG_SP))
		f := we.Results[0]
		switch f.Type {
		case obj.WasmI32:
			p = appendp(p, AI32Load, constAddr(f.Offset))
		case obj.WasmI64:
			p = appendp(p, AI64Load, constAddr(f.Offset))
		case obj.WasmF32:
			p = appendp(p, AF32Load, constAddr(f.Offset))
		case obj.WasmF64:
			p = appendp(p, AF64Load, constAddr(f.Offset))
		case obj.WasmV128:
			p = appendp(p, AV128Load, constAddr(f.Offset))
		case obj.WasmPtr:
			p = appendp(p, AI32Load, constAddr(f.Offset))
		case obj.WasmBool:
			p = appendp(p, AI32Load8U, constAddr(f.Offset))
		default:
			panic("bad result type")
		}
	}

	// Epilogue. Cannot use ARET as we don't follow Go calling convention.
	if framesize > 0 {
		// SP += framesize
		p = appendp(p, AGet, regAddr(REG_SP))
		p = appendp(p, AI32Const, constAddr(framesize))
		p = appendp(p, AI32Add)
		p = appendp(p, ASet, regAddr(REG_SP))
	}
	p = appendp(p, AReturn)
}

func constAddr(value int64) obj.Addr {
	return obj.Addr{Type: obj.TYPE_CONST, Offset: value}
}

func regAddr(reg int16) obj.Addr {
	return obj.Addr{Type: obj.TYPE_REG, Reg: reg}
}

// Most of the Go functions have a single parameter (PC_B) in the
// Wasm ABI. This is a list of exceptions.
// Keep in sync with the special cases in assemble and with
// wasmFuncTypes in cmd/link/internal/wasm.
var notUsePC_B = map[string]bool{
	"_rt0_wasm_js":            true,
	"_rt0_wasm_wasip1":        true,
	"_rt0_wasm_wasip1_lib":    true,
	"_rt0_wasm32_wasip1":      true,
	"_rt0_wasm32_wasip1_lib":  true,
	"wasm_export_run":         true,
	"wasm_export_resume":      true,
	"wasm_export_getsp":       true,
	"wasm_pc_f_loop":          true,
	"wasm_pc_f_loop_export":   true,
	"wasm_export_call":        true,
	"gcWriteBarrier":          true,
	"runtime.gcWriteBarrier1": true,
	"runtime.gcWriteBarrier2": true,
	"runtime.gcWriteBarrier3": true,
	"runtime.gcWriteBarrier4": true,
	"runtime.gcWriteBarrier5": true,
	"runtime.gcWriteBarrier6": true,
	"runtime.gcWriteBarrier7": true,
	"runtime.gcWriteBarrier8": true,
	"runtime.notInitialized":  true,
	"runtime.wasmDiv":         true,
	"runtime.wasmTruncS":      true,
	"runtime.wasmTruncU":      true,
	"cmpbody":                 true,
	"memeqbody":               true,
	"memcmp":                  true,
	"memchr":                  true,
	"wasm_goentry":            true,
	"wasm_scheduler_loop":     true,
	"wasm_resume":             true,
	"wasm_host_loop":          true,
	"wasm_unwind_stop":        true,
}

func assemble(ctxt *obj.Link, s *obj.LSym, newprog obj.ProgAlloc) {
	type regVar struct {
		global bool
		index  uint64
	}

	type varDecl struct {
		count uint64
		typ   valueType
	}

	hasLocalSP := false
	regVars := [MAXREG - MINREG]*regVar{
		REG_SP - MINREG:    {true, 0},
		REG_CTXT - MINREG:  {true, 1},
		REG_g - MINREG:     {true, 2},
		REG_RET0 - MINREG:  {true, 3},
		REG_RET1 - MINREG:  {true, 4},
		REG_RET2 - MINREG:  {true, 5},
		REG_RET3 - MINREG:  {true, 6},
		REG_PAUSE - MINREG: {true, 7},
	}
	var varDecls []*varDecl
	useAssemblyRegMap := func() {
		for i := int16(0); i < 16; i++ {
			regVars[REG_R0+i-MINREG] = &regVar{false, uint64(i)}
		}
	}

	// Function starts with declaration of locals: numbers and types.
	// Some functions use a special calling convention.
	// Keep in sync with notUsePC_B and with wasmFuncTypes in cmd/link/internal/wasm.
	switch s.Name {
	case "_rt0_wasm_js", "_rt0_wasm_wasip1", "_rt0_wasm_wasip1_lib",
		"_rt0_wasm32_wasip1", "_rt0_wasm32_wasip1_lib",
		"wasm_export_run", "wasm_export_resume", "wasm_export_getsp",
		"runtime.wasmDiv", "runtime.wasmTruncS", "runtime.wasmTruncU", "memeqbody",
		"wasm_unwind_stop":
		varDecls = []*varDecl{}
		useAssemblyRegMap()
	case "wasm_scheduler_loop":
		varDecls = []*varDecl{{count: 1, typ: i32}} // R0
		useAssemblyRegMap()
	case "wasm_pc_f_loop":
		varDecls = []*varDecl{}
		if ctxt.Arch.PtrSize == 4 {
			varDecls = []*varDecl{{count: 1, typ: i32}}
		}
		useAssemblyRegMap()
	case "wasm_goentry":
		varDecls = []*varDecl{{count: 1, typ: i64}} // R0
		useAssemblyRegMap()
	case "wasm_resume":
		// R0 is the i32 slot parameter.
		varDecls = []*varDecl{{count: 1, typ: contRef}, {count: 1, typ: i32}} // R1, R2
		useAssemblyRegMap()
	case "wasm_pc_f_loop_export":
		varDecls = []*varDecl{{count: 2, typ: i32}}
		if ctxt.Arch.PtrSize == 4 {
			varDecls[0].count++
		}
		useAssemblyRegMap()
	case "wasm_export_call":
		// R0 is the i64 pc parameter.
		varDecls = []*varDecl{{count: 2, typ: i32}, {count: 1, typ: i64}} // R1, R2, R3
		useAssemblyRegMap()
	case "wasm_host_loop":
		varDecls = []*varDecl{{count: 2, typ: i32}, {count: 1, typ: i64}, {count: 1, typ: i32}} // R0, R1, R2, R3
		useAssemblyRegMap()
	case "memchr", "memcmp":
		varDecls = []*varDecl{{count: 2, typ: i32}}
		useAssemblyRegMap()
	case "cmpbody":
		varDecls = []*varDecl{{count: 2, typ: i64}}
		useAssemblyRegMap()
	case "gcWriteBarrier":
		varDecls = []*varDecl{{count: 5, typ: i64}}
		useAssemblyRegMap()
	case "runtime.gcWriteBarrier1",
		"runtime.gcWriteBarrier2",
		"runtime.gcWriteBarrier3",
		"runtime.gcWriteBarrier4",
		"runtime.gcWriteBarrier5",
		"runtime.gcWriteBarrier6",
		"runtime.gcWriteBarrier7",
		"runtime.gcWriteBarrier8",
		"runtime.notInitialized":
		// no locals
		useAssemblyRegMap()
	default:
		if s.Func().WasmExport != nil {
			// no local SP, not following Go calling convention
			useAssemblyRegMap()
			break
		}

		// Normal calling convention: PC_B as WebAssembly parameter. First local variable is local SP cache.
		regVars[REG_PC_B-MINREG] = &regVar{false, 0}
		hasLocalSP = true

		var regUsed [MAXREG - MINREG]bool
		for p := s.Func().Text; p != nil; p = p.Link {
			if p.From.Reg != 0 {
				regUsed[p.From.Reg-MINREG] = true
			}
			if p.To.Reg != 0 {
				regUsed[p.To.Reg-MINREG] = true
			}
		}

		regs := []int16{REG_SP}
		for reg := int16(REG_R0); reg <= REG_V15; reg++ {
			if regUsed[reg-MINREG] {
				regs = append(regs, reg)
			}
		}
		if regUsed[REG_FRAMEOFF-MINREG] {
			regs = append(regs, REG_FRAMEOFF)
		}

		var lastDecl *varDecl
		for i, reg := range regs {
			t := regType(reg)
			if lastDecl == nil || lastDecl.typ != t {
				lastDecl = &varDecl{
					count: 0,
					typ:   t,
				}
				varDecls = append(varDecls, lastDecl)
			}
			lastDecl.count++
			if reg != REG_SP {
				regVars[reg-MINREG] = &regVar{false, 1 + uint64(i)}
			}
		}
	}

	w := new(bytes.Buffer)

	writeUleb128(w, uint64(len(varDecls)))
	for _, decl := range varDecls {
		writeUleb128(w, decl.count)
		w.WriteByte(byte(decl.typ))
		if decl.typ == contRef {
			w.WriteByte(ContinuationTypeIndex)
		}
	}

	if hasLocalSP {
		// Copy SP from its global variable into a local variable. Accessing a local variable is more efficient.
		updateLocalSP(w)
	}

	for p := s.Func().Text; p != nil; p = p.Link {
		switch p.As {
		case AGet:
			if p.From.Type != obj.TYPE_REG {
				panic("bad Get: argument is not a register")
			}
			reg := p.From.Reg
			v := regVars[reg-MINREG]
			if v == nil {
				panic("bad Get: invalid register")
			}
			if reg == REG_SP && hasLocalSP {
				writeOpcode(w, ALocalGet)
				writeUleb128(w, 1) // local SP
				continue
			}
			if v.global {
				writeOpcode(w, AGlobalGet)
			} else {
				writeOpcode(w, ALocalGet)
			}
			writeUleb128(w, v.index)
			continue

		case ASet:
			if p.To.Type != obj.TYPE_REG {
				panic("bad Set: argument is not a register")
			}
			reg := p.To.Reg
			v := regVars[reg-MINREG]
			if v == nil {
				panic("bad Set: invalid register")
			}
			if reg == REG_SP && hasLocalSP {
				writeOpcode(w, ALocalTee)
				writeUleb128(w, 1) // local SP
			}
			if v.global {
				writeOpcode(w, AGlobalSet)
			} else {
				if p.Link.As == AGet && p.Link.From.Reg == reg {
					writeOpcode(w, ALocalTee)
					p = p.Link
				} else {
					writeOpcode(w, ALocalSet)
				}
			}
			writeUleb128(w, v.index)
			continue

		case ATee:
			if p.To.Type != obj.TYPE_REG {
				panic("bad Tee: argument is not a register")
			}
			reg := p.To.Reg
			v := regVars[reg-MINREG]
			if v == nil {
				panic("bad Tee: invalid register")
			}
			writeOpcode(w, ALocalTee)
			writeUleb128(w, v.index)
			continue

		case ANot:
			writeOpcode(w, AI32Eqz)
			continue

		case obj.AUNDEF:
			writeOpcode(w, AUnreachable)
			continue

		case obj.ANOP, obj.ATEXT, obj.AFUNCDATA, obj.APCDATA:
			// ignore
			continue

		case AV128Const, AI8x16Shuffle16:
			writeOpcode(w, p.As)
			// Despite what the spec implies, this is the format of a 128-bit constant.
			writeLE64(w, p.From.Offset)
			writeLE64(w, p.To.Offset)
			continue
		}

		switch p.As {
		case ARefNull, AContNew, AResume, ASuspend, AThrow, ATryTable:
			if !buildcfg.GOWASM.StackSwitch {
				ctxt.Diag("%v: requires GOWASM=stackswitch", p)
				continue
			}
		case AContBind, AResumeThrow, AResumeThrowRef, ASwitch:
			ctxt.Diag("%v: unsupported instruction", p)
			continue
		}

		writeOpcode(w, p.As)

		switch p.As {
		case ABlock, ALoop, AIf:
			if p.From.Offset != 0 {
				// block type, rarely used, e.g. for code compiled with emscripten
				w.WriteByte(0x80 - byte(p.From.Offset))
				continue
			}
			w.WriteByte(0x40)

		case ABr, ABrIf:
			if p.To.Type != obj.TYPE_CONST {
				panic("bad Br/BrIf")
			}
			writeUleb128(w, uint64(p.To.Offset))

		case ABrTable:
			// Only preprocess builds the table of branch targets.
			idxs, ok := p.To.Val.([]uint64)
			if !ok {
				ctxt.Diag("%v: BrTable is not supported in assembly", p)
				continue
			}
			writeUleb128(w, uint64(len(idxs)-1))
			for _, idx := range idxs {
				writeUleb128(w, idx)
			}

		case ARefFunc:
			// This instruction looks like ACall but instead of jumping to the function,
			// it leaves a reference to it on the stack.
			if p.From.Name != obj.NAME_EXTERN && p.From.Name != obj.NAME_STATIC {
				panic("bad name for RefFunc")
			}
			typ := objabi.R_CALL
			if p.Mark&WasmImport != 0 {
				typ = objabi.R_WASMIMPORT
			}
			s.AddRel(ctxt, obj.Reloc{
				Type: typ,
				Off:  int32(w.Len()),
				Siz:  1, // actually variable sized
				Sym:  p.From.Sym,
			})

		case ACall:
			switch p.To.Type {
			case obj.TYPE_CONST:
				writeUleb128(w, uint64(p.To.Offset))

			case obj.TYPE_MEM:
				if p.To.Name != obj.NAME_EXTERN && p.To.Name != obj.NAME_STATIC {
					fmt.Println(p.To)
					panic("bad name for Call")
				}
				typ := objabi.R_CALL
				if p.Mark&WasmImport != 0 {
					typ = objabi.R_WASMIMPORT
				}
				s.AddRel(ctxt, obj.Reloc{
					Type: typ,
					Off:  int32(w.Len()),
					Siz:  1, // actually variable sized
					Sym:  p.To.Sym,
				})
				if hasLocalSP {
					// The stack may have moved, which changes SP. Update the local SP variable.
					updateLocalSP(w)
				}

			default:
				panic("bad type for Call")
			}

		case AI8x16ExtractLaneS,
			AI8x16ExtractLaneU,
			AI8x16ReplaceLane,
			AI16x8ExtractLaneS,
			AI16x8ExtractLaneU,
			AI16x8ReplaceLane,
			AI32x4ExtractLane,
			AI32x4ReplaceLane,
			AI64x2ExtractLane,
			AI64x2ReplaceLane,
			AF32x4ExtractLane,
			AF32x4ReplaceLane,
			AF64x2ExtractLane,
			AF64x2ReplaceLane:
			writeUleb128(w, uint64(p.To.Offset))

		case ACallIndirect:
			writeUleb128(w, uint64(p.To.Offset))
			w.WriteByte(0x00) // reserved value
			if hasLocalSP {
				// The stack may have moved, which changes SP. Update the local SP variable.
				updateLocalSP(w)
			}

		case AI32Const, AI64Const:
			if p.From.Name == obj.NAME_EXTERN {
				size := uint8(8)
				if p.As == AI32Const {
					size = 4
				}
				typ := objabi.R_ADDR
				// Only wasm32 needs to pack a function handle into the continuation.
				if _, ok := p.From.Val.(wasmPCRelocMarker); ok && ctxt.Arch.PtrSize == 4 {
					typ = objabi.R_WASMPC
				}
				s.AddRel(ctxt, obj.Reloc{
					Type: typ,
					Off:  int32(w.Len()),
					Siz:  size, // encoded as a variable-sized SLEB by the linker
					Sym:  p.From.Sym,
					Add:  p.From.Offset,
				})
				break
			}
			writeSleb128(w, p.From.Offset)

		case AF32Const:
			b := make([]byte, 4)
			binary.LittleEndian.PutUint32(b, math.Float32bits(float32(p.From.Val.(float64))))
			w.Write(b)

		case AF64Const:
			b := make([]byte, 8)
			binary.LittleEndian.PutUint64(b, math.Float64bits(p.From.Val.(float64)))
			w.Write(b)

		case AI32Load, AI64Load, AF32Load, AF64Load, AI32Load8S, AI32Load8U, AI32Load16S, AI32Load16U,
			AI64Load8S, AI64Load8U, AI64Load16S, AI64Load16U, AI64Load32S, AI64Load32U, AV128Load,
			AV128Load8x8S, AV128Load8x8U, AV128Load16x4S, AV128Load16x4U, AV128Load32x2S, AV128Load32x2U,
			AV128Load8Splat, AV128Load16Splat, AV128Load32Splat, AV128Load64Splat, AV128Load32Zero, AV128Load64Zero:
			if p.From.Type != obj.TYPE_CONST {
				ctxt.Diag("%v: bad type for *Load, wanted TYPE_CONST, got %v", p, p.From.Type)
				continue
			}
			if p.From.Offset < 0 || p.From.Offset > math.MaxUint32 {
				ctxt.Diag("bad offset in %v", p)
				continue
			}
			writeUleb128(w, align(p.As))
			writeUleb128(w, uint64(p.From.Offset))

		case AI32Store, AI64Store, AF32Store, AF64Store, AI32Store8, AI32Store16, AI64Store8, AI64Store16, AI64Store32, AV128Store:
			if p.To.Offset < 0 || p.To.Offset > math.MaxUint32 {
				ctxt.Diag("bad offset in %v", p)
				continue
			}
			writeUleb128(w, align(p.As))
			writeUleb128(w, uint64(p.To.Offset))

		case AV128Load8Lane, AV128Load16Lane, AV128Load32Lane, AV128Load64Lane,
			AV128Store8Lane, AV128Store16Lane, AV128Store32Lane, AV128Store64Lane:
			if p.From.Type != obj.TYPE_CONST || p.From.Offset < 0 || p.From.Offset > math.MaxUint32 {
				ctxt.Diag("bad offset in %v", p)
				continue
			}
			if p.To.Type != obj.TYPE_CONST || p.To.Offset < 0 || p.To.Offset >= lanes(p.As) {
				ctxt.Diag("bad lane index in %v", p)
				continue
			}
			writeUleb128(w, align(p.As))
			writeUleb128(w, uint64(p.From.Offset))
			w.WriteByte(byte(p.To.Offset))

		case ACurrentMemory, AGrowMemory, AMemoryFill:
			w.WriteByte(0x00)

		case ATableGet, ATableSet, ATableGrow, ATableSize:
			writeUleb128(w, uint64(p.From.Offset))

		case ARefNull:
			// Note this is the type index of the one type we use this
			// instruction for.
			w.WriteByte(ContinuationTypeIndex)

		case AContNew:
			// As with ARefNull, there is only one type at which we use this instruction.
			w.WriteByte(ContinuationTypeIndex)

		case ASuspend:
			writeUleb128(w, tagOperand(ctxt, p, YieldTagIndex))
			if hasLocalSP {
				// The stack may have moved while suspended.
				updateLocalSP(w)
			}

		case AResume:
			// As with ARefNull, there is only one type at which we use this instruction.
			w.WriteByte(ContinuationTypeIndex) // Continuation type index.
			w.WriteByte(0x01)                  // size of handler table
			w.WriteByte(0x00)                  // "on" clause with handler, not switch
			writeUleb128(w, YieldTagIndex)     // tag $yield ->
			w.WriteByte(0x00)                  //   label 0  (hard-coded for wasm_resume in stackswitch_wasm.s)

		case AMemoryCopy:
			w.WriteByte(0x00)
			w.WriteByte(0x00)

		case AThrow:
			writeUleb128(w, tagOperand(ctxt, p, ExitTagIndex))

		case ATryTable:
			if hasLocalSP {
				ctxt.Diag("%v: TryTable cannot be used in a function with a local SP", p)
			}
			// Unlike Block, Loop, and If, whose From is a block type,
			// TryTable's From is the tag it catches. It encodes as a
			// try_table with the empty block type (0x40: no parameters,
			// no results) and 1 catch clause (0x00 = catch $tag $label)
			// branching to label 0: the end of the Block enclosing the
			// TryTable (see preprocess).
			w.WriteByte(0x40)
			w.WriteByte(0x01)
			w.WriteByte(0x00)
			writeUleb128(w, tagOperand(ctxt, p, ExitTagIndex))
			w.WriteByte(0x00)
		}
	}

	w.WriteByte(0x0b) // end

	s.P = w.Bytes()
}

func updateLocalSP(w *bytes.Buffer) {
	writeOpcode(w, AGlobalGet)
	writeUleb128(w, 0) // global SP
	writeOpcode(w, ALocalSet)
	writeUleb128(w, 1) // local SP
}

func writeOpcode(w *bytes.Buffer, as obj.As) {
	switch {
	case as < AUnreachable:
		panic(fmt.Sprintf("unexpected assembler op: %s", as))
	case as < AThrow:
		w.WriteByte(byte(as - AUnreachable + 0x00))
	case as < AEnd:
		w.WriteByte(byte(as - AThrow + 0x08))
	case as < ADrop:
		w.WriteByte(byte(as - AEnd + 0x0B))
	case as < ATryTable:
		w.WriteByte(byte(as - ADrop + 0x1A))
	case as < ALocalGet:
		w.WriteByte(byte(as - ATryTable + 0x1F))
	case as < AI32Load:
		w.WriteByte(byte(as - ALocalGet + 0x20))
	case as < ARefNull:
		w.WriteByte(byte(as - AI32Load + 0x28))
	case as < AContNew:
		w.WriteByte(byte(as - ARefNull + 0xD0))
	case as < AI32TruncSatF32S:
		w.WriteByte(byte(as - AContNew + 0xE0))
	case as < AV128Load:
		w.WriteByte(0xFC)
		w.WriteByte(byte(as - AI32TruncSatF32S + 0x00))
	case as <= AI32x4RelaxedDotI8x16I7x16AddS: // [AV128Load, AI32x4RelaxedDotI8x16I7x16AddS]
		// Vector instructions are the 0xFD prefix followed by a
		// ULEB128-encoded opcode index. The opcodes are declared in
		// index order, so one subtraction covers all of them.
		w.WriteByte(0xFD)
		writeUleb128(w, uint64(as-AV128Load))

	default:
		panic(fmt.Sprintf("unexpected assembler op: %s", as))
	}
}

type valueType byte

const (
	i32  valueType = 0x7F
	i64  valueType = 0x7E
	f32  valueType = 0x7D
	f64  valueType = 0x7C
	v128 valueType = 0x7b

	// contRef is (ref null $cont), a nullable reference to the continuation
	// type, for locals under GOWASM=stackswitch. It is encoded as 0x63
	// followed by ContinuationTypeIndex.
	contRef valueType = 0x63
)

func regType(reg int16) valueType {
	switch {
	case reg == REG_SP, reg == REG_FRAMEOFF:
		return i32
	case reg >= REG_R0 && reg <= REG_R15:
		return i64
	case reg >= REG_F0 && reg <= REG_F15:
		return f32
	case reg >= REG_F16 && reg <= REG_F31:
		return f64
	case reg >= REG_V0 && reg <= REG_V15:
		return v128
	default:
		panic("invalid register")
	}
}

func align(as obj.As) uint64 {
	switch as {
	case AI32Load8S, AI32Load8U, AI64Load8S, AI64Load8U, AI32Store8, AI64Store8,
		AV128Load8Splat, AV128Load8Lane, AV128Store8Lane:
		return 0
	case AI32Load16S, AI32Load16U, AI64Load16S, AI64Load16U, AI32Store16, AI64Store16,
		AV128Load16Splat, AV128Load16Lane, AV128Store16Lane:
		return 1
	case AI32Load, AF32Load, AI64Load32S, AI64Load32U, AI32Store, AF32Store, AI64Store32,
		AV128Load32Splat, AV128Load32Zero, AV128Load32Lane, AV128Store32Lane:
		return 2
	case AI64Load, AF64Load, AI64Store, AF64Store,
		AV128Load8x8S, AV128Load8x8U, AV128Load16x4S, AV128Load16x4U, AV128Load32x2S, AV128Load32x2U,
		AV128Load64Splat, AV128Load64Zero, AV128Load64Lane, AV128Store64Lane:
		return 3
	case AV128Load, AV128Store:
		return 0 // TODO do we want more alignment
	default:
		panic("align: bad op")
	}
}

func lanes(as obj.As) int64 {
	switch as {
	case AV128Load8Lane, AV128Store8Lane:
		return 16
	case AV128Load16Lane, AV128Store16Lane:
		return 8
	case AV128Load32Lane, AV128Store32Lane:
		return 4
	case AV128Load64Lane, AV128Store64Lane:
		return 2
	default:
		panic("lanes: bad op")
	}
}

func writeUleb128(w io.ByteWriter, v uint64) {
	if v < 128 {
		w.WriteByte(uint8(v))
		return
	}
	more := true
	for more {
		c := uint8(v & 0x7f)
		v >>= 7
		more = v != 0
		if more {
			c |= 0x80
		}
		w.WriteByte(c)
	}
}

func writeSleb128(w io.ByteWriter, v int64) {
	more := true
	for more {
		c := uint8(v & 0x7f)
		s := uint8(v & 0x40)
		v >>= 7
		more = !((v == 0 && s == 0) || (v == -1 && s != 0))
		if more {
			c |= 0x80
		}
		w.WriteByte(c)
	}
}

func writeLE64(w io.ByteWriter, v int64) {
	for i := 0; i < 8; i++ {
		w.WriteByte(uint8(v & 0xff))
		v >>= 8
	}
}
