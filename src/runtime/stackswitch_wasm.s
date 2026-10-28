// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build wasm.stackswitch

#include "go_asm.h"
#include "textflag.h"

// Accessors for the continuation table (see stackswitch_wasmx.go). An I32Load
// with an FP operand pushes SP itself, but an I32Store does not: each result
// store takes its address from an explicit Get SP pushed beforehand.

// func wasmContTableSize() int32
TEXT ·wasmContTableSize(SB), NOSPLIT, $0-4
	Get SP
	TableSize $const_wasmContTable
	I32Store ret+0(FP)
	RET

// func wasmContTableGrow(delta int32) int32
TEXT ·wasmContTableGrow(SB), NOSPLIT, $0-12
	// The operand stack is shown after each instruction.
	Get SP				// SP: address of the result
	RefNull				// SP, null: value of the new slots
	I32Load delta+0(FP)		// SP, null, delta
	TableGrow $const_wasmContTable	// SP, previous size or -1
	I32Store ret+8(FP)
	RET

// wasm_scheduler_loop resumes goroutine continuations in a loop until
// PAUSE != 0 (checked after each resume), then clears PAUSE and returns
// (signature () -> ()). Callers enter with global g set to the non-g0
// goroutine to run next; g0 has no continuation (see stackswitch_wasmx.go).
// Each $yield stores the yielded continuation back into the slot of the
// goroutine just resumed, then resumes the goroutine now in g if PAUSE == 0.
TEXT wasm_scheduler_loop(SB), NOSPLIT, $0
loop:
	Loop
		// Push the slot twice (Tee and Get): g may change before
		// wasm_resume returns, so the first copy stays on the stack for
		// TableSet.
		I32Load (g_wasmCont+wasmContPerG_index)(g)
		Tee R0
		Get R0
		Call wasm_resume(SB)
		TableSet $const_wasmContTable

		Get PAUSE
		I32Eqz
		BrIf loop
	End

	I32Const $0
	Set PAUSE

	Return

// wasm_resume resumes the continuation in wasmContTable slot R0 (signature
// (slot i32) -> (ref null $cont)) and returns the continuation that
// suspends on $yield, which the caller stores back into the slot. If the
// slot is null, the goroutine has no continuation yet: wasm_resume creates
// one that starts at wasm_goentry (ContNew). Otherwise it clears the slot:
// resuming consumes the continuation, so the slot must not keep the
// reference. Either way, a slot is null while its goroutine runs.
//
// Resume transfers control to wasm_goentry (for a new continuation) or to
// where the continuation last suspended. When that code suspends on $yield,
// control returns here and Resume's (on $yield 0) handler branches to
// label 0 (the function's body as a block), jumping to the end of
// wasm_resume and returning the suspended continuation.
TEXT wasm_resume(SB), NOSPLIT, $0
	// R1 (a ref null $cont local) = the continuation in slot R0.
	Get R0
	TableGet $const_wasmContTable
	Set R1
	Get R1
	RefIsNull
	If
		RefFunc wasm_goentry(SB)
		ContNew
		Set R1
	Else
		Get R0
		RefNull
		TableSet $const_wasmContTable
	End

	Get R1
	Resume

	// Continuations never return normally; they always suspend.
	UNDEF

// wasm_goentry is the root function of every goroutine continuation
// (signature () -> ()). It never returns: a continuation is never finished.
//
// That goes against what Wasm stack switching expects: a continuation should
// eventually return, and an engine may not free one that stays suspended,
// even after the last reference to it is dropped. (Wasmtime 50 frees no
// continuation stacks at all; V8 collects an unreferenced suspended
// continuation.) Instead of finishing a dead goroutine's continuation, the
// runtime reuses it for a later goroutine, so the number of continuations is
// bounded without help from the engine. TODO(#81963): finish continuations
// once goroutine exit no longer unwinds by returning 1, for example by
// throwing out of gogo or with resume_throw.
//
// A Go PC holds the function index PC_F in bits 16..47 and the block index
// PC_B in the low 16 bits. On entry, and each time it restarts at entry,
// wasm_goentry expects:
//   - g set to the goroutine that owns this continuation (not g0),
//   - SP set to the stack pointer at which g.sched.pc runs (for a new
//     goroutine, runtime.goexit+PCQuantum is at 0(SP)),
//   - CTXT set to the closure context for g.sched.pc, and
//   - g.sched.pc != 0 with PC_B == 0 (a function entry).
// It calls wasmBadG if g is g0 and wasmBadEntry if g.sched.pc is not a
// function entry.
//
// It calls the function at PC_F with CallIndirect $0 (type 0 is
// wasm.GoFuncTypeIndex). If the function returns normally (0) to
// runtime.goexit+PCQuantum, the goroutine is done: wasm_goentry calls
// runtime.goexit at its entry (PC_B == 0), not at runtime.goexit+PCQuantum,
// which is past goexit's leading NOP, mid-function. goexit ends the
// goroutine as on other architectures, through goexit1 and mcall(goexit0);
// it unwinds back here (returning 1) when the continuation is reused or
// the scheduler pauses.
//
// If the function returns non-zero (an unwind), or after runtime.goexit
// returns, wasm_goentry suspends on $yield if PAUSE != 0. Then it restarts
// at g.sched.pc: at its entry for a goroutine that reuses this continuation
// or resumes from the host, or mid-function for a recovered panic, whose
// recovering frame resumes at its deferreturn call (PC_B != 0). Each
// function entered mid-function returns normally to its caller's resume
// point, which wasm_goentry calls in turn since the caller's Wasm frame is
// gone. That is the only normal return allowed other than to goexit; any
// other calls wasmBadReturn.
TEXT wasm_goentry(SB), NOSPLIT, $0
entry:
	Loop
		// g0 has no continuation.
		Get g
		I64Load g_m(g)
		I32WrapI64
		I64Load $m_g0
		I64Eq
		If
			CALLNORESUME runtime·wasmBadG(SB)
		End

		// R0 = the PC to call; R1 = 1 once a recovered panic restarted
		// the goroutine mid-function.
		MOVD g_sched+gobuf_pc(g), R0
		MOVD $0, R1

		// A goroutine starts (or resumes from the host) only at a function
		// entry: its PC_B is 0, and its PC is non-zero.
		Get R0
		I64Eqz
		Get R0
		I64Const $0xffff
		I64And
		I64Eqz
		I32Eqz
		I32Or
		If
			CALLNORESUME runtime·wasmBadEntry(SB)
		End

	done:
		Block
		loop:
			Loop
				// Push PC_B and PC_F of R0.
				Get R0
				I32WrapI64
				I32Const $0xffff
				I32And // PC_B

				Get R0
				I64Const $16
				I64ShrU
				I32WrapI64 // PC_F

				// Type 0 is wasm.GoFuncTypeIndex, (PC_B i32) -> (i32).
				CallIndirect $0
				I32Eqz
				If
					// A normal return. RET added 8 to SP: the return
					// PC is at -8(SP).
					Get SP
					I32Const $8
					I32Sub
					I64Load $0
					Set R0

					// If the goroutine's function returned to
					// runtime.goexit+PCQuantum, the goroutine is done.
					Get R0
					I64Const $runtime·goexit(SB)
					I64Const $1 // PCQuantum
					I64Add
					I64Eq
					BrIf done

					// TODO(#81963): drop this case once a recovered
					// panic unwinds to the recovering frame. After a
					// restart mid-function, continue at the caller's
					// post-CALL resume point.
					Get R1
					I64Eqz
					Get R0
					I64Const $0xffff
					I64And
					I64Eqz
					I32Or
					If
						CALLNORESUME runtime·wasmBadReturn(SB)
					End
					Br loop
				End

				// Callees set PAUSE only when they unwind.
				Get PAUSE
				If
					// Yield to wasm_scheduler_loop when pausing to the
					// host.
					Suspend $const_wasmYieldTag
					Br entry
				End

				// An unwind inside the continuation: another goroutine
				// reuses it (PC_B == 0), or a recovered panic resumes
				// mid-function (PC_B != 0).
				MOVD g_sched+gobuf_pc(g), R0
				Get R0
				I64Const $0xffff
				I64And
				I64Eqz
				BrIf entry
				MOVD $1, R1
				Br loop
			End
		End

		// The goroutine is done. goexit returns 1 when this continuation
		// is reused for a new goroutine (which starts at entry) or when
		// the scheduler pauses to the host.
		I32Const $0 // entry PC_B
		Call runtime·goexit(SB)
		Drop
		Get PAUSE
		If
			Suspend $const_wasmYieldTag
		End
		Br entry
	End
	UNDEF
