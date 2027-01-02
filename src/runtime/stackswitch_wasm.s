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
// Because g0 runs on the switching goroutine's Wasm stack, a handoff
// between goroutines (g1 -> g0 -> g2) is one $yield suspend and one resume.
// On each $yield, the yielded continuation is stored back into the slot of
// the goroutine just resumed; if PAUSE == 0, the loop resumes the goroutine
// now in g. A goroutine that has not run yet has no slot: this loop calls
// wasmContStart to give it one first, saving CTXT (the new goroutine's
// closure context, loaded by gogo) on the operand stack across the call.
TEXT wasm_scheduler_loop(SB), NOSPLIT, $0
loop:
	Loop
		I32Load (g_wasmCont+wasmContPerG_index)(g)
		I32Eqz
		If
			Get CTXT
			CALLNORESUME runtime·wasmContStart(SB)
			Set CTXT
		End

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

// FREE_SLOT pushes the address of wasmContFree[wasmContPooled].
#define FREE_SLOT \
	I32Const $runtime·wasmContFree(SB); \
	I32Load $0; \
	I32Const $runtime·wasmContPooled(SB); \
	I32Load $0; \
	I32Const $4; \
	I32Mul; \
	I32Add

// wasm_resume resumes the continuation in wasmContTable slot R0 (signature
// (slot i32) -> (ref null $cont)) and returns the continuation that
// suspends on $yield, which the caller stores back into the slot. If the
// slot is null (it is new, or the host called into Go while the goroutine
// runs on an outer continuation), wasm_resume takes a continuation from the
// pool (see wasmContFree), or creates one that starts at wasm_goentry
// (ContNew) if the pool is empty. A pooled continuation is parked in
// RESUME_AFTER_MCALL (and unwinds to wasm_goentry) or in wasm_goentry. If
// the slot is non-null, wasm_resume clears it: resuming consumes the
// continuation, so the slot must not keep the reference. Either way, a slot
// is null while its goroutine runs.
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
		I32Const $runtime·wasmContPooled(SB)
		I32Load $0
		If
			// wasmContPooled--; R2 = wasmContFree[wasmContPooled].
			I32Const $runtime·wasmContPooled(SB)
			I32Const $runtime·wasmContPooled(SB)
			I32Load $0
			I32Const $1
			I32Sub
			I32Store $0
			FREE_SLOT
			I32Load $0
			Set R2

			// R1 = the continuation in slot R2, which becomes null.
			Get R2
			TableGet $const_wasmContTable
			Set R1
			Get R2
			RefNull
			TableSet $const_wasmContTable
		Else
			RefFunc wasm_goentry(SB)
			ContNew
			Set R1
			I32Const $runtime·wasmContCreated(SB)
			I32Const $runtime·wasmContCreated(SB)
			I32Load $0
			I32Const $1
			I32Add
			I32Store $0
		End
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
// the wrapper of the active //go:wasmexport call, the export call is done
// (see wasm_export_call). If it returns normally to
// runtime.goexit+PCQuantum, the goroutine is done: wasm_goentry calls
// runtime.goexit at its entry (PC_B == 0), not at runtime.goexit+PCQuantum,
// which is past goexit's leading NOP, mid-function. goexit ends the
// goroutine as on other architectures, through goexit1 and mcall(goexit0);
// it unwinds back here (returning 1) when the continuation is reused (see
// RESUME_AFTER_G0). Any other normal return calls wasmBadExportReturn (while
// g runs a //go:wasmexport call) or wasmBadReturn.
//
// If the function returns non-zero (an unwind), or after runtime.goexit
// returns, wasm_goentry suspends on $yield if PAUSE != 0. Then it restarts
// at g.sched.pc, at its entry: for a goroutine that reuses this
// continuation, one that resumes from the host, or one that restarts at
// wasmGoexit0 (wasmPendingGoexit). A recovered panic never unwinds to here:
// the unwind stops at the recovering frame (see RESUME_AFTER_G0), or the
// recovery waits for the host to return to the recovering frame's
// continuation (see wasmHostLevel). If a recovered panic's unwind reaches
// here, wasmBadUnwind throws. Continuations never return normally: they
// suspend for reuse (see wasmContFree) or are destroyed by $exit.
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

		// R0 = the PC to call.
		MOVD g_sched+gobuf_pc(g), R0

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
			// Push entry PC_B (0, checked above) and PC_F of R0.
			I32Const $0 // PC_B
			Get R0
			I64Const $16
			I64ShrU
			I32WrapI64 // PC_F

			// Type 0 is wasm.GoFuncTypeIndex, (PC_B i32) -> (i32).
			CallIndirect $0
			I32Eqz
			If
				// A normal return. RET added 8 to SP: the return PC is
				// at -8(SP).
				Get SP
				I32Const $8
				I32Sub
				I64Load $0
				Set R0

				// If it returns to the wrapper of the active
				// //go:wasmexport call, mark the call done and suspend
				// with PAUSE set so wasm_host_loop returns to
				// wasm_export_call (and then the wrapper). The next
				// resume restarts at g.sched.pc.
				Get R0
				I64Const $16
				I64ShrU
				I32WrapI64 // PC_F
				I32Const $runtime·wasmExportStop(SB)
				I32Load $0
				I32Eq
				If
					// Export calls must return in LIFO order: check that g
					// and the wrapper's SP offset (g.stack.hi - (SP - 8))
					// match the active call (see wasmExportStop).
					I64Load (g_stack+stack_hi)(g)
					I32WrapI64
					Get SP
					I32Const $8
					I32Sub
					I32Sub
					I32Const $runtime·wasmExportSP(SB)
					I32Load $0
					I32Ne
					Get g
					I32Const $runtime·wasmExportG(SB)
					I64Load $0
					I64Ne
					I32Or
					If
						CALLNORESUME runtime·wasmBadExportReturn(SB)
					End
					I32Const $runtime·wasmExportStop(SB)
					I32Const $-1
					I32Store $0
					I32Const $1
					Set PAUSE
					Suspend $const_wasmYieldTag
					Br entry
				End

				// If the goroutine's function returned to
				// runtime.goexit+PCQuantum, the goroutine is done.
				Get R0
				I64Const $runtime·goexit(SB)
				I64Const $1 // PCQuantum
				I64Add
				I64Eq
				BrIf done

				// Nothing else returns normally to here: a goroutine
				// only restarts at a function entry. While g runs a
				// //go:wasmexport call, a return to another wrapper is
				// out of order.
				I32Load (g_wasmCont+wasmContPerG_exports)(g)
				If
					CALLNORESUME runtime·wasmBadExportReturn(SB)
				End
				CALLNORESUME runtime·wasmBadReturn(SB)
			End

			// A recovered panic must not unwind to the continuation's
			// root function (see wasmUnwindOff).
			I32Const $runtime·wasmUnwindOff(SB)
			I32Load $0
			If
				CALLNORESUME runtime·wasmBadUnwind(SB)
			End

			// On an unwind, PAUSE is set when pausing to the host.
			Get PAUSE
			If
				// Yield to wasm_scheduler_loop when pausing to the host.
				Suspend $const_wasmYieldTag
			End

			// Otherwise restart at g.sched.pc: another goroutine
			// reuses this continuation, or gp restarts at
			// wasmGoexit0 (wasmPendingGoexit).
			Br entry
		End

		// The goroutine is done. goexit returns 1 when this continuation is
		// reused for a new goroutine (which starts at entry); the PAUSE
		// check below is defensive.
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

// wasm_unwind_stop is called by the recovering frame's unwind handler with
// the PC it resumes at in R0. It clears wasmUnwindOff and checks that R0
// equals wasmUnwindTarget (the PC runtime.recovery recorded), or throws.
// The handler then runs the function's exit sequence (see
// cmd/internal/obj/wasm.appendUnwindHandler).
TEXT wasm_unwind_stop(SB), NOSPLIT, $0
	I32Const $runtime·wasmUnwindOff(SB)
	I32Const $0
	I32Store $0

	I32Const $runtime·wasmUnwindTarget(SB)
	I64Load $0
	Get R0
	I64Ne
	If
		CALLNORESUME runtime·wasmBadUnwindStop(SB)
	End

	Return

// POOL_CHECK throws if wasmContFree has no null slot, which wasmHostEnter's
// reservations make impossible when wasm_host_loop pools a level's
// continuation.
#define POOL_CHECK \
	I32Const $runtime·wasmContPooled(SB); \
	I32Load $0; \
	I32Const $runtime·wasmContFree+8(SB); \
	I32Load $0; \
	I32GeU; \
	If; \
		CALLNORESUME runtime·wasmBadPool(SB); \
	End

// POOL_INC increments wasmContPooled.
#define POOL_INC \
	I32Const $runtime·wasmContPooled(SB); \
	I32Const $runtime·wasmContPooled(SB); \
	I32Load $0; \
	I32Const $1; \
	I32Add; \
	I32Store $0

// FREE_END pushes the address of wasmContFree[len(wasmContFree)].
#define FREE_END \
	I32Const $runtime·wasmContFree(SB); \
	I32Load $0; \
	I32Const $runtime·wasmContFree+8(SB); \
	I32Load $0; \
	I32Const $4; \
	I32Mul; \
	I32Add

// POOL_PUSH pools the dead g gp's slot and about-to-suspend continuation:
// it inserts gp.wasmCont.index at wasmContFree[wasmContPooled] (moving any
// null slot there to the end), increments wasmContPooled and
// len(wasmContFree), and resets gp.wasmCont.index to 0. When this
// continuation suspends, wasm_scheduler_loop stores it in gp's old slot,
// now in the pool. wasmContFree has room because gp's slot is not in it (see
// wasmContNext); POOL_PUSH throws if wasmContFree is full.
#define POOL_PUSH(gp) \
	I32Const $runtime·wasmContFree+8(SB); \
	I32Load $0; \
	I32Const $runtime·wasmContFree+16(SB); \
	I32Load $0; \
	I32GeU; \
	If; \
		CALLNORESUME runtime·wasmBadPool(SB); \
	End; \
	FREE_END; \
	FREE_SLOT; \
	I32Load $0; \
	I32Store $0; \
	FREE_SLOT; \
	I32Load (g_wasmCont+wasmContPerG_index)(gp); \
	I32Store $0; \
	Get gp; \
	I32WrapI64; \
	I32Const $0; \
	I32Store $(g_wasmCont+wasmContPerG_index); \
	I32Const $runtime·wasmContFree+8(SB); \
	I32Const $runtime·wasmContFree+8(SB); \
	I64Load $0; \
	I64Const $1; \
	I64Add; \
	I64Store $0; \
	POOL_INC

// RESUME_AFTER_G0 (for morestack) and RESUME_AFTER_MCALL (for mcall) finish
// a switch to g0 whose code ended in gogo, which unwound back here. owner is
// the g that this Wasm stack belongs to; pc and goid are owner.sched.pc and
// owner.goid saved before switching.
//
// PAUSE cannot reach these macros: runtime.exit throws $exit, and
// runtime.pause runs only on non-g0 goroutines. If PAUSE is set anyway,
// they call wasmBadPause. If gogo switched to another goroutine, it
// suspends this continuation, which wasm_scheduler_loop stores in owner's
// slot and resumes when owner runs again. In RESUME_AFTER_MCALL, if owner
// is still _Gdead, it first pools this continuation with owner's slot
// (POOL_PUSH) so any goroutine may reuse it (goexit0's scheduling may
// already have reused owner for a new goroutine, which then resumes this
// continuation itself). morestack uses RESUME_AFTER_G0, which omits
// pooling because goroutines die only in mcall.
//
// A goroutine dies here in mcall(goexit0) (from runtime.goexit or
// runtime.Goexit) or mcall(coroswitch_m) (coroutine exit): as on other
// architectures, its frames are abandoned, not unwound. When a new goroutine
// reuses this continuation, on owner or another g, it resumes it with a new
// goid, so RESUME_AFTER_G0 returns 1 to unwind the dead frames to
// wasm_goentry, which starts the new goroutine at g.sched.pc. Nothing
// re-enters the dead frames: their unwind handlers return 1, since
// wasmUnwindOff is 0 (RESUME_SAME_G checks it and calls wasmBadUnwindOff
// otherwise).
//
// If owner.sched.pc changed (a recovered panic), gogo has already set SP to
// the recovering frame's SP. RESUME_AFTER_G0 saves SP, switches temporarily
// to g0's stack to call wasmPrepareUnwind, restores g, and sets SP to
// wasmUnwindSP. If the recovering frame is on this continuation,
// wasmUnwindSP is the recovering frame's SP and it returns 1 to unwind the
// frames above it (see wasmUnwindOff); callers' Wasm frames stay live. If
// the recovering frame is on an outer continuation, below a host call into
// Go, wasmUnwindSP is the host level's boundary SP and it suspends with PAUSE
// set instead, so that the level's wasm_host_loop pools this continuation
// and returns to the host with the recovery pending (see wasmHostLevel);
// whoever reuses this continuation returns 1 to unwind it. Otherwise it
// falls through, and the caller continues where owner switched.
//
// owner is a *g held in a Wasm local across the call on g0 and across
// Suspend, where the garbage collector, which scans only linear memory,
// can't see it. That is safe because a g is never freed: allgs keeps every
// g reachable.
//
// The recovery path uses R7 and R8 as scratch registers, so owner must be
// neither.
#define RESUME_AFTER_G0(owner, pc, goid) \
	Get PAUSE; \
	If; \
		CALLNORESUME runtime·wasmBadPause(SB); \
	End; \
	Get g; \
	Get owner; \
	I64Ne; \
	If; \
		Suspend $const_wasmYieldTag; \
	End; \
	RESUME_SAME_G(owner, pc, goid)

#define RESUME_AFTER_MCALL(owner, pc, goid) \
	Get PAUSE; \
	If; \
		CALLNORESUME runtime·wasmBadPause(SB); \
	End; \
	Get g; \
	Get owner; \
	I64Ne; \
	If; \
		I32Load g_atomicstatus(owner); \
		I32Const $const__Gdead; \
		I32Eq; \
		If; \
			POOL_PUSH(owner); \
		End; \
		Suspend $const_wasmYieldTag; \
	End; \
	RESUME_SAME_G(owner, pc, goid)

// RESUME_SAME_G is the tail shared by RESUME_AFTER_G0 and
// RESUME_AFTER_MCALL, run once this continuation resumes (on owner or
// another g from the pool).
#define RESUME_SAME_G(owner, pc, goid) \
	Get goid; \
	I64Load g_goid(g); \
	I64Ne; \
	If; \
		I32Const $runtime·wasmUnwindOff(SB); \
		I32Load $0; \
		If; \
			CALLNORESUME runtime·wasmBadUnwindOff(SB); \
		End; \
		I32Const $1; \
		Return; \
	End; \
	Get pc; \
	I64Load g_sched+gobuf_pc(g); \
	I64Ne; \
	If; \
		MOVD SP, R7; \
		MOVD g_m(g), R8; \
		MOVD m_g0(R8), R8; \
		I64Load (g_sched+gobuf_sp)(R8); \
		I64Const $24; \
		I64Sub; \
		I32WrapI64; \
		Set SP; \
		MOVD R8, g; \
		MOVD owner, 0(SP); \
		MOVD R7, 8(SP); \
		MOVD g_sched+gobuf_pc(owner), 16(SP); \
		CALLNORESUME runtime·wasmPrepareUnwind(SB); \
		MOVD owner, g; \
		I32Const $runtime·wasmUnwindSP(SB); \
		I32Load $0; \
		Set SP; \
		I32Const $runtime·wasmUnwindAction(SB); \
		I32Load $0; \
		I32Const $const_wasmPendingThrowExit; \
		I32Eq; \
		If; \
			I32Const $1; \
			Set PAUSE; \
			Suspend $const_wasmYieldTag; \
		End; \
		I32Const $1; \
		Return; \
	End

// func wasmGoexit0()
TEXT runtime·wasmGoexit0(SB), NOSPLIT|TOPFRAME, $8-0
	MOVD $runtime·wasmGoexit0Fn(SB), 0(SP)
	CALL runtime·mcall(SB)
	UNDEF

DATA	runtime·wasmGoexit0Fn+0(SB)/8, $runtime·goexit0(SB)
GLOBL	runtime·wasmGoexit0Fn(SB), RODATA, $8

// func wasmImportPending()
//
// The wrapper of every host import calls wasmImportPending when the host
// returns while an action is pending at some host level (wasmUnwindPending
// != 0; see cmd/internal/obj/wasm.appendPendingUnwind). It calls
// wasmPendingAtImport and does what it set wasmUnwindAction to: return 0 for
// the import to continue normally, or set SP to wasmUnwindSP and either
// return 1 (wasmPendingUnwind), for the wrapper to return 1 and unwind to the
// recovering frame (or, for a pending Goexit, the dead frames to
// wasm_goentry), or abandon this host level (wasmPendingThrowExit): suspend
// with PAUSE set, for the level's wasm_host_loop to pool this continuation,
// and return 1 when it is reused, to unwind it.
//
// The wrapper calls it with a Wasm call and does not push a return address,
// so its SP is the wrapper's, and wasmPendingAtImport's caller SP is the
// wrapper's SP. It never uses RET, which would pop one.
TEXT runtime·wasmImportPending(SB), NOSPLIT, $0-0
	CALLNORESUME runtime·wasmPendingAtImport(SB)
	I32Const $runtime·wasmUnwindAction(SB)
	I32Load $0
	I32Eqz
	If
		I32Const $0
		Return
	End
	I32Const $runtime·wasmUnwindSP(SB)
	I32Load $0
	Set SP
	I32Const $runtime·wasmUnwindAction(SB)
	I32Load $0
	I32Const $const_wasmPendingThrowExit
	I32Eq
	If
		I32Const $1
		Set PAUSE
		Suspend $const_wasmYieldTag
	End
	I32Const $1
	Return

// func wasmMcallGoexit()
//
// mcall calls wasmMcallGoexit inside a host callback (wasmHostDepth > 1),
// with fn in CTXT, using a Wasm call that pushes no return address, so its
// SP is mcall's. If fn is goexit0 (the goroutine is exiting) and the host
// called in on the goroutine at the innermost host level, for a js
// callback, wasmHostGoexit prepares to end that level, and
// wasmMcallGoexit abandons this continuation: it sets SP to wasmUnwindSP
// and suspends with PAUSE set, so that wasm_host_loop pools the
// continuation and returns to the host as if the callback had returned.
// It returns 1 when the continuation is reused, for mcall to return 1 and
// unwind it, and 0 otherwise. It never uses RET, which would pop a return
// address.
TEXT runtime·wasmMcallGoexit(SB), NOSPLIT, $0-0
	Get CTXT
	I32WrapI64
	I32Load $2 // fn's PC_F
	I64Const $runtime·goexit0(SB)
	I64Const $16
	I64ShrU
	I32WrapI64
	I32Ne
	If
		I32Const $0
		Return
	End
	CALLNORESUME runtime·wasmHostGoexit(SB)
	I32Const $runtime·wasmUnwindAction(SB)
	I32Load $0
	I32Const $const_wasmPendingThrowExit
	I32Ne
	If
		I32Const $0
		Return
	End
	I32Const $runtime·wasmUnwindSP(SB)
	I32Load $0
	Set SP
	I32Const $1
	Set PAUSE
	Suspend $const_wasmYieldTag
	I32Const $1
	Return

// func mcall(fn func(*g))
// Switch to m.g0's stack, call fn(g).
// Fn must never return. It should gogo(&g.sched)
// to keep running g.
//
// fn runs on g0's Go stack but on this goroutine's Wasm stack; see
// RESUME_AFTER_MCALL.
TEXT runtime·mcall(SB), NOSPLIT, $0-8
	MOVD fn+0(FP), CTXT

	// Inside a host callback (wasmHostDepth > 1), a goroutine that exits
	// may have to end the innermost host level first (see
	// wasmMcallGoexit). The test is inline and the rest out of line, so
	// that other calls to mcall pay only for the test.
	I32Const $runtime·wasmHostDepth(SB)
	I32Load $0
	I32Const $1
	I32GtS
	If
		I32Const $0 // entry PC_B
		Call runtime·wasmMcallGoexit(SB)
		If
			I32Const $1
			Return
		End
		MOVD fn+0(FP), CTXT
	End

	// R2 = m.g0
	MOVD g_m(g), R1
	MOVD m_g0(R1), R2

	// Save the caller's PC and SP in g.sched, keeping caller's PC in R0.
	MOVD 0(SP), R0
	MOVD R0, g_sched+gobuf_pc(g)        // caller's PC
	MOVD $fn+0(FP), g_sched+gobuf_sp(g) // caller's SP

	// Calling mcall from g0 is a fatal runtime error.
	Get g
	Get R2
	I64Eq
	If
		JMP runtime·badmcall(SB)
	End

	// A goroutine must not exit while running a //go:wasmexport call (see
	// wasmContPerG.exports). It exits in mcall(goexit0) (runtime.Goexit,
	// or a return to goexit) or, for a coroutine, in mcall(coroswitch_m)
	// with g.coroexit set (coroexit); both end in gdestroy.
	I32Load (g_wasmCont+wasmContPerG_exports)(g)
	If
		Get CTXT
		I32WrapI64
		I32Load $2 // fn's PC_F
		I64Const $runtime·goexit0(SB)
		I64Const $16
		I64ShrU
		I32WrapI64
		I32Eq
		I32Load8U g_coroexit(g)
		I32Or
		If
			CALLNORESUME runtime·wasmBadExportExit(SB)
		End
	End

	// R3 = the g this Wasm stack belongs to, R4 = its goroutine's goid.
	MOVD g, R3
	MOVD g_goid(g), R4

	// Switch SP to g0's stack and push a synthetic mstart return address
	// plus the gp argument for fn(gp).
	I64Load (g_sched+gobuf_sp)(R2)
	I64Const $16
	I64Sub
	I32WrapI64
	Set SP
	NOP	SP	// tell vet SP changed - stop checking offsets
	MOVD $runtime·mstart(SB), 0(SP)
	MOVD g, 8(SP)
	MOVD R2, g

	// Call fn. It returns 1 once gogo unwinds.
	I32Const $0 // entry PC_B
	Get CTXT
	I32WrapI64
	I32Load $2 // PC_F
	CallIndirect $0
	I32Eqz
	If
		CALLNORESUME runtime·badmcall2(SB)
		CALLNORESUME runtime·abort(SB)
	End

	RESUME_AFTER_MCALL(R3, R0, R4)
	I32Const $0
	Return

// gogo, systemstack and morestack_noctxt are shared with the default port
// in asm_wasm.s. gogo returns 1 to unwind g0's frames back to mcall or
// morestack (see RESUME_AFTER_G0). systemstack needs no change: fn never
// switches goroutines, so it runs on g0's Go stack but on this goroutine's
// Wasm stack.

// morestack is called from function f's prologue when more stack space is
// required.
//
// newstack runs on g0's Go stack but on this goroutine's Wasm stack; see
// RESUME_AFTER_G0. Unless RESUME_AFTER_G0 unwinds, morestack returns 0 to
// f's prologue, which loops to recheck the stack bound (for example, if
// newstack handled a preemption request without growing the stack), as on
// other architectures.
TEXT runtime·morestack(SB), NOSPLIT, $0-0
	// R1 = g.m, R2 = m.g0
	MOVD g_m(g), R1
	MOVD m_g0(R1), R2

	// Save f's context in g.sched, keeping f's PC in R0.
	NOP	SP	// tell vet SP changed - stop checking offsets
	MOVD 0(SP), R0
	MOVD R0, g_sched+gobuf_pc(g)
	MOVD $8(SP), g_sched+gobuf_sp(g) // f's SP
	MOVD CTXT, g_sched+gobuf_ctxt(g)

	// Cannot grow scheduler stack (m.g0).
	Get g
	Get R2
	I64Eq
	If
		CALLNORESUME runtime·badmorestackg0(SB)
		CALLNORESUME runtime·abort(SB)
	End

	// Cannot grow signal stack (m.gsignal).
	Get g
	I64Load m_gsignal(R1)
	I64Eq
	If
		CALLNORESUME runtime·badmorestackgsignal(SB)
		CALLNORESUME runtime·abort(SB)
	End

	// Record f's caller in m.morebuf.
	MOVD 8(SP), m_morebuf+gobuf_pc(R1)
	MOVD $16(SP), m_morebuf+gobuf_sp(R1) // f's caller's SP
	MOVD g, m_morebuf+gobuf_g(R1)

	// R3 = the g this Wasm stack belongs to, R4 = its goroutine's goid.
	MOVD g, R3
	MOVD g_goid(g), R4

	// Switch SP to g0's stack and push a synthetic morestack return address.
	I64Load (g_sched+gobuf_sp)(R2)
	I64Const $8
	I64Sub
	I32WrapI64
	Set SP
	MOVD $runtime·morestack(SB), 0(SP)
	MOVD R2, g

	// Call newstack. It returns 1 once gogo unwinds.
	I32Const $0 // entry PC_B
	Call runtime·newstack(SB)
	I32Eqz
	If
		CALLNORESUME runtime·abort(SB) // newstack must not return
	End

	RESUME_AFTER_G0(R3, R0, R4)

	I32Const $0
	Return

// wasm_host_loop runs wasm_scheduler_loop for a call from the host, on a new
// host level d (see wasmHostLevel), whose kind its caller has stored in
// wasmHostKind. Level 0 is the program's start, a top-level
// //go:wasmexport call, or a js event after Go returned to the event loop.
// It returns when wasm_scheduler_loop returns (the call ended, or a pending
// recovery abandoned the level: wasmUnwindAction == wasmPendingThrowExit),
// or when runtime.exit throws $exit at level 0. PAUSE is cleared before
// returning or rethrowing. When nested (d >= 1) and runtime.exit threw
// $exit, it restores wasmHostDepth, drops the level's continuation, and
// rethrows $exit so the outermost loop catches it and stops the program
// instead of returning into outer Go frames (unless a JS try/catch such as
// syscall/js.valueCall intercepts the WebAssembly.Exception).
//
// At a level d >= 1, the host called back into Go synchronously, while g
// runs on an outer continuation, so g's slot is null, and the nested loop
// runs g on a pooled or new continuation (see wasm_resume). When the call
// ends, that continuation is parked in g's slot; wasm_host_loop moves it
// into a null slot of wasmContFree (reserved by wasmHostEnter), leaving g's
// slot null again.
TEXT wasm_host_loop(SB), NOSPLIT, $0
	CALLNORESUME runtime·wasmHostEnter(SB)

	// R1 = d, the new level.
	I32Const $runtime·wasmHostDepth(SB)
	I32Load $0
	I32Const $1
	I32Sub
	Set R1

	// R0 = g's slot, R2 = g.
	I32Load (g_wasmCont+wasmContPerG_index)(g)
	Set R0
	MOVD g, R2

	// R3 stays 1 if $exit is caught, 0 on normal return.
	I32Const $1
	Set R3
	Block
		TryTable $const_wasmExitTag // catch $exit, branching to the end of Block
			Call wasm_scheduler_loop(SB)
			I32Const $0
			Set R3
		End
	End
	I32Const $0
	Set PAUSE

	// wasmHostDepth = d.
	I32Const $runtime·wasmHostDepth(SB)
	Get R1
	I32Store $0

	Get R1
	I32Eqz
	If
		// Level 0: on normal return, g's continuation stays parked in
		// its slot; if $exit was caught, stop here.
		I32Const $runtime·wasmUnwindAction(SB)
		I32Const $0
		I32Store $0
		Return
	End

	Get R3
	If
		// runtime.exit threw $exit, maybe on another goroutine, so R0's
		// continuation may be parked mid-call: drop it instead of
		// pooling, and rethrow.
		Get R0
		RefNull
		TableSet $const_wasmContTable
		Throw $const_wasmExitTag
	End

	// The loop returns when the call ends, on the goroutine that the host
	// called in on, whose continuation is then in its slot (R0). If
	// another goroutine paused instead, R0's continuation is parked in the
	// middle of the call: it must not be pooled. Compare g's, not slots: a
	// new goroutine may take the same slot back from the pool. A new
	// goroutine that reuses R2 after the callback's goroutine exits cannot
	// end the level: a js callback ends only when the original goroutine
	// returns from wasmHandleEvent or abandons the level (recovery or
	// wasmMcallGoexit, which need wasmHostLevel.gp, cleared on exit by
	// wasmHostGoexit), and while its event is pending, beforeIdle starts
	// no goroutine that pauses. For an export call, the goroutine cannot
	// exit while the call is active (see wasmContPerG.exports), so no new
	// goroutine can reuse its g to end the level.
	Get R2
	Get g
	I64Ne
	If
		CALLNORESUME runtime·wasmHostBadReturn(SB)
	End

	// Pool R0's continuation: table[wasmContFree[wasmContPooled]] =
	// table[R0]; table[R0] = null; wasmContPooled++. g keeps its slot: the
	// outer wasm_scheduler_loop stores g's outer continuation there.
	POOL_CHECK
	FREE_SLOT
	I32Load $0
	Get R0
	TableGet $const_wasmContTable
	TableSet $const_wasmContTable
	Get R0
	RefNull
	TableSet $const_wasmContTable
	POOL_INC

	// A pending recovery that abandoned this level is done with it.
	I32Const $runtime·wasmUnwindAction(SB)
	I32Const $0
	I32Store $0
	Return

// wasm_export_call runs the Go function at pc (R0) for the wrapper of a
// //go:wasmexport function, generated by cmd/internal/obj/wasm. The wrapper
// has stored the function's arguments and its own return address at SP, as
// for a call.
//
// The Go function may switch goroutines (suspending the Wasm stack), so it
// cannot run on the host's stack. It runs in a continuation via g's slot
// under wasm_host_loop, as wasm_export_resume runs
// runtime.wasmHandleEvent: if the host called in while g is running, g's
// slot is null, and a pooled or new continuation runs it (see wasm_resume).
// wasm_goentry ends the loop when the function returns to the
// wrapper: it checks that the wrapper's PC_F, g and the wrapper's SP (as an
// offset below g.stack.hi) match wasmExportStop, wasmExportG and
// wasmExportSP, sets wasmExportStop to -1, and suspends with PAUSE set.
// Nested export calls save and restore all three, and must return in LIFO
// order. An export call that ends without returning to the wrapper (a
// top-level exit, or on js the scheduler pausing because every goroutine is
// blocked) traps: it has no result to return. A nested exit rethrows $exit
// past wasm_export_call to the outermost host loop. A pending recovery that
// abandons the export's level returns to the host instead.
//
// Overwriting g.sched.pc is safe: g is running (the host called in during
// one of its calls to the host) or parked by a PAUSE suspend in
// wasm_goentry, which restarts at g.sched.pc anyway.
TEXT wasm_export_call(SB), NOSPLIT, $0
	// Calling into Go while g is g0 would clobber g0's sched.pc.
	Get g
	I64Load g_m(g)
	I32WrapI64
	I64Load $m_g0
	I64Eq
	If
		CALLNORESUME runtime·wasmBadHostCall(SB)
	End

	// R1, R2, R3 = the previous wasmExportStop, wasmExportSP and
	// wasmExportG.
	I32Const $runtime·wasmExportStop(SB)
	I32Load $0
	Set R1
	I32Const $runtime·wasmExportSP(SB)
	I32Load $0
	Set R2
	I32Const $runtime·wasmExportG(SB)
	I64Load $0
	Set R3

	// wasmExportStop = PC_F of the wrapper, from the return address at
	// 0(SP); wasmExportSP = g.stack.hi - SP; wasmExportG = g.
	I32Const $runtime·wasmExportStop(SB)
	Get SP
	I32Load $2
	I32Store $0
	I32Const $runtime·wasmExportSP(SB)
	I64Load (g_stack+stack_hi)(g)
	I32WrapI64
	Get SP
	I32Sub
	I32Store $0
	I32Const $runtime·wasmExportG(SB)
	Get g
	I64Store $0

	// g.wasmCont.exports++ for the duration of the call.
	Get g
	I32WrapI64
	I32Load (g_wasmCont+wasmContPerG_exports)(g)
	I32Const $1
	I32Add
	I32Store $(g_wasmCont+wasmContPerG_exports)

	MOVD R0, g_sched+gobuf_pc(g)
	I32Const $runtime·wasmHostKind(SB)
	I32Const $const_wasmHostExport
	I32Store $0
	Call wasm_host_loop(SB)

	// wasm_goentry sets wasmExportStop to -1 when the function returns,
	// and so does wasmAbandonLevel when a pending recovery abandons this
	// level (see wasmHostLevel): then return to the host as if the
	// function had returned. Otherwise the call ended without a result.
	// The program may have exited, so trap rather than call throw.
	I32Const $runtime·wasmExportStop(SB)
	I32Load $0
	I32Const $-1
	I32Ne
	If
		// Undo the call's state first: if the host catches the trap,
		// a late return to this wrapper must not match stale state.
		// Decrement exports on the call's g (wasmExportG, which may not
		// be g) and restore wasmExportStop, wasmExportSP and
		// wasmExportG. R0 (pc) is free now.
		I32Const $runtime·wasmExportG(SB)
		I64Load $0
		Set R0
		Get R0
		I32WrapI64
		Get R0
		I32WrapI64
		I32Load $(g_wasmCont+wasmContPerG_exports)
		I32Const $1
		I32Sub
		I32Store $(g_wasmCont+wasmContPerG_exports)
		I32Const $runtime·wasmExportStop(SB)
		Get R1
		I32Store $0
		I32Const $runtime·wasmExportSP(SB)
		Get R2
		I32Store $0
		I32Const $runtime·wasmExportG(SB)
		Get R3
		I64Store $0
		UNDEF
	End

	// The call is done, on g, which wasm_goentry checked:
	// g.wasmCont.exports--.
	Get g
	I32WrapI64
	I32Load (g_wasmCont+wasmContPerG_exports)(g)
	I32Const $1
	I32Sub
	I32Store $(g_wasmCont+wasmContPerG_exports)

	I32Const $runtime·wasmExportStop(SB)
	Get R1
	I32Store $0
	I32Const $runtime·wasmExportSP(SB)
	Get R2
	I32Store $0
	I32Const $runtime·wasmExportG(SB)
	Get R3
	I64Store $0
	Return
