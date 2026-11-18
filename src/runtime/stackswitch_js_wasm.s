// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build wasm.stackswitch

#include "go_asm.h"
#include "textflag.h"

// The js entry points under GOWASM=stackswitch.
// rt0_js_wasm.s has the versions for builds without GOWASM=stackswitch.

// wasm_export_run gets called from JavaScript. It initializes the Go runtime and executes Go code until it needs
// to wait for an event. It does NOT follow the Go ABI. It has two WebAssembly parameters:
// R0: argc (i32)
// R1: argv (i32)
TEXT wasm_export_run(SB),NOSPLIT,$0
	MOVD $runtime·wasmStack+(m0Stack__size-16)(SB), SP

	Get SP
	Get R0 // argc
	I64ExtendI32U
	I64Store $0

	Get SP
	Get R1 // argv
	I64ExtendI32U
	I64Store $8

	I32Const $0 // entry PC_B
	Call runtime·rt0_go(SB)
	Drop
	Call wasm_scheduler_loop(SB)
	Return

// wasm_export_resume gets called from JavaScript. It resumes the execution of Go code until it needs to wait for
// an event.
//
// It runs handleEvent on g, from g's slot (see wasm_resume). If g paused,
// its continuation is parked in wasm_goentry, which restarts at
// g.sched.pc. If JavaScript calls back synchronously while g runs, g's
// slot is initially null, so the host callback runs in a new continuation
// that stays in g's slot when it pauses (reused by further callbacks until
// g's next suspend replaces it).
// Overwriting g.sched.pc is safe in both cases: nothing still needs the PC
// it held. (It would not be safe for a goroutine parked in mcall or
// morestack: RESUME_AFTER_G0 would take the change for a recovered panic.)
TEXT wasm_export_resume(SB),NOSPLIT,$0
	// g0 has no continuation; a host callback would clobber g0.sched.pc.
	Get g
	I64Load g_m(g)
	I32WrapI64
	I64Load $m_g0
	I64Eq
	If
		CALLNORESUME runtime·wasmBadHostCall(SB)
	End

	MOVD $runtime·handleEvent(SB), g_sched+gobuf_pc(g)
	Call wasm_scheduler_loop(SB)
	Return
