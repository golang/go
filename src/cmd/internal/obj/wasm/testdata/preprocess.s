// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Input for TestPreprocessGolden. It is assembled with -p runtime so that
// it can name the ABIInternal runtime.deferreturn, which is what compiled
// functions with defers call.

#include "textflag.h"

// Small frame: the prologue compares SP against g.stackguard0 and calls
// morestack_noctxt.
TEXT ·wasmTestSmallFrame(SB), 0, $16-0
	CALL ·wasmTestCallee(SB)
	RET

// Large frame (> StackSmall): the prologue adds framesize-StackSmall to
// the stack guard before comparing.
TEXT ·wasmTestLargeFrame(SB), 0, $1024-0
	CALL ·wasmTestCallee(SB)
	RET

// NEEDCTXT: the prologue calls morestack instead of morestack_noctxt.
TEXT ·wasmTestNeedCtxt(SB), NEEDCTXT, $16-0
	CALL ·wasmTestCallee(SB)
	RET

// NOSPLIT: no stack check.
TEXT ·wasmTestNoSplit(SB), NOSPLIT, $16-0
	CALL ·wasmTestCallee(SB)
	RET

// Calls deferreturn: under GOWASM=stackswitch, it sets FRAMEOFF after the
// prologue. An unwinding call enters a handler that returns 1 unless this is
// the recovering frame; otherwise it calls wasm_unwind_stop and runs the
// exit sequence.
TEXT ·wasmTestDeferReturn(SB), 0, $16-0
	CALL ·wasmTestCallee(SB)
	CALL runtime·deferreturn<ABIInternal>(SB)
	RET

TEXT ·wasmTestCallee(SB), NOSPLIT, $0-0
	RET
