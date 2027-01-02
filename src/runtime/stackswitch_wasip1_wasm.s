// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build wasm.stackswitch

#include "go_asm.h"
#include "textflag.h"

// _rt0_wasm_wasip1 under GOWASM=stackswitch. rt0_wasip1_wasm.s has the
// version for builds without GOWASM=stackswitch, and _rt0_wasm_wasip1_lib.
TEXT _rt0_wasm_wasip1(SB),NOSPLIT,$0
	MOVD $runtime·wasmStack+(m0Stack__size-16)(SB), SP

	I32Const $0 // entry PC_B
	Call runtime·rt0_go(SB)
	Drop
	Call wasm_host_loop(SB) // wasmHostKind is wasmHostStart
	Return
