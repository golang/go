// Copyright 2015 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "textflag.h"

TEXT _rt0_arm64_plan9(SB),NOSPLIT|NOFRAME,$0
	MOVD	R0, _tos(SB)
	// Plan 9 only guarantees 8-byte stack alignment. Preserve the
	// original argument addresses and align SP for the Go ABI.
	MOVD	RSP, R2
	AND	$~15, R2, R3
	MOVD	R3, RSP
	MOVD	0(R2), R0	// argc
	ADD	$8, R2, R1	// argv
	B	runtime·rt0_go(SB)

GLOBL _tos(SB), NOPTR, $8
