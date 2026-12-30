// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "textflag.h"

// uintptr_t callWithRegs(uintptr_t (*fn)(uintptr_t, ...), uint64_t regs[18])
//
// callWithRegs is a C function. It loads regs into the callee-save registers
// R19-R28 and F8-F15, returns fn(1, 2, ..., 10), and stores what fn left in
// those registers back into regs.
TEXT ·callWithRegs(SB),NOSPLIT|NOFRAME,$0
	SUB	$(8*24), RSP
	// 0(RSP) and 8(RSP) are the stack arguments of fn.
	MOVD	R1, (8*2)(RSP)
	STP	(R19, R20), (8*4)(RSP)
	STP	(R21, R22), (8*6)(RSP)
	STP	(R23, R24), (8*8)(RSP)
	STP	(R25, R26), (8*10)(RSP)
	STP	(R27, g), (8*12)(RSP)
	FSTPD	(F8, F9), (8*14)(RSP)
	FSTPD	(F10, F11), (8*16)(RSP)
	FSTPD	(F12, F13), (8*18)(RSP)
	FSTPD	(F14, F15), (8*20)(RSP)
	STP	(R29, R30), (8*22)(RSP)

	LDP	(8*0)(R1), (R19, R20)
	LDP	(8*2)(R1), (R21, R22)
	LDP	(8*4)(R1), (R23, R24)
	LDP	(8*6)(R1), (R25, R26)
	LDP	(8*8)(R1), (R27, g)
	FLDPD	(8*10)(R1), (F8, F9)
	FLDPD	(8*12)(R1), (F10, F11)
	FLDPD	(8*14)(R1), (F12, F13)
	FLDPD	(8*16)(R1), (F14, F15)

	MOVD	R0, R9
	MOVD	$9, R0
	MOVD	$10, R1
	STP	(R0, R1), (8*0)(RSP)
	MOVD	$1, R0
	MOVD	$2, R1
	MOVD	$3, R2
	MOVD	$4, R3
	MOVD	$5, R4
	MOVD	$6, R5
	MOVD	$7, R6
	MOVD	$8, R7
	BL	(R9)

	MOVD	(8*2)(RSP), R1
	STP	(R19, R20), (8*0)(R1)
	STP	(R21, R22), (8*2)(R1)
	STP	(R23, R24), (8*4)(R1)
	STP	(R25, R26), (8*6)(R1)
	STP	(R27, g), (8*8)(R1)
	FSTPD	(F8, F9), (8*10)(R1)
	FSTPD	(F10, F11), (8*12)(R1)
	FSTPD	(F12, F13), (8*14)(R1)
	FSTPD	(F14, F15), (8*16)(R1)

	LDP	(8*4)(RSP), (R19, R20)
	LDP	(8*6)(RSP), (R21, R22)
	LDP	(8*8)(RSP), (R23, R24)
	LDP	(8*10)(RSP), (R25, R26)
	LDP	(8*12)(RSP), (R27, g)
	FLDPD	(8*14)(RSP), (F8, F9)
	FLDPD	(8*16)(RSP), (F10, F11)
	FLDPD	(8*18)(RSP), (F12, F13)
	FLDPD	(8*20)(RSP), (F14, F15)
	LDP	(8*22)(RSP), (R29, R30)
	ADD	$(8*24), RSP
	RET

// func clobberRegs()
TEXT ·clobberRegs(SB),NOSPLIT,$0-0
	MOVD	ZR, R19
	MOVD	ZR, R20
	MOVD	ZR, R21
	MOVD	ZR, R22
	MOVD	ZR, R23
	MOVD	ZR, R24
	MOVD	ZR, R25
	MOVD	ZR, R26
	FMOVD	ZR, F8
	FMOVD	ZR, F9
	FMOVD	ZR, F10
	FMOVD	ZR, F11
	FMOVD	ZR, F12
	FMOVD	ZR, F13
	FMOVD	ZR, F14
	FMOVD	ZR, F15
	RET
