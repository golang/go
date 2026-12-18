// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "textflag.h"

// Packs the non-nil values of bufp[0:n] at the front of bufp, returning the
// packed length.
//
// Processes 8 pointers (64 bytes) per iteration using baseline ARMv8.0 NEON
// 64-bit non-zero tests (VCMTST) and 2-register 32-byte byte-table compaction
// (VTBL), eliminating data-dependent branches and overlapping scalar stores.
//
// func FilterNilARM64(bufp *uintptr, n int32) int32
TEXT ·FilterNilARM64(SB), NOSPLIT, $0-20
	MOVD	bufp+0(FP), R0      // R0 = read cursor
	MOVW	n+8(FP), R1         // R1 = remaining count (sign-extended)
	CMPW	$0, R1
	BLE	empty
	MOVD	R0, R2              // R2 = base
	MOVD	R0, R3              // R3 = write cursor

	CMP	$4, R1
	BLT	tail_setup

	// V28/V29 pack dual 32-bit lane weights per 64-bit pointer slot:
	//   low 32 bits:  32 << lane (byte offset into arm64Compress4Table)
	//   high 32 bits: 8          (write-cursor byte advance per non-nil pointer)
	MOVD	$·arm64ScanConsts(SB), R10
	VLD1	(R10), [V28.B16, V29.B16]
	MOVD	$·arm64Compress4Table(SB), R10

	SUBS	$8, R1, R1
	BLT	vec4_check

	PCALIGN	$32
vec8_loop:
	VLD1.P	64(R0), [V0.B16, V1.B16, V2.B16, V3.B16]

	VCMTST	V0.D2, V0.D2, V4.D2
	VCMTST	V1.D2, V1.D2, V5.D2
	VCMTST	V2.D2, V2.D2, V16.D2
	VCMTST	V3.D2, V3.D2, V17.D2

	VAND	V4.B16, V28.B16, V4.B16
	VAND	V5.B16, V29.B16, V5.B16
	VAND	V16.B16, V28.B16, V16.B16
	VAND	V17.B16, V29.B16, V17.B16

	VADD	V4.D2, V5.D2, V4.D2
	VADD	V16.D2, V17.D2, V16.D2
	VADDP	V4.D2, V4.D2, V4.D2
	VADDP	V16.D2, V16.D2, V16.D2

	VMOV	V4.D[0], R6
	VMOV	V16.D[0], R8

	AND	$0x1e0, R6, R7
	AND	$0x1e0, R8, R9
	ADD	R10, R7, R7
	ADD	R10, R9, R9

	VLD1	(R7), [V6.B16, V7.B16]
	VLD1	(R9), [V18.B16, V19.B16]

	VTBL	V6.B16, [V0.B16, V1.B16], V6.B16
	VTBL	V7.B16, [V0.B16, V1.B16], V7.B16
	VTBL	V18.B16, [V2.B16, V3.B16], V18.B16
	VTBL	V19.B16, [V2.B16, V3.B16], V19.B16

	VST1	[V6.B16, V7.B16], (R3)
	ADD	R6>>32, R3, R11
	VST1	[V18.B16, V19.B16], (R11)
	ADD	R8>>32, R11, R3

	SUBS	$8, R1, R1
	BGE	vec8_loop

vec4_check:
	ADD	$8, R1, R1
	CMP	$4, R1
	BLT	tail_check

	VLD1.P	32(R0), [V0.B16, V1.B16]
	VCMTST	V0.D2, V0.D2, V4.D2
	VCMTST	V1.D2, V1.D2, V5.D2
	VAND	V4.B16, V28.B16, V4.B16
	VAND	V5.B16, V29.B16, V5.B16
	VADD	V4.D2, V5.D2, V4.D2
	VADDP	V4.D2, V4.D2, V4.D2
	VMOV	V4.D[0], R6
	AND	$0x1e0, R6, R7
	ADD	R10, R7, R7
	VLD1	(R7), [V6.B16, V7.B16]
	VTBL	V6.B16, [V0.B16, V1.B16], V6.B16
	VTBL	V7.B16, [V0.B16, V1.B16], V7.B16
	VST1	[V6.B16, V7.B16], (R3)
	ADD	R6>>32, R3, R3
	SUB	$4, R1, R1

tail_check:
	CBZ	R1, done

tail_setup:
	MOVD	$8, R5

tail_loop:
	MOVD.P	8(R0), R6
	MOVD	R6, (R3)
	CMP	$0, R6
	CSEL	NE, R5, ZR, R10
	ADD	R10, R3, R3
	SUBS	$1, R1, R1
	BGT	tail_loop

done:
	SUB	R2, R3, R3
	LSR	$3, R3, R3
	MOVW	R3, ret+16(FP)
	RET

empty:
	MOVW	ZR, ret+16(FP)
	RET
