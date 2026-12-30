// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "textflag.h"

// EXPAND_VEC_LARGE expands one 16-byte output vector V_OUT for sc >= 6
// from input V0.B16 and V9.B16 (= V0 >> 1) using 48-byte descriptor cursor R10.
#define EXPAND_VEC_LARGE(V_OUT) \
	VLD1.P	48(R10), [V1.B16, V2.B16, V3.B16]; \
	VTBL	V1.B16, [V0.B16], V4.B16; \
	VTBL	V1.B16, [V9.B16], V1.B16; \
	VCMTST	V4.B16, V2.B16, V4.B16; \
	VCMTST	V1.B16, V2.B16, V1.B16; \
	VBSL	V4.B16, V1.B16, V3.B16; \
	VORR	V3.B16, V3.B16, V_OUT.B16

// EXPAND_24B_CHUNK expands 16 input bytes (V_IN) into 48 output bytes via VST3.P.
#define EXPAND_24B_CHUNK(V_IN) \
	VAND	V_IN.B16, V31.B16, V4.B16; \
	VUSHR	$4, V_IN.B16, V5.B16; \
	VTBL	V4.B16, [V24.B16], V6.B16; \
	VTBL	V4.B16, [V25.B16], V7.B16; \
	VTBL	V5.B16, [V26.B16], V3.B16; \
	VORR	V7.B16, V3.B16, V7.B16; \
	VTBL	V5.B16, [V27.B16], V8.B16; \
	VST3.P	[V6.B16, V7.B16, V8.B16], 48(R11)

// EXPAND_48B_CHUNK expands 16 input nibbles (V_NIB) into 48 output bytes via VST3.P.
#define EXPAND_48B_CHUNK(V_NIB) \
	VTBL	V_NIB.B16, [V24.B16], V6.B16; \
	VTBL	V_NIB.B16, [V25.B16], V7.B16; \
	VTBL	V_NIB.B16, [V26.B16], V8.B16; \
	VST3.P	[V6.B16, V7.B16, V8.B16], 48(R11)

// expandbody<> expands the packed object bitmap at (R2) for sizeClass R3
// (1 <= R3 <= maxPackedSizeClass) into the 1024-bit word mask [V16.B16..V23.B16].
//
// Input:
//   R2:  *gc.ObjMask
//   R3:  sizeClass (1..26)
//   R11: pointer to 144-byte scratch buffer (used by sc=3 and sc=5 VST3.P)
// Output:
//   V16.B16..V23.B16: expanded 128-byte word mask
// Preserves R0, R1, R3, R4, R30 (LR).
// Clobbers R2, R6-R11, V0-V9, V16-V31.
TEXT expandbody<>(SB), NOSPLIT|NOFRAME, $0-0
	CMP	$6, R3
	BHS	expand_large
	CMP	$3, R3
	BEQ	expand_sc3
	CMP	$5, R3
	BEQ	expand_sc5
	CMP	$2, R3
	BEQ	expand_sc2
	CMP	$4, R3
	BEQ	expand_sc4

	// sc=1 (8B, 1x identity): 1024 objects -> 128 bytes.
	VLD1.P	64(R2), [V16.B16, V17.B16, V18.B16, V19.B16]
	VLD1	(R2), [V20.B16, V21.B16, V22.B16, V23.B16]
	RET

expand_sc2:
	// sc=2 (16B, 2x): 512 objects (64B) -> nibble VTBL + VZIP1/VZIP2.
	MOVD	$·arm64SmallTables(SB), R10
	VLD1	(R10), [V28.B16]
	VMOVI	$15, V31.B16
	VLD1	(R2), [V0.B16, V1.B16, V2.B16, V3.B16]
	VAND	V0.B16, V31.B16, V4.B16
	VUSHR	$4, V0.B16, V5.B16
	VTBL	V4.B16, [V28.B16], V4.B16
	VTBL	V5.B16, [V28.B16], V5.B16
	VZIP1	V5.B16, V4.B16, V16.B16
	VZIP2	V5.B16, V4.B16, V17.B16
	VAND	V1.B16, V31.B16, V4.B16
	VUSHR	$4, V1.B16, V5.B16
	VTBL	V4.B16, [V28.B16], V4.B16
	VTBL	V5.B16, [V28.B16], V5.B16
	VZIP1	V5.B16, V4.B16, V18.B16
	VZIP2	V5.B16, V4.B16, V19.B16
	VAND	V2.B16, V31.B16, V4.B16
	VUSHR	$4, V2.B16, V5.B16
	VTBL	V4.B16, [V28.B16], V4.B16
	VTBL	V5.B16, [V28.B16], V5.B16
	VZIP1	V5.B16, V4.B16, V20.B16
	VZIP2	V5.B16, V4.B16, V21.B16
	VAND	V3.B16, V31.B16, V4.B16
	VUSHR	$4, V3.B16, V5.B16
	VTBL	V4.B16, [V28.B16], V4.B16
	VTBL	V5.B16, [V28.B16], V5.B16
	VZIP1	V5.B16, V4.B16, V22.B16
	VZIP2	V5.B16, V4.B16, V23.B16
	RET

expand_sc4:
	// sc=4 (32B, 4x): 256 objects (32B) -> 2-bit crumb VTBL + 2-stage VZIP.
	MOVD	$·arm64SmallTables+16(SB), R10
	VLD1	(R10), [V28.B16]
	VMOVI	$3, V31.B16
	VLD1	(R2), [V0.B16, V1.B16]
	VAND	V0.B16, V31.B16, V4.B16
	VUSHR	$2, V0.B16, V5.B16
	VAND	V5.B16, V31.B16, V5.B16
	VUSHR	$4, V0.B16, V6.B16
	VAND	V6.B16, V31.B16, V6.B16
	VUSHR	$6, V0.B16, V7.B16
	VTBL	V4.B16, [V28.B16], V4.B16
	VTBL	V5.B16, [V28.B16], V5.B16
	VTBL	V6.B16, [V28.B16], V6.B16
	VTBL	V7.B16, [V28.B16], V7.B16
	VZIP1	V5.B16, V4.B16, V2.B16
	VZIP2	V5.B16, V4.B16, V3.B16
	VZIP1	V7.B16, V6.B16, V4.B16
	VZIP2	V7.B16, V6.B16, V5.B16
	VZIP1	V4.H8, V2.H8, V16.H8
	VZIP2	V4.H8, V2.H8, V17.H8
	VZIP1	V5.H8, V3.H8, V18.H8
	VZIP2	V5.H8, V3.H8, V19.H8
	VAND	V1.B16, V31.B16, V4.B16
	VUSHR	$2, V1.B16, V5.B16
	VAND	V5.B16, V31.B16, V5.B16
	VUSHR	$4, V1.B16, V6.B16
	VAND	V6.B16, V31.B16, V6.B16
	VUSHR	$6, V1.B16, V7.B16
	VTBL	V4.B16, [V28.B16], V4.B16
	VTBL	V5.B16, [V28.B16], V5.B16
	VTBL	V6.B16, [V28.B16], V6.B16
	VTBL	V7.B16, [V28.B16], V7.B16
	VZIP1	V5.B16, V4.B16, V2.B16
	VZIP2	V5.B16, V4.B16, V3.B16
	VZIP1	V7.B16, V6.B16, V4.B16
	VZIP2	V7.B16, V6.B16, V5.B16
	VZIP1	V4.H8, V2.H8, V20.H8
	VZIP2	V4.H8, V2.H8, V21.H8
	VZIP1	V5.H8, V3.H8, V22.H8
	VZIP2	V5.H8, V3.H8, V23.H8
	RET

expand_sc3:
	// sc=3 (24B, 3x): 341 objects -> mask bits [0..340], expand 16B -> 48B via VST3.P.
	MOVD	$·arm64SmallTables+32(SB), R10
	VLD1.P	64(R10), [V24.B16, V25.B16, V26.B16, V27.B16]
	VLD1	(R10), [V28.B16]
	VMOVI	$15, V31.B16
	VLD1	(R2), [V0.B16, V1.B16, V2.B16]
	VAND	V2.B16, V28.B16, V2.B16
	MOVD	R11, R9
	EXPAND_24B_CHUNK(V0)
	EXPAND_24B_CHUNK(V1)
	EXPAND_24B_CHUNK(V2)
	VLD1.P	64(R9), [V16.B16, V17.B16, V18.B16, V19.B16]
	VLD1	(R9), [V20.B16, V21.B16, V22.B16, V23.B16]
	RET

expand_sc5:
	// sc=5 (48B, 6x): 170 objects -> mask bits [0..169], expand 16 nibbles -> 48B via VST3.P.
	MOVD	$·arm64SmallTables+112(SB), R10
	VLD1	(R10), [V24.B16, V25.B16, V26.B16, V27.B16]
	VMOVI	$15, V31.B16
	VLD1	(R2), [V0.B16, V1.B16]
	VAND	V1.B16, V27.B16, V1.B16
	VAND	V0.B16, V31.B16, V4.B16
	VUSHR	$4, V0.B16, V5.B16
	VZIP1	V5.B16, V4.B16, V2.B16
	VZIP2	V5.B16, V4.B16, V3.B16
	VAND	V1.B16, V31.B16, V4.B16
	VUSHR	$4, V1.B16, V5.B16
	VZIP1	V5.B16, V4.B16, V4.B16
	MOVD	R11, R9
	EXPAND_48B_CHUNK(V2)
	EXPAND_48B_CHUNK(V3)
	EXPAND_48B_CHUNK(V4)
	VLD1.P	64(R9), [V16.B16, V17.B16, V18.B16, V19.B16]
	VLD1	(R9), [V20.B16, V21.B16, V22.B16, V23.B16]
	RET

expand_large:
	// sc=6..26 (64B..512B, 8x..64x, <= 128 objects): object mask fits in V0.B16.
	// Derive V9 = V0 >> 1 (128-bit right shift) and expand via 48B descriptors.
	VLD1	(R2), [V0.B16]
	SUB	$6, R3, R6
	MOVD	$400, R7
	MUL	R7, R6, R6
	MOVD	$·arm64LargeTables(SB), R10
	ADD	R6, R10, R10
	VLD1.P	16(R10), [V8.B16]
	VAND	V0.B16, V8.B16, V0.B16
	VUSHR	$1, V0.B16, V9.B16
	VEXT	$1, V0.B16, V0.B16, V8.B16
	VSLI	$7, V8.B16, V9.B16
	EXPAND_VEC_LARGE(V16)
	EXPAND_VEC_LARGE(V17)
	EXPAND_VEC_LARGE(V18)
	EXPAND_VEC_LARGE(V19)
	EXPAND_VEC_LARGE(V20)
	EXPAND_VEC_LARGE(V21)
	EXPAND_VEC_LARGE(V22)
	EXPAND_VEC_LARGE(V23)
	RET

// Test-only entrypoint.
// func expandARM64(sizeClass int, packed *gc.ObjMask, unpacked *gc.PtrMask)
TEXT ·expandARM64(SB), NOSPLIT, $160-24
	MOVD	sizeClass+0(FP), R3
	MOVD	packed+8(FP), R2
	MOVD	unpacked+16(FP), R4
	ADD	$16, RSP, R11

	BL	expandbody<>(SB)

	VST1.P	[V16.B16, V17.B16, V18.B16, V19.B16], 64(R4)
	VST1	[V20.B16, V21.B16, V22.B16, V23.B16], (R4)
	RET

// func scanSpanPackedARM64(mem unsafe.Pointer, bufp *uintptr, objMarks *gc.ObjMask, sizeClass uintptr, ptrMask *gc.PtrMask) int32
TEXT ·scanSpanPackedARM64(SB), NOSPLIT, $160-44
	MOVD	objMarks+16(FP), R2
	MOVD	sizeClass+24(FP), R3

	// Fast O(1) exit for empty spans across all size classes.
	CMP	$6, R3
	BLO	check_med
	LDP	(R2), (R6, R7)
	ORR	R6, R7, R6
	CBZ	R6, empty_span
	B	do_expand

check_med:
	CMP	$4, R3
	BLO	check_small
	LDP	(R2), (R6, R7)
	LDP	16(R2), (R8, R9)
	ORR	R6, R7, R6
	ORR	R8, R9, R8
	ORR	R6, R8, R6
	CBZ	R6, empty_span
	B	do_expand

check_small:
	CMP	$3, R3
	BNE	check_sc12
	LDP	(R2), (R6, R7)
	LDP	16(R2), (R8, R9)
	LDP	32(R2), (R10, R11)
	AND	$0x1fffff, R11, R11 // 341 objects: mask bits 320..340 (21 bits)
	ORR	R6, R7, R6
	ORR	R8, R9, R8
	ORR	R10, R11, R10
	ORR	R6, R8, R6
	ORR	R6, R10, R6
	CBZ	R6, empty_span
	B	do_expand

check_sc12:
	CMP	$2, R3
	BNE	check_sc1
	VLD1	(R2), [V0.B16, V1.B16, V2.B16, V3.B16]
	VORR	V0.B16, V1.B16, V0.B16
	VORR	V2.B16, V3.B16, V2.B16
	VORR	V0.B16, V2.B16, V0.B16
	VMOV	V0.D[0], R6
	VMOV	V0.D[1], R7
	ORR	R6, R7, R6
	CBZ	R6, empty_span
	B	do_expand

check_sc1:
	MOVD	R2, R10
	VLD1.P	64(R10), [V0.B16, V1.B16, V2.B16, V3.B16]
	VLD1	(R10), [V4.B16, V5.B16, V6.B16, V7.B16]
	VORR	V0.B16, V1.B16, V0.B16
	VORR	V2.B16, V3.B16, V2.B16
	VORR	V4.B16, V5.B16, V4.B16
	VORR	V6.B16, V7.B16, V6.B16
	VORR	V0.B16, V2.B16, V0.B16
	VORR	V4.B16, V6.B16, V4.B16
	VORR	V0.B16, V4.B16, V0.B16
	VMOV	V0.D[0], R6
	VMOV	V0.D[1], R7
	ORR	R6, R7, R6
	CBZ	R6, empty_span

do_expand:
	MOVD	mem+0(FP), R0
	MOVD	bufp+8(FP), R1
	MOVD	ptrMask+32(FP), R4
	ADD	$16, RSP, R11

	BL	expandbody<>(SB)

	// Intersect expanded object mask [V16..V23] with ptrMask [V24..V27].
	VLD1.P	64(R4), [V24.B16, V25.B16, V26.B16, V27.B16]
	VAND	V16.B16, V24.B16, V16.B16
	VAND	V17.B16, V25.B16, V17.B16
	VAND	V18.B16, V26.B16, V18.B16
	VAND	V19.B16, V27.B16, V19.B16

	VLD1	(R4), [V24.B16, V25.B16, V26.B16, V27.B16]
	VAND	V20.B16, V24.B16, V20.B16
	VAND	V21.B16, V25.B16, V21.B16
	VAND	V22.B16, V26.B16, V22.B16
	VAND	V23.B16, V27.B16, V23.B16

	// Count total active pointer bits across the 1024-bit scanMask to
	// fast-exit empty pages and pick sparse gather vs dense NEON VTBL compress
	// with a single page-level branch (zero per-chunk mispredictions).
	VCNT	V16.B16, V0.B16
	VCNT	V17.B16, V1.B16
	VCNT	V18.B16, V2.B16
	VCNT	V19.B16, V3.B16
	VCNT	V20.B16, V4.B16
	VCNT	V21.B16, V5.B16
	VCNT	V22.B16, V6.B16
	VCNT	V23.B16, V7.B16
	VADD	V0.B16, V1.B16, V0.B16
	VADD	V2.B16, V3.B16, V2.B16
	VADD	V4.B16, V5.B16, V4.B16
	VADD	V6.B16, V7.B16, V6.B16
	VADD	V0.B16, V2.B16, V0.B16
	VADD	V4.B16, V6.B16, V4.B16
	VADD	V0.B16, V4.B16, V0.B16
	VUADDLV	V0.B16, V0
	VMOV	V0.H[0], R6
	CBZ	R6, empty_span

	// Spill 128-byte scanMask to 16(RSP)..143(RSP).
	ADD	$16, RSP, R4
	ADD	$80, RSP, R11
	VST1	[V16.B16, V17.B16, V18.B16, V19.B16], (R4)
	VST1	[V20.B16, V21.B16, V22.B16, V23.B16], (R11)

	// Route sparse pages to 4-way scalar bit extraction and dense pages to
	// 32B NEON VTBL compaction. Tiny objects (sc=1..3, 8B..24B) scatter live
	// pointers more thinly across 32B frames, so scalar extraction wins up to
	// 320 pointers/page (~5/chunk); larger objects (sc>=4, >=32B) cluster
	// pointers within whole frames, crossing over at 80 pointers/page.
	CMP	$80, R6
	BLO	sparse_init
	CMP	$4, R3
	BHS	dense_init
	CMP	$320, R6
	BLO	sparse_init

dense_init:
	ADD	$144, RSP, R3       // R3 = end of 16 uint64 scanMask words
	MOVD	R1, R2              // R2 = write cursor in bufp
	MOVD	$0x4332322132212110, R9 // 4-bit popcount LUT for nibble masks 0..15
	MOVD	$0x1111111111111111, R20
	VMOVI	$0, V30.B16         // V30 = lazy nil-encountered accumulator
	MOVD	$·arm64Compress4Table(SB), R10

	// Align hot loop to avoid sensitivity to code placement.
	PCALIGN	$32
chunk_loop:
	MOVD.P	8(R4), R5
	CBZ	R5, next_chunk
	PRFM	256(R0), PLDL1KEEP

	// 5-instruction SWAR active-nibble mask: bit 4*k = 1 iff 32B frame k != 0.
	LSR	$2, R5, R6
	ORR	R5, R6, R6
	LSR	$1, R6, R7
	ORR	R6, R7, R6
	AND	R20, R6, R6

pair_frame_loop:
	SUB	$1, R6, R11
	ANDS	R11, R6, R11
	BEQ	tail_frame

	RBIT	R6, R7
	CLZ	R7, R7
	RBIT	R11, R8
	CLZ	R8, R8
	SUB	$1, R11, R6
	AND	R11, R6, R6

	ADD	R7<<3, R0, R14
	ADD	R8<<3, R0, R15
	VLD1	(R14), [V0.B16, V1.B16]
	VLD1	(R15), [V2.B16, V3.B16]

	LSR	R7, R5, R12
	LSR	R8, R5, R13
	AND	$0xf, R12, R12
	AND	$0xf, R13, R13

	ADD	R12<<5, R10, R16
	ADD	R13<<5, R10, R17
	VLD1	(R16), [V4.B16, V5.B16]
	VLD1	(R17), [V6.B16, V7.B16]

	VTBL	V4.B16, [V0.B16, V1.B16], V4.B16
	VTBL	V5.B16, [V0.B16, V1.B16], V5.B16
	VTBL	V6.B16, [V2.B16, V3.B16], V6.B16
	VTBL	V7.B16, [V2.B16, V3.B16], V7.B16

	VCMEQ	$0, V4.D2, V16.D2
	VCMEQ	$0, V5.D2, V17.D2
	VCMEQ	$0, V6.D2, V18.D2
	VCMEQ	$0, V7.D2, V19.D2
	VORR	V16.B16, V17.B16, V16.B16
	VORR	V18.B16, V19.B16, V18.B16
	VORR	V16.B16, V30.B16, V30.B16
	VORR	V18.B16, V30.B16, V30.B16

	LSL	$2, R12, R12
	LSL	$2, R13, R13
	LSR	R12, R9, R12
	LSR	R13, R9, R13
	AND	$7, R12, R12
	AND	$7, R13, R13

	// Note: R18 is reserved as the platform register on darwin/windows.
	VST1	[V4.B16, V5.B16], (R2)
	ADD	R12<<3, R2, R19
	VST1	[V6.B16, V7.B16], (R19)
	ADD	R12, R13, R12
	ADD	R12<<3, R2, R2

	CBNZ	R6, pair_frame_loop
	B	next_chunk

tail_frame:
	RBIT	R6, R7
	CLZ	R7, R7
	ADD	R7<<3, R0, R14
	VLD1	(R14), [V0.B16, V1.B16]
	LSR	R7, R5, R12
	AND	$0xf, R12, R12
	ADD	R12<<5, R10, R16
	VLD1	(R16), [V4.B16, V5.B16]
	VTBL	V4.B16, [V0.B16, V1.B16], V4.B16
	VTBL	V5.B16, [V0.B16, V1.B16], V5.B16
	VCMEQ	$0, V4.D2, V16.D2
	VCMEQ	$0, V5.D2, V17.D2
	VORR	V16.B16, V17.B16, V16.B16
	VORR	V16.B16, V30.B16, V30.B16
	LSL	$2, R12, R12
	LSR	R12, R9, R12
	AND	$7, R12, R12
	VST1	[V4.B16, V5.B16], (R2)
	ADD	R12<<3, R2, R2

next_chunk:
	ADD	$512, R0, R0
	CMP	R3, R4
	BLO	chunk_loop

	SUB	R1, R2, R2
	LSR	$3, R2, R2
	VMOV	V30.D[0], R6
	VMOV	V30.D[1], R7
	ORR	R6, R7, R6
	CBNZ	R6, has_nil
	MOVW	R2, count+40(FP)
	RET

sparse_init:
	ADD	$144, RSP, R3
	MOVD	R1, R2
	MOVD	$8, R5

	PCALIGN	$32
sparse_chunk_loop:
	MOVD.P	8(R4), R6
	CBZ	R6, sparse_next_chunk
	PRFM	256(R0), PLDL1KEEP

sparse_quad_loop:
	SUB	$1, R6, R11
	AND	R11, R6, R11
	SUB	$1, R11, R12
	AND	R12, R11, R12
	SUB	$1, R12, R13
	ANDS	R13, R12, R13
	BEQ	sparse_tail_bits

	RBIT	R6, R7
	CLZ	R7, R7
	RBIT	R11, R8
	CLZ	R8, R8
	RBIT	R12, R9
	CLZ	R9, R9
	RBIT	R13, R10
	CLZ	R10, R10

	SUB	$1, R13, R6
	AND	R13, R6, R6

	MOVD	(R0)(R7<<3), R12
	MOVD	(R0)(R8<<3), R13
	MOVD	(R0)(R9<<3), R14
	MOVD	(R0)(R10<<3), R15

	// Skip R18 (platform register).
	CMP	$0, R12
	CSET	NE, R16
	CMP	$0, R13
	CSET	NE, R17
	CMP	$0, R14
	CSET	NE, R19
	CMP	$0, R15
	CSET	NE, R20

	ADD	R16, R17, R17
	ADD	R17, R19, R19
	ADD	R19, R20, R20

	MOVD	R12, (R2)
	MOVD	R13, (R2)(R16<<3)
	MOVD	R14, (R2)(R17<<3)
	MOVD	R15, (R2)(R19<<3)
	ADD	R20<<3, R2, R2

	CBNZ	R6, sparse_quad_loop
	B	sparse_next_chunk

sparse_tail_bits:
	RBIT	R6, R7
	CLZ	R7, R7
	SUB	$1, R6, R11
	ANDS	R11, R6, R6
	MOVD	(R0)(R7<<3), R12
	MOVD	R12, (R2)
	CMP	$0, R12
	CSEL	NE, R5, ZR, R16
	ADD	R16, R2, R2
	CBNZ	R6, sparse_tail_bits

sparse_next_chunk:
	ADD	$512, R0, R0
	CMP	R3, R4
	BLO	sparse_chunk_loop

	SUB	R1, R2, R2
	LSR	$3, R2, R2
	MOVW	R2, count+40(FP)
	RET

has_nil:
	NEG	R2, R2
	MOVW	R2, count+40(FP)
	RET

empty_span:
	MOVW	ZR, count+40(FP)
	RET
