// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// This input extends auto-generated arm64sveenc.s test suite
// with manually added tests.

#include "../../../../../runtime/textflag.h"

TEXT asmtest(SB),DUPOK|NOSPLIT,$-8
	// Byte-scaled SP-relative operands are materialized through REGTMP:
	//	ZSTR Z0, 40(RSP) -> MOVD $40(RSP), R27; ZSTR Z0, (VL*0)(R27)
	// Only the first encoding on a line is checked.
	ZSTR Z0, 40(RSP)                   // fba30091
	ZSTR Z0, (VL*0)(R27)               // 604380e5
	ZLDR 40(RSP), Z2                   // fba30091
	ZLDR (VL*0)(R27), Z2               // 62438085
	PSTR P1, 16(RSP)                   // fb430091
	PSTR P1, (VL*0)(R27)               // 610380e5
	PLDR -8(RSP), P0                   // fb2300d1
	PLDR (VL*0)(R27), P0               // 60038085
	// 8-bit narrowing shifts of two .H registers: imm3 holds 8 - shift. The
	// generated suite skips these because binutils 2.45 does not know them.
	ZSQRSHRN $6, [Z2.H-Z3.H], Z10.B    // 4a28aa45
	ZSQRSHRUN $6, [Z2.H-Z3.H], Z10.B   // 4a08aa45
	ZUQRSHRN $6, [Z2.H-Z3.H], Z10.B    // 4a38aa45
	ZSQRSHRN $1, [Z2.H-Z3.H], Z10.B    // 4a28af45
	ZSQRSHRN $8, [Z2.H-Z3.H], Z10.B    // 4a28a845
	// Immediates with the optional LSL #8, which the generated suite does not
	// use: the shift is encoded in bit 13.
	ZADD $1536, Z7.H, Z7.H             // c7e06025
	ZSUB $1536, Z7.D, Z7.D             // c7e0e125
	ZUQADD $65280, Z7.S, Z7.S          // e7ffa525
	ZCPY $1536, P5.M, Z6.H             // c6605505
	ZCPY $-32768, P5.Z, Z6.H           // 06305505
	ZDUP $-768, Z11.S                  // abffb825
	// Right shifts by the element size: tsize:imm3 holds 2*esize - shift.
	ZASR $64, Z7.D, Z23.D              // f790a004
	ZASR $8, Z23.B, P1.M, Z23.B        // 17850004
	ZLSR $8, Z7.B, Z23.B               // f7942804
	ZLSR $16, Z23.H, P1.M, Z23.H       // 17860104
	ZUSRA $64, Z7.D, Z23.D             // f7e48045
	ZSHRNB $16, Z7.S, Z23.H            // f7103045
	// SPLICE's predicate is P0-P7.
	ZSPLICE Z15.B, Z0.B, P7, Z0.B      // e09d2c05
	RET
