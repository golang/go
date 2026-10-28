// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package wasm

import (
	"bytes"
	"cmd/internal/obj"
	"testing"
)

// TestWriteOpcode checks opcodes from each encoding range, including all
// reference and stack-switching opcodes. Vector instructions are the 0xFD
// prefix followed by a ULEB128-encoded opcode index, so the cases below
// bracket both points where that index grows a byte: 0x07F to 0x080 and
// 0x0FF to 0x100.
func TestWriteOpcode(t *testing.T) {
	tests := []struct {
		as   obj.As
		want []byte
	}{
		{AUnreachable, []byte{0x00}},
		{AEnd, []byte{0x0B}},
		{ADrop, []byte{0x1A}},
		{ALocalGet, []byte{0x20}},
		{ATableGet, []byte{0x25}},
		{ATableSet, []byte{0x26}}, // last before the gap at 0x27
		{AI32Load, []byte{0x28}},
		{ARefNull, []byte{0xD0}},
		{ARefIsNull, []byte{0xD1}},
		{ARefFunc, []byte{0xD2}},
		// AContBind, AResumeThrow, AResumeThrowRef, and ASwitch are not
		// implemented in assemble; their rows here only pin the opcode
		// numbers (and the AContNew..ASwitch enum order in a.out.go).
		{AContNew, []byte{0xE0}},
		{AContBind, []byte{0xE1}},
		{ASuspend, []byte{0xE2}},
		{AResume, []byte{0xE3}},
		{AResumeThrow, []byte{0xE4}},
		{AResumeThrowRef, []byte{0xE5}},
		{ASwitch, []byte{0xE6}},
		{AI32TruncSatF32S, []byte{0xFC, 0x00}},
		// TableGrow and TableSize also check the order of the 0xFC
		// instructions in a.out.go, which writeOpcode relies on.
		{ATableGrow, []byte{0xFC, 0x0F}},
		{ATableSize, []byte{0xFC, 0x10}},

		{AV128Load, []byte{0xFD, 0x00}},                            // index 0x000
		{AI32x4ExtaddPairwiseI16x8U, []byte{0xFD, 0x7F}},           // index 0x07F
		{AI16x8Abs, []byte{0xFD, 0x80, 0x01}},                      // index 0x080
		{AF64x2ConvertLowI32x4U, []byte{0xFD, 0xFF, 0x01}},         // index 0x0FF
		{AI8x16RelaxedSwizzle, []byte{0xFD, 0x80, 0x02}},           // index 0x100
		{AI32x4RelaxedDotI8x16I7x16AddS, []byte{0xFD, 0x93, 0x02}}, // index 0x113
	}
	var buf bytes.Buffer
	for _, test := range tests {
		buf.Reset()
		writeOpcode(&buf, test.as)
		if got := buf.Bytes(); !bytes.Equal(got, test.want) {
			t.Errorf("writeOpcode(%v) = % x, want % x", test.as, got, test.want)
		}
	}
}

// TestAssembleTableAndRef checks the encodings that assemble writes for
// table, reference, and stack-switching instructions.
func TestAssembleTableAndRef(t *testing.T) {
	tests := []struct {
		name string
		prog obj.Prog
		want []byte
	}{
		{"TableGet", obj.Prog{As: ATableGet, From: constAddr(1)}, []byte{0x25, 0x01}},
		{"TableSet", obj.Prog{As: ATableSet, From: constAddr(1)}, []byte{0x26, 0x01}},
		{"TableGrow", obj.Prog{As: ATableGrow, From: constAddr(1)}, []byte{0xFC, 0x0F, 0x01}},
		{"TableSize", obj.Prog{As: ATableSize, From: constAddr(1)}, []byte{0xFC, 0x10, 0x01}},
		{"RefNull", obj.Prog{As: ARefNull}, []byte{0xD0, ContinuationTypeIndex}},
		{"RefIsNull", obj.Prog{As: ARefIsNull}, []byte{0xD1}},
		{"ContNew", obj.Prog{As: AContNew}, []byte{0xE0, ContinuationTypeIndex}},
		{"Suspend", obj.Prog{As: ASuspend}, []byte{0xE2, 0x00}},
		// Continuation type, then 1 handler: on-label clause (0x00), tag 0, label 0.
		{"Resume", obj.Prog{As: AResume}, []byte{0xE3, ContinuationTypeIndex, 0x01, 0x00, 0x00, 0x00}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := assembleOne(t, &tt.prog); !bytes.Equal(got, tt.want) {
				t.Errorf("got % x, want % x", got, tt.want)
			}
		})
	}
}

// TestAssembleSuspendUpdatesLocalSP verifies that ASuspend refreshes the
// function's cached local SP from global SP when hasLocalSP is true.
func TestAssembleSuspendUpdatesLocalSP(t *testing.T) {
	ctxt := obj.Linknew(&Linkwasm)
	ctxt.DiagFunc = t.Errorf
	s := &obj.LSym{Name: "test.f"} // Standard Go function with a local SP cache.
	s.NewFuncInfo()
	s.Func().Text = &obj.Prog{Ctxt: ctxt, As: ASuspend}
	assemble(ctxt, s, nil)

	want := []byte{
		0x01, 0x01, 0x7F, // 1 local declaration: 1 x i32 (SP cache)
		0x23, 0x00, 0x21, 0x01, // global.get 0; local.set 1
		0xE2, 0x00, // suspend 0 ($yield)
		0x23, 0x00, 0x21, 0x01, // global.get 0; local.set 1
		0x0B, // end
	}
	if !bytes.Equal(s.P, want) {
		t.Errorf("got % x, want % x", s.P, want)
	}
}

// newTestFunc returns a minimal Wasm function symbol ("runtime.notInitialized").
// runtime.notInitialized is special-cased in assemble's switch on s.Name:
// empty varDecls (zero locals), the assembly register map, and no local-SP
// prologue, so tests can inspect raw instruction encodings.
func newTestFunc() (*obj.Link, *obj.LSym) {
	ctxt := obj.Linknew(&Linkwasm)
	s := &obj.LSym{Name: "runtime.notInitialized"}
	s.NewFuncInfo()
	return ctxt, s
}

// assembleOne assembles a single instruction p and returns the encoded
// instruction bytes (stripped of the 0x00 local count and trailing 0x0B end).
func assembleOne(t *testing.T, p *obj.Prog) []byte {
	t.Helper()
	ctxt, s := newTestFunc()
	ctxt.DiagFunc = t.Errorf
	p.Ctxt = ctxt
	s.Func().Text = p
	assemble(ctxt, s, nil)
	if len(s.P) < 2 || s.P[0] != 0x00 || s.P[len(s.P)-1] != 0x0B {
		t.Fatalf("unexpected function framing: % x", s.P)
	}
	return s.P[1 : len(s.P)-1]
}
