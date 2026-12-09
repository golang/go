// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package wasm

import (
	"bytes"
	"cmd/internal/obj"
	"cmd/internal/objabi"
	"fmt"
	"internal/buildcfg"
	"slices"
	"strings"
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
		{AThrow, []byte{0x08}},
		{AEnd, []byte{0x0B}},
		{ADrop, []byte{0x1A}},
		{ATryTable, []byte{0x1F}},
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
	setStackSwitch(t, true)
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
		// Continuation type, then 1 handler: on-label clause (0x00), $yield, label 0.
		{"Resume", obj.Prog{As: AResume}, []byte{0xE3, ContinuationTypeIndex, 0x01, 0x00, YieldTagIndex, 0x00}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := assembleOne(t, &tt.prog); !bytes.Equal(got, tt.want) {
				t.Errorf("got % x, want % x", got, tt.want)
			}
		})
	}
}

// TestAssembleTagOperands checks the tag operands of Throw, TryTable, and
// Suspend, and the diagnostics for bad operands, missing GOWASM=stackswitch,
// and unsupported stack-switching instructions.
func TestAssembleTagOperands(t *testing.T) {
	setStackSwitch(t, true)
	tests := []struct {
		name string
		prog obj.Prog
		want []byte
	}{
		{"Throw $exit", obj.Prog{As: AThrow, From: constAddr(ExitTagIndex)}, []byte{0x08, ExitTagIndex}},
		{"TryTable $exit", obj.Prog{As: ATryTable, From: constAddr(ExitTagIndex)}, []byte{0x1F, 0x40, 0x01, 0x00, ExitTagIndex, 0x00}},
		{"Suspend $yield", obj.Prog{As: ASuspend, From: constAddr(YieldTagIndex)}, []byte{0xE2, YieldTagIndex}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := assembleOne(t, &tt.prog); !bytes.Equal(got, tt.want) {
				t.Errorf("got % x, want % x", got, tt.want)
			}
		})
	}

	bad := []struct {
		name string
		prog obj.Prog
		diag string
	}{
		{"Throw", obj.Prog{As: AThrow}, "missing tag operand"},
		{"TryTable", obj.Prog{As: ATryTable}, "missing tag operand"},
		{"Suspend", obj.Prog{As: ASuspend}, "missing tag operand"},
		{"Throw extra To", obj.Prog{As: AThrow, From: constAddr(ExitTagIndex), To: constAddr(0)}, "unexpected extra operand"},
		{"TryTable extra To", obj.Prog{As: ATryTable, From: constAddr(ExitTagIndex), To: constAddr(0)}, "unexpected extra operand"},
		{"Suspend extra To", obj.Prog{As: ASuspend, From: constAddr(YieldTagIndex), To: constAddr(0)}, "unexpected extra operand"},
		{"Throw R0", obj.Prog{As: AThrow, From: regAddr(REG_R0)}, "tag operand must be a constant"},
		{"Throw $2", obj.Prog{As: AThrow, From: constAddr(NumTags)}, "bad tag 2"},
		{"Suspend $-1", obj.Prog{As: ASuspend, From: constAddr(-1)}, "bad tag -1"},
		{"Throw $yield", obj.Prog{As: AThrow, From: constAddr(YieldTagIndex)}, "bad tag 0 (want 1)"},
		{"TryTable $yield", obj.Prog{As: ATryTable, From: constAddr(YieldTagIndex)}, "bad tag 0 (want 1)"},
		{"Suspend $exit", obj.Prog{As: ASuspend, From: constAddr(ExitTagIndex)}, "bad tag 1 (want 0)"},
		{"ContBind", obj.Prog{As: AContBind}, "unsupported instruction"},
		{"ResumeThrow", obj.Prog{As: AResumeThrow}, "unsupported instruction"},
		{"ResumeThrowRef", obj.Prog{As: AResumeThrowRef}, "unsupported instruction"},
		{"Switch", obj.Prog{As: ASwitch}, "unsupported instruction"},
	}
	for _, tt := range bad {
		t.Run(tt.name, func(t *testing.T) {
			diags := assembleOneDiag(t, &tt.prog)
			if len(diags) != 1 || !strings.Contains(diags[0], tt.diag) {
				t.Errorf("diagnostics = %q, want one containing %q", diags, tt.diag)
			}
		})
	}

	t.Run("TryTable with local SP", func(t *testing.T) {
		ctxt := obj.Linknew(&Linkwasm)
		var diags []string
		ctxt.DiagFunc = func(format string, args ...any) {
			diags = append(diags, fmt.Sprintf(format, args...))
		}
		s := &obj.LSym{Name: "test.f"} // Standard Go function with a local SP cache.
		s.NewFuncInfo()
		s.Func().Text = &obj.Prog{Ctxt: ctxt, As: ATryTable, From: constAddr(ExitTagIndex)}
		assemble(ctxt, s, nil)
		if len(diags) != 1 || !strings.Contains(diags[0], "TryTable cannot be used in a function with a local SP") {
			t.Errorf("diagnostics = %q, want one about local SP", diags)
		}
	})

	t.Run("without GOWASM=stackswitch", func(t *testing.T) {
		setStackSwitch(t, false)
		gated := []obj.Prog{
			{As: ARefNull},
			{As: AContNew},
			{As: AResume},
			{As: ASuspend, From: constAddr(YieldTagIndex)},
			{As: AThrow, From: constAddr(ExitTagIndex)},
			{As: ATryTable, From: constAddr(ExitTagIndex)},
		}
		for _, prog := range gated {
			p := prog
			diags := assembleOneDiag(t, &p)
			if len(diags) != 1 || !strings.Contains(diags[0], "requires GOWASM=stackswitch") {
				t.Errorf("%v: diagnostics = %q, want one about GOWASM=stackswitch", prog.As, diags)
			}
		}
	})
}

// TestPreprocessTryTable checks that preprocess counts a TryTable as a
// block when it resolves branch labels, requires it to be directly inside a
// Block with no parameters or results, and rejects CALL inside it without
// panicking.
func TestPreprocessTryTable(t *testing.T) {
	setStackSwitch(t, true)

	// Block; TryTable; Br <Block>; End; End: the Br leaves the TryTable
	// and the Block, so its depth is 1.
	block := &obj.Prog{As: ABlock}
	br := &obj.Prog{As: ABr, To: obj.Addr{Type: obj.TYPE_BRANCH, Val: block}}
	_, diags := preprocessTest(t, block,
		&obj.Prog{As: ATryTable, From: constAddr(ExitTagIndex)},
		br,
		&obj.Prog{As: AEnd},
		&obj.Prog{As: AEnd})
	if len(*diags) > 0 {
		t.Fatalf("unexpected diagnostics: %v", *diags)
	}
	if br.To.Type != obj.TYPE_CONST || br.To.Offset != 1 {
		t.Errorf("Br to the Block has depth %v, want 1", br.To.Offset)
	}

	bad := []struct {
		name  string
		progs []*obj.Prog
		diag  string
	}{
		{
			"top level",
			[]*obj.Prog{
				{As: ATryTable, From: constAddr(ExitTagIndex)},
				{As: AEnd},
			},
			"TryTable must be directly inside a Block with no parameters or results",
		},
		{
			"Loop parent",
			[]*obj.Prog{
				{As: ALoop},
				{As: ATryTable, From: constAddr(ExitTagIndex)},
				{As: AEnd},
				{As: AEnd},
			},
			"TryTable must be directly inside a Block with no parameters or results",
		},
		{
			"Block Loop parent",
			[]*obj.Prog{
				{As: ABlock},
				{As: ALoop},
				{As: ATryTable, From: constAddr(ExitTagIndex)},
				{As: AEnd},
				{As: AEnd},
				{As: AEnd},
			},
			"TryTable must be directly inside a Block with no parameters or results",
		},
		{
			"If parent",
			[]*obj.Prog{
				{As: AIf},
				{As: ATryTable, From: constAddr(ExitTagIndex)},
				{As: AEnd},
				{As: AEnd},
			},
			"TryTable must be directly inside a Block with no parameters or results",
		},
		{
			"nested TryTable",
			[]*obj.Prog{
				{As: ABlock},
				{As: ATryTable, From: constAddr(ExitTagIndex)},
				{As: ATryTable, From: constAddr(ExitTagIndex)},
				{As: AEnd},
				{As: AEnd},
				{As: AEnd},
			},
			"TryTable must be directly inside a Block with no parameters or results",
		},
		{
			"Block with result parent",
			[]*obj.Prog{
				{As: ABlock, From: constAddr(1)},
				{As: ATryTable, From: constAddr(ExitTagIndex)},
				{As: AEnd},
				{As: AEnd},
			},
			"TryTable must be directly inside a Block with no parameters or results",
		},
		{
			"CALL inside TryTable",
			[]*obj.Prog{
				{As: ABlock},
				{As: ATryTable, From: constAddr(ExitTagIndex)},
				{As: obj.ACALL, To: obj.Addr{Type: obj.TYPE_MEM, Name: obj.NAME_EXTERN, Sym: &obj.LSym{Name: "test.g"}}},
				{As: AEnd},
				{As: AEnd},
			},
			"CALL cannot be used inside TryTable",
		},
	}
	for _, tt := range bad {
		t.Run(tt.name, func(t *testing.T) {
			_, diags := preprocessTest(t, tt.progs...)
			if len(*diags) != 1 || !strings.Contains((*diags)[0], tt.diag) {
				t.Errorf("diagnostics = %q, want one containing %q", *diags, tt.diag)
			}
		})
	}
}

// preprocessTest runs preprocess on a zero-frame NOSPLIT function containing
// progs followed by RET, and returns the link context and reported diagnostics.
func preprocessTest(t *testing.T, progs ...*obj.Prog) (*obj.Link, *[]string) {
	t.Helper()
	return preprocessTestArch(t, &Linkwasm, progs...)
}

// preprocessTestArch is like preprocessTest, for arch.
func preprocessTestArch(t *testing.T, arch *obj.LinkArch, progs ...*obj.Prog) (*obj.Link, *[]string) {
	t.Helper()
	return preprocessProgsArch(t, arch, append(progs, &obj.Prog{As: obj.ARET})...)
}

// preprocessProgs runs preprocess on a zero-frame NOSPLIT function containing
// just progs, and returns the link context and reported diagnostics.
func preprocessProgs(t *testing.T, progs ...*obj.Prog) (*obj.Link, *[]string) {
	t.Helper()
	return preprocessProgsArch(t, &Linkwasm, progs...)
}

// preprocessProgsArch is like preprocessProgs, for arch.
func preprocessProgsArch(t *testing.T, arch *obj.LinkArch, progs ...*obj.Prog) (*obj.Link, *[]string) {
	t.Helper()
	ctxt := obj.Linknew(arch)
	diags := new([]string)
	ctxt.DiagFunc = func(format string, args ...any) {
		*diags = append(*diags, fmt.Sprintf(format, args...))
	}
	s := ctxt.Lookup("test.f")
	s.NewFuncInfo()
	s.Set(obj.AttrNoSplit, true)
	text := &obj.Prog{Ctxt: ctxt, As: obj.ATEXT, From: obj.Addr{Type: obj.TYPE_MEM, Name: obj.NAME_EXTERN, Sym: s}, To: obj.Addr{Type: obj.TYPE_TEXTSIZE, Val: int32(0)}}
	s.Func().Text = text
	last := text
	for _, p := range progs {
		p.Ctxt = ctxt
		last.Link = p
		last = p
	}
	preprocess(ctxt, s, ctxt.NewProg)
	return ctxt, diags
}

// TestPreprocessCall checks where preprocess allows a CALL (in a Block under
// GOWASM=stackswitch, rejected without it; TestPreprocessTryTable checks
// TryTable), and that under GOWASM=stackswitch it emits no br_table and
// gives the call the expected return address and unwind branch.
func TestPreprocessCall(t *testing.T) {
	Linkwasm.Init(obj.Linknew(&Linkwasm)) // sets deferreturn and sigpanic
	for _, arch := range []*obj.LinkArch{&Linkwasm, &Linkwasm32} {
		t.Run(arch.Name, func(t *testing.T) { testPreprocessCall(t, arch) })
	}
}

func testPreprocessCall(t *testing.T, arch *obj.LinkArch) {
	call := func(name string) *obj.Prog {
		return &obj.Prog{As: obj.ACALL, To: obj.Addr{Type: obj.TYPE_MEM, Name: obj.NAME_EXTERN, Sym: &obj.LSym{Name: name}}}
	}

	t.Run("in Block", func(t *testing.T) {
		setStackSwitch(t, true)
		c := call("test.g")
		ctxt, diags := preprocessTestArch(t, arch, &obj.Prog{As: ABlock}, c, &obj.Prog{As: AEnd})
		if len(*diags) > 0 {
			t.Fatalf("unexpected diagnostics: %v", *diags)
		}
		for p := ctxt.Lookup("test.f").Func().Text; p != nil; p = p.Link {
			if p.As == ABrTable {
				t.Errorf("CALL in a Block has a resume point: %v", p)
			}
		}
		if ret := returnAddr(c); ret != c.Pc+1 {
			t.Errorf("return address = %d, want %d", ret, c.Pc+1)
		}
		// The call's unwind check leaves the Block for unwindExit, the
		// function's outermost block.
		for p := c; p != nil; p = p.Link {
			if p.As == ABrIf {
				if p.To.Type != obj.TYPE_CONST || p.To.Offset != 1 {
					t.Errorf("unwind BrIf has depth %v, want 1", p.To.Offset)
				}
				break
			}
		}
	})

	t.Run("in Block without GOWASM=stackswitch", func(t *testing.T) {
		setStackSwitch(t, false)
		_, diags := preprocessTestArch(t, arch, &obj.Prog{As: ABlock}, call("test.g"), &obj.Prog{As: AEnd})
		if len(*diags) != 1 || !strings.Contains((*diags)[0], "CALL can only be used on toplevel") {
			t.Errorf("diagnostics = %q, want one about CALL on toplevel", *diags)
		}
	})

	// A call that ends the function's body has return address call.Pc+1,
	// even if the unwind handler follows it, or it calls sigpanic, which
	// advances the PC by 2.
	for _, tt := range []struct {
		name  string
		progs func(c *obj.Prog) []*obj.Prog
	}{
		{"last", func(c *obj.Prog) []*obj.Prog { return []*obj.Prog{c} }},
		{"before unwind handler", func(c *obj.Prog) []*obj.Prog {
			d := &obj.Prog{As: obj.ACALL, To: obj.Addr{Type: obj.TYPE_MEM, Name: obj.NAME_EXTERN, Sym: deferreturn}}
			return []*obj.Prog{d, {As: obj.ARET}, c}
		}},
	} {
		for _, callee := range []string{"test.g", sigpanic.Name} {
			t.Run(tt.name+" "+callee, func(t *testing.T) {
				setStackSwitch(t, true)
				c := call(callee)
				if callee == sigpanic.Name {
					c.To.Sym = sigpanic
				}
				_, diags := preprocessProgsArch(t, arch, tt.progs(c)...)
				if len(*diags) > 0 {
					t.Fatalf("unexpected diagnostics: %v", *diags)
				}
				if ret := returnAddr(c); ret != c.Pc+1 {
					t.Errorf("return address = %d, want %d", ret, c.Pc+1)
				}
			})
		}
	}
}

// returnAddr returns the return address that the preprocessed call c
// stores.
func returnAddr(c *obj.Prog) int64 {
	for p := c; p != nil; p = p.Link {
		if _, ok := p.From.Val.(wasmPCRelocMarker); ok && p.As == AI64Const {
			return p.From.Offset
		}
	}
	return -1
}

// TestPreprocessMayMoreStack checks that with -d=maymorestack and
// GOWASM=stackswitch, a function has no resume point for morestack, and
// morestack's return address is after maymorestack's frame is popped.
func TestPreprocessMayMoreStack(t *testing.T) {
	for _, on := range []bool{false, true} {
		t.Run(fmt.Sprintf("stackswitch=%v", on), func(t *testing.T) {
			setStackSwitch(t, on)
			ctxt := obj.Linknew(&Linkwasm)
			ctxt.DiagFunc = t.Errorf
			ctxt.Flag_maymorestack = "test.mayMoreStack"
			ctxt.Arch.Init(ctxt)
			s := ctxt.Lookup("test.f")
			s.NewFuncInfo()
			text := &obj.Prog{Ctxt: ctxt, As: obj.ATEXT, From: obj.Addr{Type: obj.TYPE_MEM, Name: obj.NAME_EXTERN, Sym: s}, To: obj.Addr{Type: obj.TYPE_TEXTSIZE, Val: int32(0), Offset: 16}}
			s.Func().Text = text
			text.Link = &obj.Prog{Ctxt: ctxt, As: obj.ARET}
			preprocess(ctxt, s, ctxt.NewProg)

			var popPC, retAddr int64 = -1, -1
			var lastRet int64
			brTable := false
			for p := text; p != nil; p = p.Link {
				switch {
				case p.Spadj == -8:
					popPC = p.Pc // maymorestack's frame is popped
				case p.As == AI64Const:
					if _, ok := p.From.Val.(wasmPCRelocMarker); ok {
						lastRet = p.From.Offset
					}
				case p.As == ACall && p.To.Sym != nil && p.To.Sym.Name == "runtime.morestack_noctxt":
					retAddr = lastRet
				case p.As == ABrTable:
					brTable = true
				}
			}
			if popPC < 0 || retAddr < 0 {
				t.Fatalf("no maymorestack frame (PC %d) or morestack call (return address %d)", popPC, retAddr)
			}
			if retAddr <= popPC {
				t.Errorf("morestack's return address %d is not after maymorestack's frame is popped at %d", retAddr, popPC)
			}
			if brTable != !on {
				t.Errorf("BrTable = %v, want %v", brTable, !on)
			}
		})
	}
}

// setStackSwitch sets the process-global buildcfg.GOWASM.StackSwitch for the
// duration of t. Tests calling setStackSwitch must not use t.Parallel.
func setStackSwitch(t *testing.T, on bool) {
	old := buildcfg.GOWASM.StackSwitch
	buildcfg.GOWASM.StackSwitch = on
	t.Cleanup(func() { buildcfg.GOWASM.StackSwitch = old })
}

// TestPreprocessErrorNoPanic checks that after preprocess reports an error,
// assemble does not panic: obj.Flushplist calls Assemble before it checks
// ctxt.Errors.
func TestPreprocessErrorNoPanic(t *testing.T) {
	for _, tt := range []struct {
		name        string
		stackSwitch bool
		progs       []*obj.Prog
		diag        string
	}{
		{
			"RESUMEPOINT in Block",
			false,
			[]*obj.Prog{
				{As: ABlock},
				{As: ARESUMEPOINT},
				{As: AEnd},
				{As: obj.ARET},
			},
			"RESUMEPOINT can only be used on toplevel",
		},
		{
			"CALL ending unclosed Block",
			false,
			[]*obj.Prog{
				{As: ABlock},
				{As: obj.ACALL, To: obj.Addr{Type: obj.TYPE_MEM, Name: obj.NAME_EXTERN, Sym: &obj.LSym{Name: "test.g"}}},
			},
			"CALL can only be used on toplevel",
		},
		{
			"CALL ending unclosed TryTable",
			true,
			[]*obj.Prog{
				{As: ABlock},
				{As: ATryTable, From: constAddr(ExitTagIndex)},
				{As: obj.ACALL, To: obj.Addr{Type: obj.TYPE_MEM, Name: obj.NAME_EXTERN, Sym: &obj.LSym{Name: "test.g"}}},
			},
			"CALL cannot be used inside TryTable",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			setStackSwitch(t, tt.stackSwitch)
			ctxt := obj.Linknew(&Linkwasm)
			var diags []string
			ctxt.DiagFunc = func(format string, args ...any) {
				diags = append(diags, fmt.Sprintf(format, args...))
			}
			s := ctxt.Lookup("test.f")
			s.NewFuncInfo()
			s.Set(obj.AttrNoSplit, true)
			text := &obj.Prog{Ctxt: ctxt, As: obj.ATEXT, From: obj.Addr{Type: obj.TYPE_MEM, Name: obj.NAME_EXTERN, Sym: s}, To: obj.Addr{Type: obj.TYPE_TEXTSIZE, Val: int32(0)}}
			s.Func().Text = text
			last := text
			for _, p := range tt.progs {
				p.Ctxt = ctxt
				last.Link = p
				last = p
			}
			preprocess(ctxt, s, ctxt.NewProg)
			assemble(ctxt, s, nil)
			if !slices.ContainsFunc(diags, func(d string) bool { return strings.Contains(d, tt.diag) }) {
				t.Errorf("diagnostics = %q, want one containing %q", diags, tt.diag)
			}
		})
	}
}

// TestAssembleSuspendUpdatesLocalSP verifies that ASuspend refreshes the
// function's cached local SP from global SP when hasLocalSP is true.
func TestAssembleSuspendUpdatesLocalSP(t *testing.T) {
	setStackSwitch(t, true)
	ctxt := obj.Linknew(&Linkwasm)
	ctxt.DiagFunc = t.Errorf
	s := &obj.LSym{Name: "test.f"} // Standard Go function with a local SP cache.
	s.NewFuncInfo()
	s.Func().Text = &obj.Prog{Ctxt: ctxt, As: ASuspend, From: constAddr(YieldTagIndex)}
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

// assembleOneDiag assembles a single instruction p and returns the diagnostics
// reported by assemble.
func assembleOneDiag(t *testing.T, p *obj.Prog) []string {
	t.Helper()
	ctxt, s := newTestFunc()
	var diags []string
	ctxt.DiagFunc = func(format string, args ...any) {
		diags = append(diags, fmt.Sprintf(format, args...))
	}
	p.Ctxt = ctxt
	s.Func().Text = p
	assemble(ctxt, s, nil)
	if len(s.P) < 2 || s.P[0] != 0x00 || s.P[len(s.P)-1] != 0x0B {
		t.Fatalf("unexpected function framing: % x", s.P)
	}
	return diags
}

// TestAssembleContRefLocal checks that wasm_resume declares its R1 local as
// (ref null $cont), followed by its i32 R2, and that Get and Set R1 use it.
func TestAssembleContRefLocal(t *testing.T) {
	setStackSwitch(t, true)
	ctxt := obj.Linknew(&Linkwasm)
	ctxt.DiagFunc = t.Errorf
	s := &obj.LSym{Name: "wasm_resume"}
	s.NewFuncInfo()
	get := &obj.Prog{Ctxt: ctxt, As: AGet, From: regAddr(REG_R1)}
	get.Link = &obj.Prog{Ctxt: ctxt, As: ASet, To: regAddr(REG_R1)}
	get.Link.Link = &obj.Prog{Ctxt: ctxt, As: AGet, From: regAddr(REG_R1)}
	s.Func().Text = get
	assemble(ctxt, s, nil)

	want := []byte{
		0x02,                              // 2 local declarations:
		0x01, 0x63, ContinuationTypeIndex, // 1 x (ref null $cont)
		0x01, 0x7F, // 1 x i32
		0x20, 0x01, // local.get 1
		0x22, 0x01, // local.tee 1 (Set R1; Get R1)
		0x0B, // end
	}
	if !bytes.Equal(s.P, want) {
		t.Errorf("got % x, want % x", s.P, want)
	}
}

// TestExportWrapperStackSwitch checks that, with stack switching enabled,
// the wrapper of a //go:wasmexport function calls wasm_export_call with
// the wrapped function's PC rather than calling the function directly. On
// wasm32, the PC is an R_WASMPC relocation, which packs the function's
// handle with its entry PC; on wasm, it is an R_ADDR.
func TestExportWrapperStackSwitch(t *testing.T) {
	for _, arch := range []*obj.LinkArch{&Linkwasm, &Linkwasm32} {
		for _, on := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/stackswitch=%v", arch.Name, on), func(t *testing.T) {
				testExportWrapperStackSwitch(t, arch, on)
			})
		}
	}
}

// TestMemarg checks the immediates of the vector loads and stores
// other than V128Load and V128Store.
func TestMemarg(t *testing.T) {
	tests := []struct {
		p    obj.Prog
		want []byte
	}{
		{obj.Prog{As: AV128Load8x8S, From: constAddr(5)}, []byte{0xFD, 0x01, 3, 5}},
		{obj.Prog{As: AV128Load8x8U, From: constAddr(5)}, []byte{0xFD, 0x02, 3, 5}},
		{obj.Prog{As: AV128Load16x4S, From: constAddr(5)}, []byte{0xFD, 0x03, 3, 5}},
		{obj.Prog{As: AV128Load16x4U, From: constAddr(5)}, []byte{0xFD, 0x04, 3, 5}},
		{obj.Prog{As: AV128Load32x2S, From: constAddr(5)}, []byte{0xFD, 0x05, 3, 5}},
		{obj.Prog{As: AV128Load32x2U, From: constAddr(5)}, []byte{0xFD, 0x06, 3, 5}},
		{obj.Prog{As: AV128Load8Splat, From: constAddr(5)}, []byte{0xFD, 0x07, 0, 5}},
		{obj.Prog{As: AV128Load16Splat, From: constAddr(5)}, []byte{0xFD, 0x08, 1, 5}},
		{obj.Prog{As: AV128Load32Splat, From: constAddr(5)}, []byte{0xFD, 0x09, 2, 5}},
		{obj.Prog{As: AV128Load64Splat, From: constAddr(5)}, []byte{0xFD, 0x0A, 3, 5}},
		{obj.Prog{As: AV128Load32Zero, From: constAddr(5)}, []byte{0xFD, 0x5C, 2, 5}},
		{obj.Prog{As: AV128Load64Zero, From: constAddr(200)}, []byte{0xFD, 0x5D, 3, 0xC8, 0x01}},

		{obj.Prog{As: AV128Load8Lane, From: constAddr(5), To: constAddr(15)}, []byte{0xFD, 0x54, 0, 5, 15}},
		{obj.Prog{As: AV128Load16Lane, From: constAddr(5), To: constAddr(7)}, []byte{0xFD, 0x55, 1, 5, 7}},
		{obj.Prog{As: AV128Load32Lane, From: constAddr(5), To: constAddr(3)}, []byte{0xFD, 0x56, 2, 5, 3}},
		{obj.Prog{As: AV128Load64Lane, From: constAddr(5), To: constAddr(1)}, []byte{0xFD, 0x57, 3, 5, 1}},
		{obj.Prog{As: AV128Store8Lane, From: constAddr(5), To: constAddr(15)}, []byte{0xFD, 0x58, 0, 5, 15}},
		{obj.Prog{As: AV128Store16Lane, From: constAddr(5), To: constAddr(7)}, []byte{0xFD, 0x59, 1, 5, 7}},
		{obj.Prog{As: AV128Store32Lane, From: constAddr(5), To: constAddr(3)}, []byte{0xFD, 0x5A, 2, 5, 3}},
		{obj.Prog{As: AV128Store64Lane, From: constAddr(200), To: constAddr(1)}, []byte{0xFD, 0x5B, 3, 0xC8, 0x01, 1}},
	}
	for _, test := range tests {
		if got := assembleOne(t, &test.p); !bytes.Equal(got, test.want) {
			t.Errorf("assembleOne(%v) = % x, want % x", test.p.As, got, test.want)
		}
	}

	// Check TYPE_MEM lowering in preprocess for both SP and general-purpose registers.
	memTests := []struct {
		name string
		reg  int16
		want []obj.As
	}{
		{"SP", REG_SP, []obj.As{AGet, AV128Load8Splat}},
		{"R0", REG_R0, []obj.As{AGet, AI32WrapI64, AV128Load8Splat}},
	}
	for _, mt := range memTests {
		t.Run("mem_"+mt.name, func(t *testing.T) {
			p := &obj.Prog{As: AV128Load8Splat, From: obj.Addr{Type: obj.TYPE_MEM, Reg: mt.reg, Offset: 5}}
			_, diags := preprocessTest(t, p)
			if len(*diags) != 0 {
				t.Fatalf("unexpected diagnostics: %q", *diags)
			}
			var got []obj.As
			for cur := p; cur != nil && len(got) < len(mt.want); cur = cur.Link {
				got = append(got, cur.As)
			}
			if !slices.Equal(got, mt.want) {
				t.Errorf("got ops %v, want %v", got, mt.want)
			}
		})
	}
}

func testExportWrapperStackSwitch(t *testing.T, arch *obj.LinkArch, on bool) {
	setStackSwitch(t, on)
	ctxt := obj.Linknew(arch)
	ctxt.DiagFunc = t.Errorf
	instinit(ctxt)
	wrapped := ctxt.Lookup("test.f")
	s := ctxt.Lookup("test.f.wrapper")
	s.NewFuncInfo()
	s.Func().WasmExport = &obj.WasmExport{WrappedSym: wrapped}
	s.Func().Text = &obj.Prog{Ctxt: ctxt, As: obj.ATEXT, From: obj.Addr{Type: obj.TYPE_MEM, Name: obj.NAME_EXTERN, Sym: s}, To: obj.Addr{Type: obj.TYPE_TEXTSIZE, Val: int32(0)}}
	preprocess(ctxt, s, ctxt.NewProg)
	var calls []string
	var pcArg bool
	for p := s.Func().Text; p != nil; p = p.Link {
		if p.As == ACall && p.To.Sym != nil {
			calls = append(calls, p.To.Sym.Name)
		}
		if p.As == AI64Const && p.From.Type == obj.TYPE_ADDR && p.From.Sym == wrapped && p.Link != nil && p.Link.As == ACall && p.Link.To.Sym == wasmExportCall {
			pcArg = true
		}
	}
	if !on {
		if slices.Contains(calls, "wasm_export_call") || !slices.Contains(calls, "test.f") {
			t.Errorf("default: calls %q, want test.f and no wasm_export_call", calls)
		}
		return
	}
	if !slices.Contains(calls, "wasm_export_call") || slices.Contains(calls, "test.f") || !pcArg {
		t.Errorf("stackswitch: calls %q, want wasm_export_call with test.f's PC", calls)
	}
	assemble(ctxt, s, nil)
	want := objabi.R_ADDR
	if arch.PtrSize == 4 {
		want = objabi.R_WASMPC
	}
	var n int
	for _, r := range s.R {
		if r.Sym != wrapped {
			continue
		}
		n++
		if r.Type != want || r.Siz != 8 {
			t.Errorf("relocation for test.f's PC: type %v, size %d; want %v, size 8", r.Type, r.Siz, want)
		}
	}
	if n != 1 {
		t.Errorf("found %d relocations for test.f's PC, want 1", n)
	}
}
