// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ld

import (
	"slices"
	"testing"

	"cmd/internal/objabi"
	"cmd/link/internal/sym"
)

func TestLogosShouldPruneSyntheticDataSym(t *testing.T) {
	type tc struct {
		name          string
		st            sym.SymKind
		contentHashed bool
		hasGoType     bool
		want          bool
	}
	cases := []tc{
		// Compiler-synthetic symbols with non-identifier syntax and no GoType.
		{"main..stmp_0", sym.SRODATA, false, false, true},
		{"example.com/pkg..stmp_42", sym.SNOPTRDATA, false, false, true},
		{"example.com/pkg..inittask", sym.SNOPTRDATA, false, false, true},
		{"example.com/pkg.generic..dict.int", sym.SRODATA, false, false, true},
		{"$f64.3ff0000000000000", sym.SRODATA, true, false, true},
		{"$f32.3f800000", sym.SRODATA, true, false, true},
		{"gclocals·1234abcd", sym.SRODATA, true, false, true},
		{"gcargs·5678ef01", sym.SRODATA, true, false, true},

		// User globals whose names share suffixes or package segments with compiler
		// metadata must NEVER be pruned by name without goobj.Aux provenance.
		{"main.arginfo0", sym.SNOPTRDATA, false, false, false},
		{"main.arginfo0", sym.SRODATA, false, false, false},
		{"main.arginfo1", sym.SRODATA, false, false, false},
		{"main.argliveinfo", sym.SRODATA, false, false, false},
		{"main.wrapnil", sym.SNOPTRDATA, false, false, false},
		{"main.stkobj", sym.SDATA, false, false, false},
		{"main.opendefer", sym.SBSS, false, false, false},
		{"example.com/dict.DefaultTable", sym.SRODATA, false, false, false},
		{"example.com/map/init.Value", sym.SRODATA, false, false, false},
		{"gclocals.UserTable", sym.SRODATA, false, false, false},
		{"gcargs.UserTable", sym.SRODATA, false, false, false},
		{"$f64.not_content_hashed", sym.SRODATA, false, false, false},
		{"main..stmp_typed", sym.SRODATA, false, true, false},

		// Runtime and buildinfo symbols are always preserved.
		{"main.GlobalCounter", sym.SNOPTRDATA, false, true, false},
		{"runtime.buildVersion", sym.SRODATA, false, false, false},
		{"runtime.modinfo", sym.SRODATA, false, false, false},
		{"runtime..inittask", sym.SNOPTRDATA, false, false, false},
		{"go:buildid", sym.SRODATA, false, false, false},
		{"go:buildinfo", sym.SDATA, false, false, false},
		{"go:buildinfo.ref", sym.SRODATA, false, false, false},
	}
	for _, c := range cases {
		if got := logosShouldPruneSyntheticDataSym(c.name, c.st, c.contentHashed, c.hasGoType); got != c.want {
			t.Errorf("logosShouldPruneSyntheticDataSym(%q, %v, hashed=%v, typed=%v) = %v, want %v",
				c.name, c.st, c.contentHashed, c.hasGoType, got, c.want)
		}
	}
}

func TestLogosOmitWasmProducerSec(t *testing.T) {
	oldS, oldSym := *FlagS, *flagLogosSymstrip
	t.Cleanup(func() {
		*FlagS, *flagLogosSymstrip = oldS, oldSym
	})

	*FlagS, *flagLogosSymstrip = false, false
	if LogosOmitWasmProducerSec() {
		t.Fatal("expected false when neither -s nor -logos.symstrip is set")
	}

	*FlagS, *flagLogosSymstrip = false, true
	if !LogosOmitWasmProducerSec() {
		t.Fatal("expected true when -logos.symstrip is set")
	}

	*FlagS, *flagLogosSymstrip = true, false
	if !LogosOmitWasmProducerSec() {
		t.Fatal("expected true when -s is set")
	}
}

func TestLogosDarwinHostlinkStripArgs(t *testing.T) {
	oldS, oldDebugS := *FlagS, debug_s
	t.Cleanup(func() {
		*FlagS, debug_s = oldS, oldDebugS
	})

	darwin := &Link{HeadType: objabi.Hdarwin, BuildMode: BuildModeExe}
	linux := &Link{HeadType: objabi.Hlinux, BuildMode: BuildModeExe}
	plugin := &Link{HeadType: objabi.Hdarwin, BuildMode: BuildModePlugin}
	carchive := &Link{HeadType: objabi.Hdarwin, BuildMode: BuildModeCArchive}

	*FlagS, debug_s = false, false
	if got := logosDarwinHostlinkStripArgs(darwin); len(got) != 0 {
		t.Fatalf("unstripped darwin args = %v, want empty", got)
	}

	*FlagS, debug_s = true, false
	if got := logosDarwinHostlinkStripArgs(darwin); !slices.Equal(got, []string{"-Wl,-S"}) {
		t.Fatalf("stripped darwin args = %v, want [-Wl,-S]", got)
	}
	if got := logosDarwinHostlinkStripArgs(linux); len(got) != 0 {
		t.Fatalf("linux args = %v, want empty", got)
	}
	if got := logosDarwinHostlinkStripArgs(plugin); len(got) != 0 {
		t.Fatalf("darwin plugin args = %v, want empty", got)
	}
	if got := logosDarwinHostlinkStripArgs(carchive); len(got) != 0 {
		t.Fatalf("darwin c-archive args = %v, want empty", got)
	}
}
