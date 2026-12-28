// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ld

import (
	"testing"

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
