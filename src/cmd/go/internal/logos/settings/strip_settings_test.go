// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package settings

import "testing"

func TestStripModeSettingsAndWorkspacePrecedence(t *testing.T) {
	modDefault := logosModule(t, "[build]\nopt_level = \"O2\"\n")
	sDef, err := Load(modDefault, Flags{Logos: true})
	if err != nil {
		t.Fatal(err)
	}
	if sDef.Strip != "auto" {
		t.Fatalf("default Strip = %q, want auto", sDef.Strip)
	}

	modAll := logosModule(t, "[build]\nstrip = \"all\"\n")
	modNone := logosModule(t, "[build]\nstrip = \"none\"\n")
	sWork, err := Load(modAll, Flags{Logos: true, Roots: []string{modAll, modNone}})
	if err != nil {
		t.Fatal(err)
	}
	if sWork.Strip != "none" {
		t.Fatalf("workspace Strip = %q, want conservative none", sWork.Strip)
	}

	sPlain, err := Load(modAll, Flags{Logos: false})
	if err != nil {
		t.Fatal(err)
	}
	if sPlain.Strip != "" {
		t.Fatalf("plain go Strip = %q, want empty", sPlain.Strip)
	}
}
