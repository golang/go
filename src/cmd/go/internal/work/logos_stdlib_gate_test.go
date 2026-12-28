// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package work

import (
	"slices"
	"strings"
	"testing"

	"cmd/go/internal/load"
	"cmd/go/internal/logos/settings"
	"cmd/go/internal/modinfo"
)

func variableMakeKeys(flags []string) []string {
	var keys []string
	for _, f := range flags {
		for k := range strings.SplitSeq(strings.TrimPrefix(f, logosDebugFlagPrefix), logosDebugKeySep) {
			if strings.HasPrefix(k, "variablemakethreshold=") {
				keys = append(keys, k)
			}
		}
	}
	return keys
}

func TestLogosStandardProvenanceKeepsDefaultVariableMake(t *testing.T) {
	old := forcedGcflags
	t.Cleanup(func() { forcedGcflags = old })

	standard := &load.Package{PackagePublic: load.PackagePublic{Standard: true}}
	standardExternalTest := &load.Package{PackagePublic: load.PackagePublic{ForTest: "fmt"}}
	stdModuleExternalTest := &load.Package{PackagePublic: load.PackagePublic{ForTest: "fmt", Module: &modinfo.ModulePublic{Path: "std", Main: true}}}
	userPackage := &load.Package{}
	userExternalTest := &load.Package{PackagePublic: load.PackagePublic{ForTest: "example.com/m"}}
	dotlessModuleTest := &load.Package{PackagePublic: load.PackagePublic{ForTest: "demo", Module: &modinfo.ModulePublic{Path: "demo", Main: true}}}

	for _, tc := range []struct {
		level string
		want  string
	}{
		{"2", "variablemakethreshold=256"},
		{"3", "variablemakethreshold=4096"},
	} {
		s, err := settings.Load("", settings.Flags{Opt: tc.level})
		if err != nil {
			t.Fatalf("Load(Opt=%q) = %v, want no error", tc.level, err)
		}
		forcedGcflags = s.Gcflags

		for name, p := range map[string]*load.Package{
			"std":                     standard,
			"std external test":       standardExternalTest,
			"std module external test": stdModuleExternalTest,
		} {
			got := logosForcedGcflags(p)
			if keys := variableMakeKeys(got); len(keys) != 0 {
				t.Errorf("O%s %s: forced flags %q carry %q, want the default 32-byte buffer", tc.level, name, got, keys)
			}
			if len(got) != len(forcedGcflags) || !strings.Contains(strings.Join(got, " "), "inlbudget=") {
				t.Errorf("O%s %s: forced flags %q lost the level's other keys (level flags %q)", tc.level, name, got, forcedGcflags)
			}
		}

		for name, p := range map[string]*load.Package{
			"user":                userPackage,
			"user external test":  userExternalTest,
			"dotless module test": dotlessModuleTest,
		} {
			got := logosForcedGcflags(p)
			if keys := variableMakeKeys(got); !slices.Equal(keys, []string{tc.want}) {
				t.Errorf("O%s %s: forced flags %q carry %q, want %q", tc.level, name, got, keys, tc.want)
			}
		}
	}
}

func TestLogosDropVariableMakeKeepsOtherKeys(t *testing.T) {
	for _, tc := range []struct{ in, want string }{
		{"-d=inlbudget=120,variablemakethreshold=256", "-d=inlbudget=120"},
		{"-d=variablemakethreshold=4096,inlbudget=400", "-d=inlbudget=400"},
		{"-d=inlbudget=400,inlrecursivebudget=80,variablemakethreshold=4096", "-d=inlbudget=400,inlrecursivebudget=80"},
		{"-d=inlbudget=15", "-d=inlbudget=15"},
		{"-N", "-N"},
		{"-d=variablemakethreshold=256", ""},
	} {
		if got := logosDropVariableMake(tc.in); got != tc.want {
			t.Errorf("logosDropVariableMake(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestLogosReflectOptFirstPartyGate(t *testing.T) {
	oldFlags := forcedGcflags
	oldRef := logosReflectOptGc
	t.Cleanup(func() {
		forcedGcflags = oldFlags
		logosReflectOptGc = oldRef
	})

	forcedGcflags = []string{"-d=inlbudget=120"}
	logosReflectOptGc = true

	stdPkg := &load.Package{PackagePublic: load.PackagePublic{Standard: true}}
	stdExtTestPkg := &load.Package{PackagePublic: load.PackagePublic{ForTest: "fmt", Module: &modinfo.ModulePublic{Path: "std", Main: true}}}
	depPkg := &load.Package{PackagePublic: load.PackagePublic{Module: &modinfo.ModulePublic{Path: "example.com/dep", Main: false}}}
	dotlessDepTestPkg := &load.Package{PackagePublic: load.PackagePublic{ForTest: "dep", Module: &modinfo.ModulePublic{Path: "dep", Main: false}}}
	mainPkg := &load.Package{PackagePublic: load.PackagePublic{Module: &modinfo.ModulePublic{Path: "example.com/app", Main: true}}}
	dotlessMainTestPkg := &load.Package{PackagePublic: load.PackagePublic{ForTest: "demo", Module: &modinfo.ModulePublic{Path: "demo", Main: true}}}
	cmdPkg := &load.Package{Internal: load.PackageInternal{CmdlineFiles: true}}

	if slices.Contains(logosForcedGcflags(stdPkg), logosReflectOptGcflag) {
		t.Fatal("did not expect -d=logosreflectopt=1 on standard library packages")
	}
	if slices.Contains(logosForcedGcflags(stdExtTestPkg), logosReflectOptGcflag) {
		t.Fatal("did not expect -d=logosreflectopt=1 on standard library external test packages")
	}
	if slices.Contains(logosForcedGcflags(depPkg), logosReflectOptGcflag) {
		t.Fatal("did not expect -d=logosreflectopt=1 on non-main-module transitive dependencies")
	}
	if slices.Contains(logosForcedGcflags(dotlessDepTestPkg), logosReflectOptGcflag) {
		t.Fatal("did not expect -d=logosreflectopt=1 on dotless non-main-module test packages")
	}
	if !slices.Contains(logosForcedGcflags(mainPkg), logosReflectOptGcflag) {
		t.Fatal("expected -d=logosreflectopt=1 on main-module packages")
	}
	if !slices.Contains(logosForcedGcflags(dotlessMainTestPkg), logosReflectOptGcflag) {
		t.Fatal("expected -d=logosreflectopt=1 on dotless main-module test packages")
	}
	if !slices.Contains(logosForcedGcflags(cmdPkg), logosReflectOptGcflag) {
		t.Fatal("expected -d=logosreflectopt=1 on command-line file packages")
	}
}
