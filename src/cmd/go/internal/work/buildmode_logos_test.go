// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package work

import (
	"slices"
	"testing"

	"cmd/go/internal/cfg"
)

func TestBuildmodeInitEquivalentModesShareFlagsAndInstallSuffix(t *testing.T) {
	savedGoos := cfg.Goos
	savedGoarch := cfg.Goarch
	savedMode := cfg.BuildBuildmode
	savedRace := cfg.BuildRace
	savedLinkshared := cfg.BuildLinkshared
	savedToolbar := cfg.BuildToolchainName
	savedSuffix := cfg.BuildContext.InstallSuffix
	savedExeSuffix := cfg.ExeSuffix
	savedGc := slices.Clone(forcedGcflags)
	savedAsm := slices.Clone(forcedAsmflags)
	savedGccgo := slices.Clone(forcedGccgoflags)
	savedLd := slices.Clone(forcedLdflags)
	savedFilter := pkgsFilter
	savedLdMode := ldBuildmode
	t.Cleanup(func() {
		cfg.Goos = savedGoos
		cfg.Goarch = savedGoarch
		cfg.BuildBuildmode = savedMode
		cfg.BuildRace = savedRace
		cfg.BuildLinkshared = savedLinkshared
		cfg.BuildToolchainName = savedToolbar
		cfg.BuildContext.InstallSuffix = savedSuffix
		cfg.ExeSuffix = savedExeSuffix
		forcedGcflags = savedGc
		forcedAsmflags = savedAsm
		forcedGccgoflags = savedGccgo
		forcedLdflags = savedLd
		pkgsFilter = savedFilter
		ldBuildmode = savedLdMode
	})

	type snapshot struct {
		ldMode        string
		installSuffix string
		gcflags       []string
		asmflags      []string
	}
	capture := func(goos, goarch, mode string, race bool) snapshot {
		cfg.Goos = goos
		cfg.Goarch = goarch
		cfg.BuildBuildmode = mode
		cfg.BuildRace = race
		cfg.BuildLinkshared = false
		cfg.BuildToolchainName = "gc"
		cfg.BuildContext.InstallSuffix = ""
		cfg.ExeSuffix = ""
		forcedGcflags = nil
		forcedAsmflags = nil
		forcedGccgoflags = nil
		forcedLdflags = nil
		ldBuildmode = ""
		buildModeInit()
		return snapshot{
			ldMode:        ldBuildmode,
			installSuffix: cfg.BuildContext.InstallSuffix,
			gcflags:       slices.Clone(forcedGcflags),
			asmflags:      slices.Clone(forcedAsmflags),
		}
	}

	for _, tc := range []struct {
		name     string
		goos     string
		goarch   string
		explicit string
		race     bool
	}{
		{"darwin-arm64-pie", "darwin", "arm64", "pie", false},
		{"darwin-amd64-pie-race", "darwin", "amd64", "pie", true},
		{"android-arm64-pie", "android", "arm64", "pie", false},
		{"ios-arm64-pie", "ios", "arm64", "pie", false},
		{"windows-amd64-pie", "windows", "amd64", "pie", false},
		{"windows-amd64-exe-race", "windows", "amd64", "exe", true},
		{"linux-amd64-exe", "linux", "amd64", "exe", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			def := capture(tc.goos, tc.goarch, "default", tc.race)
			exp := capture(tc.goos, tc.goarch, tc.explicit, tc.race)
			if def.ldMode != exp.ldMode {
				t.Fatalf("ldBuildmode: default=%q explicit=%q", def.ldMode, exp.ldMode)
			}
			if def.installSuffix != exp.installSuffix {
				t.Fatalf("InstallSuffix: default=%q explicit=%q", def.installSuffix, exp.installSuffix)
			}
			if !slices.Equal(def.gcflags, exp.gcflags) {
				t.Fatalf("forcedGcflags: default=%v explicit=%v", def.gcflags, exp.gcflags)
			}
			if !slices.Equal(def.asmflags, exp.asmflags) {
				t.Fatalf("forcedAsmflags: default=%v explicit=%v", def.asmflags, exp.asmflags)
			}
		})
	}

	// Non-default PIE on linux/amd64 must still isolate InstallSuffix = "shared".
	linuxPIE := capture("linux", "amd64", "pie", false)
	if linuxPIE.installSuffix != "shared" {
		t.Fatalf("linux/amd64 explicit -buildmode=pie InstallSuffix = %q, want %q", linuxPIE.installSuffix, "shared")
	}
}
