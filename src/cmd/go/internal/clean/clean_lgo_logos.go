// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package clean

import (
	"internal/logosfile"
	"strings"

	"cmd/go/internal/cfg"
	"cmd/go/internal/load"
)

func logosPackageHasGoSources(p *load.Package) bool {
	if p == nil {
		return false
	}
	for _, files := range [][]string{p.GoFiles, p.CgoFiles, p.TestGoFiles, p.XTestGoFiles, p.IgnoredGoFiles} {
		for _, f := range files {
			if strings.HasSuffix(f, ".go") {
				return true
			}
		}
	}
	return false
}

// logosMarkCleanTargets marks potential build and test binaries derived from
// standalone LoGOs source files (.lgo and its recognized source aliases) in a
// LoGOs package directory when running in LoGOs mode, leaving plain go clean
// and Go packages carrying .lgo fixtures untouched.
func logosMarkCleanTargets(p *load.Package, name string, toRemove map[string]bool) {
	if !cfg.Logos || (p != nil && !p.IsLogos() && logosPackageHasGoSources(p)) {
		return
	}
	stem, _, ok := logosfile.Split(name)
	if !ok || stem == "" {
		return
	}
	if base, found := strings.CutSuffix(stem, "_test"); found && base != "" {
		toRemove[base+".test"] = true
		toRemove[base+".test.exe"] = true
	}
	toRemove[stem] = true
	toRemove[stem+".exe"] = true
}
