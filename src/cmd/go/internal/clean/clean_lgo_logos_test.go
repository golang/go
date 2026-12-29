// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package clean

import (
	"internal/logosfile"
	"testing"

	"cmd/go/internal/cfg"
	"cmd/go/internal/load"
)

func TestLogosMarkCleanTargets(t *testing.T) {
	saved := cfg.Logos
	t.Cleanup(func() { cfg.Logos = saved })

	lgoPkg := &load.Package{PackagePublic: load.PackagePublic{GoFiles: []string{"lib.lgo"}}}
	goPkg := &load.Package{PackagePublic: load.PackagePublic{GoFiles: []string{"p.go"}}}

	cfg.Logos = false
	for _, ext := range logosfile.Exts() {
		toRemove := map[string]bool{}
		logosMarkCleanTargets(lgoPkg, "helper"+ext, toRemove)
		logosMarkCleanTargets(lgoPkg, "widget_test"+ext, toRemove)
		if len(toRemove) != 0 {
			t.Fatalf("plain go mode (ext %q): expected no LoGOs clean targets, got %v", ext, toRemove)
		}
	}

	cfg.Logos = true
	for _, ext := range logosfile.Exts() {
		goRemove := map[string]bool{}
		logosMarkCleanTargets(goPkg, "helper"+ext, goRemove)
		logosMarkCleanTargets(goPkg, "widget_test"+ext, goRemove)
		if len(goRemove) != 0 {
			t.Fatalf("Go package under logos mode (ext %q): expected no LoGOs clean targets, got %v", ext, goRemove)
		}

		toRemove := map[string]bool{}
		logosMarkCleanTargets(lgoPkg, "helper"+ext, toRemove)
		logosMarkCleanTargets(lgoPkg, "widget_test"+ext, toRemove)
		logosMarkCleanTargets(lgoPkg, "plain.txt", toRemove)

		for _, want := range []string{
			"helper",
			"helper.exe",
			"widget.test",
			"widget.test.exe",
			"widget_test",
			"widget_test.exe",
		} {
			if !toRemove[want] {
				t.Errorf("ext %q: expected %q in toRemove, got %v", ext, want, toRemove)
			}
		}
		if toRemove["plain"] || toRemove["plain.txt"] {
			t.Errorf("ext %q: unexpected plain file target in %v", ext, toRemove)
		}
	}
}
