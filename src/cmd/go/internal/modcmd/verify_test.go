// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package modcmd

import (
	"archive/zip"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"cmd/go/internal/cfg"
	"cmd/go/internal/modfetch"
	"cmd/go/internal/modload"

	"golang.org/x/mod/module"
	"golang.org/x/mod/sumdb/dirhash"
)

func TestVerifyExplicitDirectories(t *testing.T) {
	old := cfg.GOMODCACHE
	cfg.GOMODCACHE = t.TempDir()
	t.Cleanup(func() { cfg.GOMODCACHE = old })

	m := module.Version{Path: "example.org/demo", Version: "v1.0.0"}
	prefix := m.Path + "@" + m.Version + "/"
	path, err := modfetch.CachePath(t.Context(), m, "zip")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	z := zip.NewWriter(f)
	for _, name := range []string{"", "pkg/", "empty/", "pkg/file.go"} {
		if _, err := z.Create(prefix + name); err != nil {
			t.Fatal(err)
		}
	}
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	sum, err := dirhash.HashZip(path, dirhash.DefaultHash)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path+"hash", []byte(sum), 0644); err != nil {
		t.Fatal(err)
	}

	file := filepath.Join(cfg.GOMODCACHE, prefix, "pkg/file.go")
	if err := os.MkdirAll(filepath.Dir(file), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(file, nil, 0644); err != nil {
		t.Fatal(err)
	}
	ld := modload.NewLoader()
	if errs := verifyMod(ld, t.Context(), m); len(errs) != 0 {
		t.Fatalf("unmodified module: %v", errs)
	}
	checkModified := func() {
		t.Helper()
		errs := verifyMod(ld, t.Context(), m)
		if len(errs) != 1 || !strings.Contains(errs[0].Error(), "dir has been modified") {
			t.Fatalf("expected a modified directory error, got %v", errs)
		}
	}
	extra := file + ".extra"
	if err := os.WriteFile(extra, nil, 0644); err != nil {
		t.Fatal(err)
	}
	checkModified()
	if err := os.Remove(extra); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(file, []byte("changed"), 0644); err != nil {
		t.Fatal(err)
	}
	checkModified()
	if err := os.Remove(file); err != nil {
		t.Fatal(err)
	}
	checkModified()
}
