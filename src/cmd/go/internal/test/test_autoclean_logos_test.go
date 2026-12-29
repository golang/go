// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package test

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"

	"cmd/go/internal/cache"
	"cmd/go/internal/cfg"
	"cmd/go/internal/load"
	"cmd/go/internal/work"
)

func TestLogosSaveTestOutputsClearsStaleLinkAliasAndDeduplicates(t *testing.T) {
	store, err := cache.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := store.Close(); err != nil {
			t.Error(err)
		}
	})

	rc := runCache{
		id1: cache.ActionID{0x11, 0x22},
		id2: cache.ActionID{0x33, 0x44},
	}
	staleTarget := cache.ActionID{0x99, 0x88}
	linkAlias := testResultLinkKey(rc.id1)
	if err := cache.PutBytes(store, linkAlias, staleTarget[:]); err != nil {
		t.Fatal(err)
	}

	inputsID := cache.ActionID{0xaa, 0xbb}
	logData := []byte("# test log\ngetenv HOME\n")
	outData := []byte("ok  \texample.org/pkg\t0.005s\n")
	covData := []byte("mode: set\nexample.org/pkg/p.go:1.1,2.2 1 1\n")

	logosSaveTestOutputs(&rc, store, "example.org/pkg", inputsID, logData, outData, covData)

	if _, err := store.Get(linkAlias); err == nil {
		t.Fatal("stale link-to-content alias survived direct test output save")
	}

	e1, err := store.Get(rc.id1)
	if err != nil {
		t.Fatal(err)
	}
	e2, err := store.Get(rc.id2)
	if err != nil {
		t.Fatal(err)
	}
	if e1.OutputID != e2.OutputID {
		t.Fatalf("dual testlog OutputID mismatch: %x vs %x", e1.OutputID, e2.OutputID)
	}

	for _, id := range []cache.ActionID{rc.id1, rc.id2} {
		rk := rc.resultKey(id, inputsID)
		gotOut, _, err := cache.GetBytes(store, rk)
		if err != nil || !bytes.Equal(gotOut, outData) {
			t.Fatalf("result(%x) = %q, %v; want %q", id[:2], gotOut, err, outData)
		}
		gotCov, _, err := cache.GetBytes(store, cache.Subkey(rk, "coverprofile"))
		if err != nil || !bytes.Equal(gotCov, covData) {
			t.Fatalf("coverprofile(%x) = %q, %v; want %q", id[:2], gotCov, err, covData)
		}
	}
}

func TestTryLinkResultAutoCleansDanglingAndCorruptAliases(t *testing.T) {
	store, err := cache.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := store.Close(); err != nil {
			t.Error(err)
		}
	})
	oldArgs := pkgArgs
	t.Cleanup(func() { pkgArgs = oldArgs })
	pkgArgs = []string{"example.org/clean"}

	a := &work.Action{Package: new(load.Package)}
	a.Package.Root = t.TempDir()
	a.Package.Dir = a.Package.Root
	a.Package.ImportPath = pkgArgs[0]

	var probe runCache
	probe.tryLinkResult(t.Context(), store, a, "dangling-link")
	aliasKey := testResultLinkKey(probe.id1)

	// 1. Truncated alias record is unlinked automatically on miss.
	if err := cache.PutBytes(store, aliasKey, []byte("short")); err != nil {
		t.Fatal(err)
	}
	if new(runCache).tryLinkResult(t.Context(), store, a, "dangling-link") {
		t.Fatal("accepted truncated alias")
	}
	if _, err := store.Get(aliasKey); err == nil {
		t.Fatal("truncated alias was not unlinked")
	}

	// 2. Dangling alias pointing at missing content testlog is unlinked automatically.
	missingContent := cache.ActionID{0xde, 0xad}
	if err := cache.PutBytes(store, aliasKey, missingContent[:]); err != nil {
		t.Fatal(err)
	}
	if new(runCache).tryLinkResult(t.Context(), store, a, "dangling-link") {
		t.Fatal("accepted dangling alias")
	}
	if _, err := store.Get(aliasKey); err == nil {
		t.Fatal("dangling alias was not unlinked")
	}
}

func TestLogosCleanNoTestObjdir(t *testing.T) {
	oldCover, oldWork := cfg.BuildCover, cfg.BuildWork
	t.Cleanup(func() {
		cfg.BuildCover, cfg.BuildWork = oldCover, oldWork
	})

	p := new(load.Package)
	cfg.BuildCover = false
	if got := logosNoTestObjdir(nil, p); got != "" {
		t.Fatalf("expected empty Objdir for uncovered no-test package, got %q", got)
	}

	tmpObjdir := filepath.Join(t.TempDir(), "b001") + string(filepath.Separator)
	if err := os.MkdirAll(tmpObjdir, 0o777); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(tmpObjdir, "_cover_.out"), []byte("mode: set\n"), 0o666); err != nil {
		t.Fatal(err)
	}
	cfg.BuildWork = false
	sh := work.NewShell("", &load.TextPrinter{Writer: os.Stdout})
	logosCleanNoTestObjdir(sh, &work.Action{Objdir: tmpObjdir})
	if _, err := os.Stat(tmpObjdir); !os.IsNotExist(err) {
		t.Fatalf("no-test coverage Objdir was not cleaned: err=%v", err)
	}
}
