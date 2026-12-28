// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package work

import (
	"bytes"
	"context"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"runtime/debug"
	"testing"

	"cmd/go/internal/cache"
	"cmd/go/internal/cfg"
	"cmd/go/internal/load"
	"cmd/go/internal/logos/settings"
	"cmd/internal/buildid"
	"internal/testenv"
)

func runAutocleanCacheChild(t *testing.T, pattern string) {
	t.Helper()
	testenv.MustHaveGoBuild(t)
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	cmd := testenv.Command(t, exe, "-test.run="+pattern)
	cmd.Env = append(os.Environ(),
		"GO_TEST_LOGOS_CACHE_CHILD=1",
		"GOCACHE="+t.TempDir(),
	)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("cache decision subprocess: %v\n%s", err, out)
	}
}

func countCacheDataAndIndexFiles(t *testing.T, dir string) int {
	t.Helper()
	count := 0
	err := filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			base := filepath.Base(path)
			if base == "logos-active" || base == "optional-pending" || base == "optional-history" {
				return filepath.SkipDir
			}
			return nil
		}
		name := d.Name()
		if len(name) == 66 && (name[64:] == "-a" || name[64:] == "-d") {
			count++
		}
		return nil
	})
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		t.Fatal(err)
	}
	return count
}

func TestNoCacheModesSkipGOCACHEWrite(t *testing.T) {
	if os.Getenv("GO_TEST_LOGOS_CACHE_CHILD") != "1" {
		runAutocleanCacheChild(t, "^TestNoCacheModesSkipGOCACHEWrite$")
		return
	}

	cases := []struct {
		name            string
		logosEject      bool
		logosNext       bool
		ephemeralExport bool
		goFile          string
	}{
		{name: "eject", logosEject: true, goFile: "p.go"},
		{name: "next", logosNext: true, goFile: "p.go"},
		{name: "ephemeral-list-export", ephemeralExport: true, goFile: "p.lgo"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cacheDir := os.Getenv("GOCACHE")
			before := countCacheDataAndIndexFiles(t, cacheDir)

			b := NewBuilder(t.TempDir(), nil)
			defer b.Close()
			b.IsCmdList = tc.ephemeralExport
			b.EphemeralExport = tc.ephemeralExport

			pkgDir := t.TempDir()
			src := filepath.Join(pkgDir, tc.goFile)
			if err := os.WriteFile(src, []byte("package p\n"), 0o600); err != nil {
				t.Fatal(err)
			}
			a := &Action{
				Mode: "build",
				Package: &load.Package{
					PackagePublic: load.PackagePublic{
						Name:       "p",
						ImportPath: "example.com/nocache/" + tc.name,
						Dir:        pkgDir,
						GoFiles:    []string{tc.goFile},
						Stale:      true,
					},
					Internal: load.PackageInternal{
						LogosEject: tc.logosEject,
						LogosNext:  tc.logosNext,
					},
				},
				Objdir: b.NewObjdir(),
			}
			if err := os.MkdirAll(a.Objdir, 0o700); err != nil {
				t.Fatal(err)
			}
			target := filepath.Join(a.Objdir, "_pkg_.a")
			a.actionID = cache.ActionID{1, 2, 3, byte(len(tc.name))}
			hashStr := buildid.HashToString(a.actionID)
			a.buildID = hashStr + "/" + hashStr
			archive := "!<arch>\n__.PKGDEF\ngo object " + cfg.Goos + " " + cfg.Goarch + "\nbuild id \"" + a.buildID + "\"\n"
			if err := os.WriteFile(target, []byte(archive), 0o600); err != nil {
				t.Fatal(err)
			}
			a.output = []byte("non-reusable diagnostic\n")

			if !b.logosSkipCacheStore(a) {
				t.Fatalf("logosSkipCacheStore(%s) = false, want true", tc.name)
			}
			if err := b.updateBuildID(a, target); err != nil {
				t.Fatalf("updateBuildID(%s): %v", tc.name, err)
			}
			if err := b.logosFinishCompiledSrcFiles(a, []string{src}, needBuild); err != nil {
				t.Fatalf("logosFinishCompiledSrcFiles(%s): %v", tc.name, err)
			}

			if a.cachedArchive != "" {
				t.Fatalf("cachedArchive = %q, want empty for non-reusable mode %s", a.cachedArchive, tc.name)
			}
			after := countCacheDataAndIndexFiles(t, cacheDir)
			if after != before {
				t.Fatalf("GOCACHE file count changed from %d to %d for non-reusable mode %s", before, after, tc.name)
			}
		})
	}

	// Explicit export listing (logos list -compiled -export: IsCmdList=true, NeedExport=true, EphemeralExport=false)
	// must persist the archive in GOCACHE so Package.Export remains valid after Builder.Close() deletes WorkDir.
	cacheDir := os.Getenv("GOCACHE")
	b := NewBuilder(t.TempDir(), nil)
	b.IsCmdList = true
	b.NeedExport = true
	b.EphemeralExport = false
	pkgDir := t.TempDir()
	src := filepath.Join(pkgDir, "p.lgo")
	if err := os.WriteFile(src, []byte("package p\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	a := &Action{
		Mode: "build",
		Package: &load.Package{
			PackagePublic: load.PackagePublic{
				Name:       "p",
				ImportPath: "example.com/explicit-export/p",
				Dir:        pkgDir,
				GoFiles:    []string{"p.lgo"},
				Stale:      true,
			},
			Internal: load.PackageInternal{
				LogosEject: true,
			},
		},
		Objdir: b.NewObjdir(),
	}
	if err := os.MkdirAll(a.Objdir, 0o700); err != nil {
		t.Fatal(err)
	}
	target := filepath.Join(a.Objdir, "_pkg_.a")
	a.actionID = cache.ActionID{9, 8, 7, 6}
	hashStr := buildid.HashToString(a.actionID)
	a.buildID = hashStr + "/" + hashStr
	archive := "!<arch>\n__.PKGDEF\ngo object " + cfg.Goos + " " + cfg.Goarch + "\nbuild id \"" + a.buildID + "\"\n"
	if err := os.WriteFile(target, []byte(archive), 0o600); err != nil {
		t.Fatal(err)
	}
	a.output = []byte{}
	if err := b.updateBuildID(a, target); err != nil {
		t.Fatalf("updateBuildID(explicit-export): %v", err)
	}
	if err := b.Close(); err != nil {
		t.Fatalf("Builder.Close: %v", err)
	}
	if a.Package.Export == "" || filepath.Dir(filepath.Dir(a.Package.Export)) != cacheDir {
		t.Fatalf("Package.Export = %q, want path inside GOCACHE %q", a.Package.Export, cacheDir)
	}
	if _, err := os.Stat(a.Package.Export); err != nil {
		t.Fatalf("Package.Export %q missing after Builder.Close: %v", a.Package.Export, err)
	}
}

func TestCompileAutoCleansIntermediateObjdir(t *testing.T) {
	origWork, origN := cfg.BuildWork, cfg.BuildN
	defer func() {
		cfg.BuildWork, cfg.BuildN = origWork, origN
	}()
	cfg.BuildWork = false
	cfg.BuildN = false

	b := NewBuilder(t.TempDir(), nil)
	defer b.Close()

	// Case 1: Archive was cached and no vet/cgo downstream trigger needs Objdir -> Objdir is auto-cleaned.
	aCached := &Action{
		Mode:          "build",
		Package:       &load.Package{PackagePublic: load.PackagePublic{Name: "p", ImportPath: "example.com/p"}},
		Objdir:        b.NewObjdir(),
		cachedArchive: filepath.Join(t.TempDir(), "cached.a"),
	}
	if err := os.MkdirAll(aCached.Objdir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(aCached.Objdir, "_pkg_.a"), []byte("temp"), 0o600); err != nil {
		t.Fatal(err)
	}
	b.logosFinalizeCompileTarget(aCached, filepath.Join(aCached.Objdir, "_pkg_.a"))
	if aCached.built != aCached.cachedArchive {
		t.Fatalf("a.built = %q, want cachedArchive %q", aCached.built, aCached.cachedArchive)
	}
	if _, err := os.Lstat(aCached.Objdir); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("intermediate Objdir %s still exists after cached compile: err=%v", aCached.Objdir, err)
	}

	// Case 2: Vet trigger depends on compile -> keep Objdir during compile, then auto-clean immediately after vet.
	aWithVet := &Action{
		Mode:          "build",
		Package:       &load.Package{PackagePublic: load.PackagePublic{Name: "q", ImportPath: "example.com/q"}},
		Objdir:        b.NewObjdir(),
		needVet:       true,
		cachedArchive: filepath.Join(t.TempDir(), "cached-q.a"),
	}
	vetTrigger := &Action{Mode: "vet", Package: aWithVet.Package, Objdir: aWithVet.Objdir, Deps: []*Action{aWithVet}}
	aWithVet.triggers = []*Action{vetTrigger}
	if err := os.MkdirAll(aWithVet.Objdir, 0o700); err != nil {
		t.Fatal(err)
	}
	b.logosFinalizeCompileTarget(aWithVet, filepath.Join(aWithVet.Objdir, "_pkg_.a"))
	if _, err := os.Lstat(aWithVet.Objdir); err != nil {
		t.Fatalf("Objdir removed before vet trigger ran: %v", err)
	}
	// If vet.built still points inside Objdir (uncached vet.out), Objdir must stay intact for dependent vet actions.
	vetTrigger.built = filepath.Join(aWithVet.Objdir, "vet.out")
	b.logosAutoCleanAfterVet(vetTrigger)
	if _, err := os.Lstat(aWithVet.Objdir); err != nil {
		t.Fatalf("Objdir removed while vet.built still referenced Objdir/vet.out: %v", err)
	}
	// Once vet.built is repointed to GOCACHE, Objdir is auto-cleaned.
	vetTrigger.built = filepath.Join(t.TempDir(), "cached-vet.out")
	b.logosAutoCleanAfterVet(vetTrigger)
	if _, err := os.Lstat(aWithVet.Objdir); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("Objdir %s still exists after vet repointed to GOCACHE: err=%v", aWithVet.Objdir, err)
	}

	// Case 3: Coverage metadata (Internal.Cover.GenMeta) must retain Objdir across both compile and post-vet cleanup.
	aCover := &Action{
		Mode: "build",
		Package: &load.Package{
			PackagePublic: load.PackagePublic{Name: "cov", ImportPath: "example.com/cov"},
			Internal:      load.PackageInternal{Cover: load.CoverSetup{GenMeta: true}},
		},
		Objdir:        b.NewObjdir(),
		cachedArchive: filepath.Join(t.TempDir(), "cached-cov.a"),
	}
	if err := os.MkdirAll(aCover.Objdir, 0o700); err != nil {
		t.Fatal(err)
	}
	b.logosFinalizeCompileTarget(aCover, filepath.Join(aCover.Objdir, "_pkg_.a"))
	if _, err := os.Lstat(aCover.Objdir); err != nil {
		t.Fatalf("coverage GenMeta Objdir removed during compile finalize: %v", err)
	}
	vetCover := &Action{
		Mode:    "vet",
		Package: aCover.Package,
		Objdir:  aCover.Objdir,
		Deps:    []*Action{aCover},
		built:   filepath.Join(t.TempDir(), "cached-cov-vet.out"),
	}
	b.logosAutoCleanAfterVet(vetCover)
	if _, err := os.Lstat(aCover.Objdir); err != nil {
		t.Fatalf("coverage GenMeta Objdir removed during post-vet cleanup: %v", err)
	}
}

func TestLogosJSONDiagnosticsSharesStandardLibraryCacheKey(t *testing.T) {
	prevSettings := *settings.Current()
	nextSettings := prevSettings
	nextSettings.JSON = true
	settings.SetCurrent(&nextSettings)
	defer settings.SetCurrent(&prevSettings)

	stdGo := &Action{
		Mode: "build",
		Package: &load.Package{
			PackagePublic: load.PackagePublic{
				Name:       "fmt",
				ImportPath: "fmt",
				Standard:   true,
				GoFiles:    []string{"print.go"},
			},
		},
	}
	if logosUseJSONFlag(stdGo) {
		t.Fatal("logosUseJSONFlag(std plain Go package) = true, want false so std archives share GOCACHE across --json-diagnostics")
	}

	userGo := &Action{
		Mode: "build",
		Package: &load.Package{
			PackagePublic: load.PackagePublic{
				Name:       "app",
				ImportPath: "example.com/app",
				Standard:   false,
				GoFiles:    []string{"app.go"},
			},
		},
	}
	if !logosUseJSONFlag(userGo) {
		t.Fatal("logosUseJSONFlag(non-std user package) = false, want true when --json-diagnostics is enabled")
	}
}

func TestLinkOnlyVCSTestmainArchiveReuse(t *testing.T) {
	origToolchain, origLdBuildmode := cfg.BuildToolchainName, ldBuildmode
	defer func() {
		cfg.BuildToolchainName, ldBuildmode = origToolchain, origLdBuildmode
	}()
	cfg.BuildToolchainName = "gc"
	if ldBuildmode == "" {
		ldBuildmode = "exe"
	}

	testGo := []byte("package main\n")
	pmain := &load.Package{
		PackagePublic: load.PackagePublic{
			Name:       "main",
			ImportPath: "example.com/foo.test",
		},
		Internal: load.PackageInternal{
			TestmainGo:     &testGo,
			BuildInfo:      &debug.BuildInfo{Path: "example.com/foo", Settings: []debug.BuildSetting{{Key: "vcs.modified", Value: "true"}}},
			BuildInfoNoVCS: &debug.BuildInfo{Path: "example.com/foo"},
		},
	}
	if !linkOnlyVCS(pmain) {
		t.Fatal("linkOnlyVCS(pmain) = false, want true so gc testmain archives reuse across unrelated VCS dirty/commit changes")
	}
}

func TestLogosLintCacheHitSkipsCompilerAndCleansObjdir(t *testing.T) {
	if os.Getenv("GO_TEST_LOGOS_CACHE_CHILD") != "1" {
		runAutocleanCacheChild(t, "^TestLogosLintCacheHitSkipsCompilerAndCleansObjdir$")
		return
	}
	origToolchain, origBuildA, origBuildN := cfg.BuildToolchainName, cfg.BuildA, cfg.BuildN
	defer func() {
		cfg.BuildToolchainName, cfg.BuildA, cfg.BuildN = origToolchain, origBuildA, origBuildN
	}()
	cfg.BuildToolchainName = "gc"
	cfg.BuildA = false
	cfg.BuildN = false

	b := NewBuilder(t.TempDir(), nil)
	defer b.Close()

	pkgDir := t.TempDir()
	src := filepath.Join(pkgDir, "x.go")
	if err := os.WriteFile(src, []byte("package x\nfunc F() int { return 1 }\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	p := &load.Package{
		PackagePublic: load.PackagePublic{
			Name:       "x",
			ImportPath: "example.com/x",
			Dir:        pkgDir,
			GoFiles:    []string{"x.go"},
		},
		Internal: load.PackageInternal{
			LogosLint: []byte(`{"rules":{}}`),
		},
	}
	var replay bytes.Buffer
	a := &Action{
		Mode:    "lint",
		Package: p,
		Actor:   lintActor{},
		Objdir:  b.NewObjdir(),
	}
	a.sh = NewShell(b.WorkDir, &load.TextPrinter{Writer: &replay}).WithAction(a)

	key, _, ok := b.logosLintCacheKey(a)
	if !ok {
		t.Fatal("logosLintCacheKey returned ok=false")
	}
	rawDiag := []byte("x.go:1:1: warning: [style::demo] cached lint warning\n")
	wantReplay := []byte("# example.com/x\nx.go:1:1: warning: [style::demo] cached lint warning\n")
	if err := cache.PutBytes(cache.Default(), key, rawDiag); err != nil {
		t.Fatal(err)
	}

	if err := (lintActor{}).Act(b, context.Background(), a); err != nil {
		t.Fatalf("cached lintActor.Act failed: %v", err)
	}
	if !bytes.Equal(replay.Bytes(), wantReplay) {
		t.Fatalf("replayed lint diagnostics = %q, want %q", replay.Bytes(), wantReplay)
	}
	if _, err := os.Lstat(a.Objdir); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("cached lint created Objdir %s: err=%v", a.Objdir, err)
	}

	// Changing lint policy or package source inputs invalidates the lint cache key.
	p.Internal.LogosLint = []byte(`{"rules":{"demo":"deny"}}`)
	keyPolicy, _, ok2 := b.logosLintCacheKey(a)
	if !ok2 || keyPolicy == key {
		t.Fatalf("updated lint policy kept identical lint cache key %x (ok=%v)", keyPolicy, ok2)
	}
	p.Internal.LogosLint = []byte(`{"rules":{}}`)
	src2 := filepath.Join(pkgDir, "extra.go")
	if err := os.WriteFile(src2, []byte("package x\nfunc G() int { return 42 }\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	p.GoFiles = []string{"x.go", "extra.go"}
	keySrc, _, ok3 := b.logosLintCacheKey(a)
	if !ok3 || keySrc == key {
		t.Fatalf("updated GoFiles kept identical lint cache key %x (ok=%v)", keySrc, ok3)
	}
}
