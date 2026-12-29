// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !js && !wasip1

package list

import (
	"bytes"
	"encoding/json"
	"errors"
	"go/build"
	"internal/testenv"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"cmd/go/internal/cache"
	"cmd/go/internal/cfg"
	"cmd/go/internal/load"
	"cmd/go/internal/logos/settings"
	"cmd/go/internal/modinfo"
)

func TestLogosPersistLoweredZeroChurnAndMtimeRefresh(t *testing.T) {
	testenv.MustHaveExec(t)
	exe := testenv.Executable(t)

	if mode := os.Getenv("LOGOS_TEST_PERSIST_LOWERED_CHURN"); mode != "" {
		text := []byte("package churn\n\nconst V = 7\n")
		out, err := logosPersistLowered("example.com/churn", "churn.go", "/example/churn", text)
		if err != nil {
			t.Fatalf("first logosPersistLowered: %v", err)
		}
		info1, err := os.Lstat(out)
		if err != nil || !info1.Mode().IsRegular() {
			t.Fatalf("first stat(%s) = %v, %v", out, info1, err)
		}

		// Within 1 hour: reuse existing regular file without rewriting or touching mtime.
		recent := time.Now().Add(-5 * time.Minute).Truncate(time.Second)
		if err := os.Chtimes(out, recent, recent); err != nil {
			t.Fatal(err)
		}
		infoRecent, err := os.Lstat(out)
		if err != nil {
			t.Fatal(err)
		}
		out2, err := logosPersistLowered("example.com/churn", "churn.go", "/example/churn", text)
		if err != nil || out2 != out {
			t.Fatalf("second logosPersistLowered = (%q, %v), want (%q, nil)", out2, err, out)
		}
		info2, err := os.Lstat(out)
		if err != nil {
			t.Fatal(err)
		}
		if !os.SameFile(infoRecent, info2) {
			t.Fatal("logosPersistLowered replaced identical regular file inode on warm reuse")
		}
		if !info2.ModTime().Equal(infoRecent.ModTime()) {
			t.Fatalf("mtime updated within 1h interval: got %v, want %v", info2.ModTime(), infoRecent.ModTime())
		}

		// Older than 1 hour: keep same inode (no temp/rename) while refreshing mtime for Trim().
		stale := time.Now().Add(-2 * time.Hour).Truncate(time.Second)
		hashDir := filepath.Dir(out)
		if err := os.Chtimes(out, stale, stale); err != nil {
			t.Fatal(err)
		}
		if err := os.Chtimes(hashDir, stale, stale); err != nil {
			t.Fatal(err)
		}
		out3, err := logosPersistLowered("example.com/churn", "churn.go", "/example/churn", text)
		if err != nil || out3 != out {
			t.Fatalf("third logosPersistLowered = (%q, %v), want (%q, nil)", out3, err, out)
		}
		info3, err := os.Lstat(out)
		if err != nil {
			t.Fatal(err)
		}
		if !os.SameFile(info2, info3) {
			t.Fatal("logosPersistLowered replaced inode during hourly mtime refresh")
		}
		if !info3.ModTime().After(stale) {
			t.Fatalf("mtime not refreshed after >1h age: got %v, stale %v", info3.ModTime(), stale)
		}

		// Symlink pointing to same-size target must never be reused; replace with regular file.
		if err := os.Remove(out); err == nil {
			victim := filepath.Join(filepath.Dir(hashDir), "victim.go")
			if err := os.WriteFile(victim, text, 0o644); err != nil {
				t.Fatal(err)
			}
			if err := os.Symlink(victim, out); err == nil {
				if _, err := logosPersistLowered("example.com/churn", "churn.go", "/example/churn", text); err != nil {
					t.Fatalf("logosPersistLowered over symlink: %v", err)
				}
				info4, err := os.Lstat(out)
				if err != nil || !info4.Mode().IsRegular() {
					t.Fatalf("expected symlink to be replaced with regular file, got mode=%v err=%v", info4, err)
				}
			}
		}
		return
	}

	cmd := testenv.Command(t, exe, "-test.run=^TestLogosPersistLoweredZeroChurnAndMtimeRefresh$")
	env := slices.DeleteFunc(slices.Clone(os.Environ()), func(kv string) bool {
		return strings.HasPrefix(kv, "GOCACHE=") || strings.HasPrefix(kv, "LOGOS_TEST_PERSIST_LOWERED_CHURN=")
	})
	cmd.Env = append(env, "GOCACHE="+t.TempDir(), "LOGOS_TEST_PERSIST_LOWERED_CHURN=1")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("subprocess failed: %v\n%s", err, out)
	}
}

func TestLogosDirectHintsCompileEnvArenaAndTargetCPU(t *testing.T) {
	oldLogos := cfg.Logos
	cfg.Logos = true
	t.Cleanup(func() { cfg.Logos = oldLogos })
	t.Setenv("GOAMD64", "")
	t.Setenv("GOARM64", "")

	modDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(modDir, "go.mod"), []byte("module example.com/arenahints\n\ngo 1.27\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	logosToml := "[build]\narena = true\ntarget_cpu = \"baseline\"\n"
	if err := os.WriteFile(filepath.Join(modDir, "logos.toml"), []byte(logosToml), 0o644); err != nil {
		t.Fatal(err)
	}
	pkgDir := filepath.Join(modDir, "sub")
	if err := os.MkdirAll(pkgDir, 0o755); err != nil {
		t.Fatal(err)
	}
	p := &load.Package{
		PackagePublic: load.PackagePublic{
			ImportPath: "example.com/arenahints/sub",
			Dir:        pkgDir,
			Module:     &modinfo.ModulePublic{Path: "example.com/arenahints", Dir: modDir},
		},
	}

	env, envKey, ok := logosDirectHintsCompileEnv(p)
	if !ok {
		t.Fatal("logosDirectHintsCompileEnv returned ok=false")
	}
	hasArena := false
	hasAMD64Baseline := false
	for _, kv := range env {
		if after, found := strings.CutPrefix(kv, "GOEXPERIMENT="); found && strings.Contains(after, "logosarena") {
			hasArena = true
		}
		if kv == "GOAMD64=v1" {
			hasAMD64Baseline = true
		}
	}
	if !hasArena {
		t.Fatalf("direct compile env missing logosarena in GOEXPERIMENT: %v", env)
	}
	if !hasAMD64Baseline {
		t.Fatalf("direct compile env missing baseline GOAMD64=v1: %v", env)
	}
	if !strings.Contains(envKey, "logosarena") || !strings.Contains(envKey, `GOAMD64="v1"`) {
		t.Fatalf("envKey missing arena/GOAMD64 state: %s", envKey)
	}
}

func TestLogosHintsAndDiagsCacheReuseAndInvalidation(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX shell fake compiler test")
	}
	testenv.MustHaveExec(t)
	exe := testenv.Executable(t)

	if os.Getenv("LOGOS_TEST_HINTS_CACHE_SUBPROC") == "1" {
		runLogosHintsCacheSubproc(t)
		return
	}

	cmd := testenv.Command(t, exe, "-test.run=^TestLogosHintsAndDiagsCacheReuseAndInvalidation$")
	cacheDir := filepath.Join(t.TempDir(), "gocache")
	env := slices.DeleteFunc(slices.Clone(os.Environ()), func(kv string) bool {
		return strings.HasPrefix(kv, "GOCACHE=") || strings.HasPrefix(kv, "LOGOS_TEST_HINTS_CACHE_SUBPROC=")
	})
	cmd.Env = append(env, "GOCACHE="+cacheDir, "LOGOS_TEST_HINTS_CACHE_SUBPROC=1")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("subprocess failed: %v\n%s", err, out)
	}
}

func runLogosHintsCacheSubproc(t *testing.T) {
	t.Helper()
	if dc, ok := cache.Default().(*cache.DiskCache); ok {
		if _, _, err := dc.PutOptional(cache.ActionID{0xff}, bytes.NewReader([]byte("probe"))); errors.Is(err, cache.ErrSkipped) {
			t.Skipf("skipping optional cache reuse test on low-disk volume: %v", err)
		}
	}
	tmp := t.TempDir()
	fakeToolDir := filepath.Join(tmp, "tool")
	if err := os.MkdirAll(fakeToolDir, 0o755); err != nil {
		t.Fatal(err)
	}
	hitsFile := filepath.Join(tmp, "compile_hits")
	fakeCompile := filepath.Join(fakeToolDir, "compile")
	script := `#!/bin/sh
if [ "$1" = "-V=full" ]; then
  echo "compile version go1.27-logos-test buildID=fakecompile1"
  exit 0
fi
echo c >> "` + hitsFile + `"
hintsout=""
lintonly=0
for arg in "$@"; do
  case "$arg" in
    -logos.hintsout=*) hintsout="${arg#-logos.hintsout=}" ;;
    -logos.lintonly) lintonly=1 ;;
  esac
done
if [ -n "$hintsout" ]; then
  printf '{"version":"1","package":"example.com/p","files":[]}' > "$hintsout"
fi
if [ "$lintonly" = "1" ]; then
  printf '{"schema_version":"1.0","rule_id":"slop::test","severity":"warn","file":"p.go","message":"lint msg"}\n' >&2
fi
exit 0
`
	if err := os.WriteFile(fakeCompile, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}

	oldLogos := cfg.Logos
	oldToolDir := build.ToolDir
	oldExports := exportsOf
	oldOverlays := overlayReplaces
	oldSettings := settings.Current()
	cfg.Logos = true
	build.ToolDir = fakeToolDir
	logosHintsCompilerIDMemo = sync.Map{}
	settings.SetCurrent(&settings.Settings{Logos: true, JSON: true})
	t.Cleanup(func() {
		cfg.Logos = oldLogos
		build.ToolDir = oldToolDir
		exportsOf = oldExports
		overlayReplaces = oldOverlays
		settings.SetCurrent(oldSettings)
		logosHintsCompilerIDMemo = sync.Map{}
	})

	modDir := filepath.Join(tmp, "mod")
	if err := os.MkdirAll(modDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(modDir, "go.mod"), []byte("module example.com/p\n\ngo 1.27\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	srcFile := filepath.Join(modDir, "p.go")
	if err := os.WriteFile(srcFile, []byte("package p\n\nfunc F() int { return 1 }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	depArchive := filepath.Join(tmp, "dep.a")
	if err := os.WriteFile(depArchive, []byte("archive-v1"), 0o644); err != nil {
		t.Fatal(err)
	}
	exportsOf = map[string]string{"example.com/dep": depArchive}
	overlayReplaces = nil

	stage := filepath.Join(tmp, "stage")
	if err := os.MkdirAll(stage, 0o755); err != nil {
		t.Fatal(err)
	}

	pkg := &load.Package{
		PackagePublic: load.PackagePublic{
			Name:       "p",
			ImportPath: "example.com/p",
			Dir:        modDir,
			GoFiles:    []string{"p.go"},
			Imports:    []string{"example.com/dep"},
			Module:     &modinfo.ModulePublic{Path: "example.com/p", Dir: modDir},
		},
		Internal: load.PackageInternal{
			LogosLint: []byte(`{"groups":{"slop":"warn"}}`),
		},
	}

	countHits := func() int {
		t.Helper()
		b, err := os.ReadFile(hitsFile)
		if os.IsNotExist(err) {
			return 0
		}
		if err != nil {
			t.Fatal(err)
		}
		return bytes.Count(b, []byte("c\n"))
	}

	// 1. Cold run invokes compile directly once and caches hints + Go lint JSON diags.
	h1, d1 := logosHintsAndDiags(pkg, stage)
	if countHits() != 1 || len(h1) == 0 || len(d1) != 1 {
		t.Fatalf("cold run: hits=%d hints=%s diags=%v", countHits(), h1, d1)
	}

	// 2. Warm run with identical inputs hits GOCACHE with 0 compiler spawns.
	h2, d2 := logosHintsAndDiags(pkg, stage)
	if countHits() != 1 {
		t.Fatalf("expected warm GOCACHE hit (1 total spawn), got %d spawns", countHits())
	}
	if !bytes.Equal(h1, h2) || len(d2) != 1 || !bytes.Equal(d1[0], d2[0]) {
		t.Fatalf("warm cache payload mismatch: got (%s, %s), want (%s, %s)", h2, d2, h1, d1)
	}

	// 3. Modifying source file invalidates cache.
	if err := os.WriteFile(srcFile, []byte("package p\n\nfunc F() int { return 2 }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	_, _ = logosHintsAndDiags(pkg, stage)
	if countHits() != 2 {
		t.Fatalf("expected source edit to invalidate cache (2 spawns), got %d", countHits())
	}

	// 4. Moving identical export archive bytes to a new $WORK path hits GOCACHE;
	// changing archive bytes invalidates cache.
	sameArchiveNewWorkPath := filepath.Join(tmp, "work2_dep.a")
	if err := os.WriteFile(sameArchiveNewWorkPath, []byte("archive-v1"), 0o644); err != nil {
		t.Fatal(err)
	}
	exportsOf["example.com/dep"] = sameArchiveNewWorkPath
	_, _ = logosHintsAndDiags(pkg, stage)
	if countHits() != 2 {
		t.Fatalf("expected identical export archive bytes at new $WORK path to hit GOCACHE (2 spawns), got %d", countHits())
	}

	if err := os.WriteFile(sameArchiveNewWorkPath, []byte("archive-v2-changed"), 0o644); err != nil {
		t.Fatal(err)
	}
	_, _ = logosHintsAndDiags(pkg, stage)
	if countHits() != 3 {
		t.Fatalf("expected changed export archive bytes to invalidate cache (3 spawns), got %d", countHits())
	}

	// 5. Changing lint policy invalidates cache.
	pkg.Internal.LogosLint = []byte(`{"groups":{"slop":"deny"}}`)
	_, _ = logosHintsAndDiags(pkg, stage)
	if countHits() != 4 {
		t.Fatalf("expected lint policy change to invalidate cache (4 spawns), got %d", countHits())
	}

	// 6. Changing GOCOMPILEDEBUG invalidates cache so debug/inlining settings cannot reuse stale hints.
	t.Setenv("GOCOMPILEDEBUG", "inlfuncswithclosures=0")
	_, _ = logosHintsAndDiags(pkg, stage)
	if countHits() != 5 {
		t.Fatalf("expected GOCOMPILEDEBUG change to invalidate cache (5 spawns), got %d", countHits())
	}

	// 7. Overlay-replaced buffer bypasses GOCACHE so ephemeral overlay paths never pollute GOCACHE.
	overlayFile := filepath.Join(tmp, "overlay_p.go")
	if err := os.WriteFile(overlayFile, []byte("package p\n\nfunc F() int { return 3 }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	overlayReplaces = map[string]string{srcFile: overlayFile}
	_, _ = logosHintsAndDiags(pkg, stage)
	_, _ = logosHintsAndDiags(pkg, stage)
	if countHits() != 7 {
		t.Fatalf("expected overlay buffer runs to bypass GOCACHE (7 spawns), got %d", countHits())
	}
	var parsed map[string]any
	if err := json.Unmarshal(h2, &parsed); err != nil {
		t.Fatalf("unmarshal cached hints JSON: %v", err)
	}
}

func BenchmarkLogosReusePersistedLowered(b *testing.B) {
	dir := b.TempDir()
	out := filepath.Join(dir, "example.go")
	text := bytes.Repeat([]byte("// lowered LoGOs line\nvar _ = 1\n"), 64)
	if err := os.WriteFile(out, text, 0o644); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		if !logosReusePersistedLowered(dir, out, text) {
			b.Fatal("expected reuse hit")
		}
	}
}
