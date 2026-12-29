// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package work

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

func TestLogosGccToolIDDiskCacheHitAndInvalidation(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX shell wrapper test")
	}
	tmp := t.TempDir()
	t.Setenv("GOCACHE", filepath.Join(tmp, "gocache"))

	binDir := filepath.Join(tmp, "prefix", "bin")
	libexecDir := filepath.Join(tmp, "prefix", "libexec")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(libexecDir, 0o755); err != nil {
		t.Fatal(err)
	}
	fakeCC1 := filepath.Join(libexecDir, "cc1")
	if err := os.WriteFile(fakeCC1, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	hitsFile := filepath.Join(tmp, "hits")
	fakeCC := filepath.Join(binDir, "fake-cc")
	script := "#!/bin/sh\necho x >> " + hitsFile + "\necho 'gcc version 14.2.0 (LoGOs test)' >&2\necho ' \"" + fakeCC1 + "\" -quiet -' >&2\nexit 0\n"
	if err := os.WriteFile(fakeCC, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}

	b1 := NewBuilder(filepath.Join(tmp, "w1"), nil)
	t.Cleanup(func() { b1.Close() })
	id1, exe1, err := b1.gccToolIDArgs([]string{fakeCC, "-m64"}, "c")
	if err != nil {
		t.Fatalf("b1.gccToolIDArgs: %v", err)
	}

	// Fresh Builder in a separate instance/workdir must hit disk cache without spawning fake-cc again.
	b2 := NewBuilder(filepath.Join(tmp, "w2"), nil)
	t.Cleanup(func() { b2.Close() })
	id2, exe2, err := b2.gccToolIDArgs([]string{fakeCC, "-m64"}, "c")
	if err != nil {
		t.Fatalf("b2.gccToolIDArgs: %v", err)
	}
	if id1 != id2 || exe1 != exe2 {
		t.Fatalf("cache mismatch: (%q, %q) vs (%q, %q)", id1, exe1, id2, exe2)
	}
	hits, err := os.ReadFile(hitsFile)
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) != 2 { // "x\n" = 1 invocation
		t.Fatalf("expected 1 driver spawn across 2 Builders, got %d bytes (%q)", len(hits), hits)
	}

	// Updating the underlying cc1 binary without touching fake-cc must invalidate the disk cache.
	futureCC1 := time.Now().Add(2 * time.Second)
	if err := os.Chtimes(fakeCC1, futureCC1, futureCC1); err != nil {
		t.Fatal(err)
	}
	bCC1 := NewBuilder(filepath.Join(tmp, "w_cc1"), nil)
	t.Cleanup(func() { bCC1.Close() })
	if _, _, err := bCC1.gccToolIDArgs([]string{fakeCC, "-m64"}, "c"); err != nil {
		t.Fatalf("bCC1.gccToolIDArgs: %v", err)
	}
	hitsAfterCC1, err := os.ReadFile(hitsFile)
	if err != nil || len(hitsAfterCC1) != 4 {
		t.Fatalf("expected cc1 mtime change to trigger re-probe (4 bytes), got %d bytes (err=%v)", len(hitsAfterCC1), err)
	}

	// Modifying the compiler driver binary mtime/content must also invalidate the disk cache.
	future := futureCC1.Add(2 * time.Second)
	script2 := "#!/bin/sh\necho x >> " + hitsFile + "\necho 'gcc version 15.1.0 (LoGOs test)' >&2\necho ' \"" + fakeCC1 + "\" -quiet -' >&2\nexit 0\n"
	if err := os.WriteFile(fakeCC, []byte(script2), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(fakeCC, future, future); err != nil {
		t.Fatal(err)
	}

	b3 := NewBuilder(filepath.Join(tmp, "w3"), nil)
	t.Cleanup(func() { b3.Close() })
	id3, _, err := b3.gccToolIDArgs([]string{fakeCC, "-m64"}, "c")
	if err != nil {
		t.Fatalf("b3.gccToolIDArgs: %v", err)
	}
	if id3 == id1 {
		t.Fatalf("expected updated compiler ID after binary update, still got %q", id3)
	}
}

func TestLogosGccToolIDBypassesToolchainSelectionShim(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX shell wrapper test")
	}
	tmp := t.TempDir()
	t.Setenv("GOCACHE", filepath.Join(tmp, "gocache"))

	tc17Dir := filepath.Join(tmp, "toolchains", "6.2.4", "usr", "bin")
	tc21Dir := filepath.Join(tmp, "toolchains", "6.3.1", "usr", "bin")
	shimBinDir := filepath.Join(tmp, "selector", "bin")
	for _, d := range []string{tc17Dir, tc21Dir, shimBinDir} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	clang17 := filepath.Join(tc17Dir, "clang-17")
	clang21 := filepath.Join(tc21Dir, "clang-21")
	for _, bin := range []string{clang17, clang21} {
		if err := os.WriteFile(bin, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
			t.Fatal(err)
		}
	}

	// Simulate a cwd/.swift-version toolchain-selection shim whose own executable metadata never changes.
	versionFile := filepath.Join(tmp, ".swift-version")
	if err := os.WriteFile(versionFile, []byte("6.2.4\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	shimClang := filepath.Join(shimBinDir, "clang")
	shimScript := `#!/bin/sh
ver=$(cat "` + versionFile + `")
if [ "$ver" = "6.2.4" ]; then
  echo "Swift clang version 17.0.0" >&2
  echo "InstalledDir: ` + tc17Dir + `" >&2
  echo ' "` + clang17 + `" "-cc1" "-x" "c" "-"' >&2
else
  echo "Swift clang version 21.0.0" >&2
  echo "InstalledDir: ` + tc21Dir + `" >&2
  echo ' "` + clang21 + `" "-cc1" "-x" "c" "-"' >&2
fi
exit 0
`
	if err := os.WriteFile(shimClang, []byte(shimScript), 0o755); err != nil {
		t.Fatal(err)
	}

	b1 := NewBuilder(filepath.Join(tmp, "w1"), nil)
	t.Cleanup(func() { b1.Close() })
	id1, _, err := b1.gccToolIDArgs([]string{shimClang}, "c")
	if err != nil {
		t.Fatalf("b1.gccToolIDArgs: %v", err)
	}

	// Switch .swift-version without modifying shimClang, clang17, clang21, or env vars.
	if err := os.WriteFile(versionFile, []byte("6.3.1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	b2 := NewBuilder(filepath.Join(tmp, "w2"), nil)
	t.Cleanup(func() { b2.Close() })
	id2, _, err := b2.gccToolIDArgs([]string{shimClang}, "c")
	if err != nil {
		t.Fatalf("b2.gccToolIDArgs: %v", err)
	}
	if id1 == id2 {
		t.Fatalf("toolchain-selection shim cached stale compiler ID across .swift-version change: %q", id2)
	}
}

func TestLogosGccToolIDDiskSelfHealingUnlinkAndMtimeRefresh(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX shell wrapper test")
	}
	tmp := t.TempDir()
	cacheRoot := filepath.Join(tmp, "gocache")
	t.Setenv("GOCACHE", cacheRoot)

	binDir := filepath.Join(tmp, "prefix", "bin")
	libexecDir := filepath.Join(tmp, "prefix", "libexec")
	for _, d := range []string{binDir, libexecDir} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	fakeCC1 := filepath.Join(libexecDir, "cc1")
	if err := os.WriteFile(fakeCC1, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	fakeCC := filepath.Join(binDir, "fake-cc")
	script := "#!/bin/sh\necho 'gcc version 14.2.0' >&2\necho ' \"" + fakeCC1 + "\" -quiet -' >&2\nexit 0\n"
	if err := os.WriteFile(fakeCC, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}

	b1 := NewBuilder(filepath.Join(tmp, "w1"), nil)
	t.Cleanup(func() { b1.Close() })
	if _, _, err := b1.gccToolIDArgs([]string{fakeCC}, "c"); err != nil {
		t.Fatal(err)
	}

	probeDir := filepath.Join(cacheRoot, logosGccIDCacheDir)
	entries, err := os.ReadDir(probeDir)
	if err != nil || len(entries) != 1 {
		t.Fatalf("ReadDir(%s) = %v, %v; want 1 entry", probeDir, entries, err)
	}
	entryPath := filepath.Join(probeDir, entries[0].Name())

	// Backdate entry >1 hour; next disk hit must refresh its mtime so Trim() retains it.
	old := time.Now().Add(-2 * time.Hour).Truncate(time.Second)
	if err := os.Chtimes(entryPath, old, old); err != nil {
		t.Fatal(err)
	}
	b2 := NewBuilder(filepath.Join(tmp, "w2"), nil)
	t.Cleanup(func() { b2.Close() })
	if _, _, err := b2.gccToolIDArgs([]string{fakeCC}, "c"); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(entryPath)
	if err != nil {
		t.Fatal(err)
	}
	if !info.ModTime().After(old) {
		t.Fatalf("expected disk hit on >1h entry to refresh mtime: got %v, old %v", info.ModTime(), old)
	}

	var memKey string
	for k := range b1.gccToolIDCache {
		if !strings.HasSuffix(k, ".exe") {
			memKey = k
			break
		}
	}
	diskP, _ := logosGccIDDiskPath(b2, memKey, []string{fakeCC}, "c")
	if diskP == "" {
		t.Fatal("logosGccIDDiskPath returned empty path")
	}
	if err := os.WriteFile(diskP, []byte("{corrupt-json"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, ok := logosLoadGccToolIDDisk(b2, memKey, []string{fakeCC}, "c"); ok {
		t.Fatal("corrupt disk entry unexpectedly hit")
	}
	if _, err := os.Lstat(diskP); !os.IsNotExist(err) {
		t.Fatalf("corrupt gccid cache file survived invalidation: err=%v", err)
	}

	// Repopulate, then invalidate cc1 backend; logosLoadGccToolIDDisk must unlink diskP immediately.
	b3 := NewBuilder(filepath.Join(tmp, "w3"), nil)
	t.Cleanup(func() { b3.Close() })
	if _, _, err := b3.gccToolIDArgs([]string{fakeCC}, "c"); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Lstat(diskP); err != nil {
		t.Fatalf("expected repopulated diskP %s: %v", diskP, err)
	}
	future := time.Now().Add(5 * time.Second)
	if err := os.Chtimes(fakeCC1, future, future); err != nil {
		t.Fatal(err)
	}
	if _, _, ok := logosLoadGccToolIDDisk(b3, memKey, []string{fakeCC}, "c"); ok {
		t.Fatal("stale backend entry unexpectedly hit")
	}
	if _, err := os.Lstat(diskP); !os.IsNotExist(err) {
		t.Fatalf("invalidated gccid cache file survived backend update: err=%v", err)
	}
}
