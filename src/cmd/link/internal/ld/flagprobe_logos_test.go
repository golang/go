// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ld

import (
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"testing"
	"time"

	"cmd/internal/sys"
)

func TestLogosLinkerFlagSupportedPersistentCache(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX wrapper test")
	}
	tmp := t.TempDir()
	t.Setenv("GOCACHE", filepath.Join(tmp, "gocache"))
	oldTmp := *flagTmpdir
	*flagTmpdir = filepath.Join(tmp, "linktmp")
	if err := os.MkdirAll(*flagTmpdir, 0o755); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		*flagTmpdir = oldTmp
		createTrivialCOnce = sync.Once{}
		logosDriverProgMemo = sync.Map{}
	})
	createTrivialCOnce = sync.Once{}
	logosDriverProgMemo = sync.Map{}

	fakeBFD := filepath.Join(tmp, "fake-ld.bfd")
	fakeGold := filepath.Join(tmp, "fake-ld.gold")
	fakeLLD := filepath.Join(tmp, "fake-ld.lld")
	for _, bin := range []string{fakeBFD, fakeGold, fakeLLD} {
		if err := os.WriteFile(bin, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	// Simulate a Clang driver configured to default to ld.gold even though --print-prog-name=ld returns BFD ld.
	ldLink := filepath.Join(tmp, "ld.selected")
	if err := os.Symlink(fakeGold, ldLink); err != nil {
		t.Fatal(err)
	}

	hitsFile := filepath.Join(tmp, "probe_hits")
	fakeCC := filepath.Join(tmp, "fake-ld-cc")
	script := `#!/bin/sh
is_dry=0
sel="` + ldLink + `"
for arg in "$@"; do
  case "$arg" in
    --print-prog-name=ld) echo "` + fakeBFD + `"; exit 0 ;;
    -fuse-ld=lld) sel="` + fakeLLD + `" ;;
    '-###') is_dry=1 ;;
  esac
done
if [ "$is_dry" = "1" ]; then
  echo ' "` + fakeCC + `" "-cc1" "-x" "c"' >&2
  echo " \"$sel\" -m elf_x86_64" >&2
  exit 0
fi
echo p >> ` + hitsFile + `
for arg in "$@"; do
  case "$arg" in
    -Qunused-arguments) echo "gcc: error: unrecognized command-line option '-Qunused-arguments'" >&2; exit 1 ;;
    -Wl,--bad-flag) echo "ld: unrecognized option '--bad-flag'" >&2; exit 1 ;;
  esac
done
exit 0
`
	if err := os.WriteFile(fakeCC, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}

	okFlags := []string{"-Wl,-z,now", "-Wl,-z,nocopyreloc", "-fuse-ld=lld", "-Wl,--build-id=0x1234", "-no-pie"}
	badFlags := []string{"-Qunused-arguments", "-Wl,--bad-flag"}

	t0 := time.Now()
	for _, f := range okFlags {
		if !logosLinkerFlagSupported(sys.ArchAMD64, []string{fakeCC}, "", f) {
			t.Fatalf("cold probe %s unexpectedly false", f)
		}
	}
	for _, f := range badFlags {
		if logosLinkerFlagSupported(sys.ArchAMD64, []string{fakeCC}, "", f) {
			t.Fatalf("cold negative probe %s unexpectedly true", f)
		}
	}
	coldDur := time.Since(t0)

	t1 := time.Now()
	for _, f := range okFlags {
		if !logosLinkerFlagSupported(sys.ArchAMD64, []string{fakeCC}, "", f) {
			t.Fatalf("warm probe %s unexpectedly false", f)
		}
	}
	for _, f := range badFlags {
		if logosLinkerFlagSupported(sys.ArchAMD64, []string{fakeCC}, "", f) {
			t.Fatalf("warm negative probe %s unexpectedly true", f)
		}
	}
	warmDur := time.Since(t1)

	hits, err := os.ReadFile(hitsFile)
	if err != nil {
		t.Fatal(err)
	}
	// 7 cold probe spawns (5 supported + 2 unsupported), 0 warm spawns => 7 lines ("p\n" * 7 = 14 bytes).
	if len(hits) != 14 {
		t.Fatalf("expected 7 cold spawns + 0 warm spawns (14 bytes), got %d bytes", len(hits))
	}

	// Updating driver mtime must invalidate cached probe results.
	future := time.Now().Add(2 * time.Second)
	if err := os.Chtimes(fakeCC, future, future); err != nil {
		t.Fatal(err)
	}
	if !logosLinkerFlagSupported(sys.ArchAMD64, []string{fakeCC}, "", "-no-pie") {
		t.Fatal("re-probed -no-pie unexpectedly false")
	}
	hits2, err := os.ReadFile(hitsFile)
	if err != nil {
		t.Fatal(err)
	}
	if len(hits2) != 16 {
		t.Fatalf("expected driver mtime change to trigger 1 new probe (16 bytes), got %d bytes", len(hits2))
	}

	// Updating the driver's configured default linker fakeGold (even though --print-prog-name=ld points to fakeBFD!)
	// must invalidate cached default probes without touching fakeCC or fakeBFD.
	future2 := future.Add(2 * time.Second)
	if err := os.Chtimes(fakeGold, future2, future2); err != nil {
		t.Fatal(err)
	}
	if !logosLinkerFlagSupported(sys.ArchAMD64, []string{fakeCC}, "", "-no-pie") {
		t.Fatal("re-probed -no-pie after configured default ld.gold update unexpectedly false")
	}
	hits3, err := os.ReadFile(hitsFile)
	if err != nil {
		t.Fatal(err)
	}
	if len(hits3) != 18 {
		t.Fatalf("expected configured default ld.gold mtime change to trigger 1 new probe (18 bytes), got %d bytes", len(hits3))
	}

	// Updating the -fuse-ld=lld binary (without touching fakeCC or fakeGold!) must invalidate -fuse-ld=lld probes.
	future3 := future2.Add(2 * time.Second)
	if err := os.Chtimes(fakeLLD, future3, future3); err != nil {
		t.Fatal(err)
	}
	if !logosLinkerFlagSupported(sys.ArchAMD64, []string{fakeCC}, "lld", "-Wl,--build-id=0x1234") {
		t.Fatal("cold -fuse-ld=lld probe unexpectedly false")
	}
	hitsBeforeWarm, _ := os.ReadFile(hitsFile)
	if !logosLinkerFlagSupported(sys.ArchAMD64, []string{fakeCC}, "lld", "-Wl,--build-id=0x1234") {
		t.Fatal("warm -fuse-ld=lld probe unexpectedly false")
	}
	hitsAfterWarm, _ := os.ReadFile(hitsFile)
	if len(hitsAfterWarm) != len(hitsBeforeWarm) {
		t.Fatalf("expected 0 warm spawns for -fuse-ld=lld, got %d -> %d", len(hitsBeforeWarm), len(hitsAfterWarm))
	}
	future4 := future3.Add(2 * time.Second)
	if err := os.Chtimes(fakeLLD, future4, future4); err != nil {
		t.Fatal(err)
	}
	if !logosLinkerFlagSupported(sys.ArchAMD64, []string{fakeCC}, "lld", "-Wl,--build-id=0x1234") {
		t.Fatal("re-probed -fuse-ld=lld after underlying lld update unexpectedly false")
	}
	hitsAfterLLDTouch, _ := os.ReadFile(hitsFile)
	if len(hitsAfterLLDTouch) != len(hitsAfterWarm)+2 {
		t.Fatalf("expected underlying lld mtime change to trigger 1 new probe, got %d -> %d", len(hitsAfterWarm), len(hitsAfterLLDTouch))
	}

	// Switching symlink target ld.selected -> fakeBFD without touching fakeCC must invalidate.
	_ = os.Remove(ldLink)
	if err := os.Symlink(fakeBFD, ldLink); err != nil {
		t.Fatal(err)
	}
	if !logosLinkerFlagSupported(sys.ArchAMD64, []string{fakeCC}, "", "-no-pie") {
		t.Fatal("re-probed -no-pie after ld symlink switch unexpectedly false")
	}
	hitsAfterSymlink, _ := os.ReadFile(hitsFile)
	if len(hitsAfterSymlink) != len(hitsAfterLLDTouch)+2 {
		t.Fatalf("expected ld symlink target switch to trigger 1 new probe, got %d -> %d", len(hitsAfterLLDTouch), len(hitsAfterSymlink))
	}

	t.Logf("7-flag (pos+neg) probe latency: cold=%v (7 spawns) -> warm=%v (0 spawns)", coldDur, warmDur)
}

func TestLogosLinkerFlagSupportedEarlierSearchWinner(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX wrapper test")
	}
	for _, source := range []string{"-B", "PATH"} {
		t.Run(source, func(t *testing.T) { testLogosEarlierSearchWinner(t, source) })
	}
}

func testLogosEarlierSearchWinner(t *testing.T, source string) {
	tmp, earlier, later := t.TempDir(), t.TempDir(), t.TempDir()
	t.Setenv("GOCACHE", filepath.Join(tmp, "gocache"))
	t.Setenv("COMPILER_PATH", "")
	oldTmp, oldFlags, oldExt := *flagTmpdir, ldflag, flagExtldflags
	t.Cleanup(func() {
		*flagTmpdir, ldflag, flagExtldflags = oldTmp, oldFlags, oldExt
		logosDriverProgMemo = sync.Map{}
	})
	*flagTmpdir, ldflag, flagExtldflags = tmp, nil, nil
	if source == "-B" {
		ldflag = []string{"-B" + earlier}
		t.Setenv("PATH", later)
	} else {
		t.Setenv("PATH", earlier+string(os.PathListSeparator)+later)
	}

	// The driver prints the absolute winner, not the search it used.
	driver := filepath.Join(tmp, "cc")
	hits := filepath.Join(tmp, "hits")
	t.Setenv("PROBE_HITS", hits)
	const script = `#!/bin/sh
sel=$(command -v ld) || exit 2
dry=0
for arg in "$@"; do
  case "$arg" in
    -B*) if [ -x "${arg#-B}/ld" ]; then sel="${arg#-B}/ld"; fi ;;
    --ld-path=*) sel="${arg#--ld-path=}" ;;
    '-###') dry=1 ;;
  esac
done
if [ "$dry" = 1 ]; then
  printf ' "%s" -m elf_x86_64\n' "$sel" >&2
  exit 0
fi
exec "$sel" "$@"
`
	if err := os.WriteFile(driver, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	const accept = "#!/bin/sh\nprintf a >> \"$PROBE_HITS\"\n"
	const reject = "#!/bin/sh\nprintf r >> \"$PROBE_HITS\"\necho \"ld: unrecognized option '--export-dynamic-symbol=main'\" >&2\nexit 1\n"
	oldLD, newLD := filepath.Join(later, "ld"), filepath.Join(earlier, "ld")
	if err := os.WriteFile(oldLD, []byte(accept), 0o755); err != nil {
		t.Fatal(err)
	}
	check := func(flag string, want bool, wantHits string) {
		t.Helper()
		if got := logosLinkerFlagSupported(sys.ArchAMD64, []string{driver}, "", flag); got != want {
			t.Fatalf("%s: supported = %v, want %v", flag, got, want)
		}
		if got, err := os.ReadFile(hits); err != nil || string(got) != wantHits {
			t.Fatalf("%s: linker probes = %q, want %q (err=%v)", flag, got, wantHits, err)
		}
	}
	const flag = "-Wl,--export-dynamic-symbol=main"
	check(flag, true, "a")
	check(flag, true, "a")
	check("--ld-path="+oldLD, true, "aa")

	// Leave the previous winner untouched. Both the disk result and
	// the in-process driver selection must notice the new linker.
	if err := os.WriteFile(newLD, []byte(reject), 0o755); err != nil {
		t.Fatal(err)
	}
	check(flag, false, "aar")
	check(flag, false, "aar")
	check("--ld-path="+oldLD, true, "aar")
	if err := os.WriteFile(newLD, []byte(accept), 0o755); err != nil {
		t.Fatal(err)
	}
	check(flag, true, "aara")
}

func TestLogosLinkerFlagSupportedTransientFailuresNotCached(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX wrapper test")
	}
	tmp := t.TempDir()
	t.Setenv("GOCACHE", filepath.Join(tmp, "gocache"))
	oldTmp := *flagTmpdir
	*flagTmpdir = filepath.Join(tmp, "linktmp")
	if err := os.MkdirAll(*flagTmpdir, 0o755); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		*flagTmpdir = oldTmp
		createTrivialCOnce = sync.Once{}
		logosDriverProgMemo = sync.Map{}
	})
	createTrivialCOnce = sync.Once{}
	logosDriverProgMemo = sync.Map{}

	fakeLD := filepath.Join(tmp, "fake-ld.bfd")
	if err := os.WriteFile(fakeLD, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	failModeFile := filepath.Join(tmp, "fail_mode")
	fakeCC := filepath.Join(tmp, "transient-cc")
	script := `#!/bin/sh
for arg in "$@"; do
  case "$arg" in
    '-###')
      echo " \"` + fakeLD + `\" -m elf_x86_64" >&2
      exit 0
      ;;
  esac
done
mode=""
if [ -f "` + failModeFile + `" ]; then
  mode=$(cat "` + failModeFile + `")
fi
case "$mode" in
  enospc)
    echo "ld: final link failed: No space left on device" >&2
    exit 1
    ;;
  otherflag)
    echo "ld: unrecognized option '--bad-extldflag'" >&2
    exit 1
    ;;
  silent)
    exit 1
    ;;
  killed)
    kill -9 $$
    ;;
esac
exit 0
`
	if err := os.WriteFile(fakeCC, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}

	for _, mode := range []string{"enospc", "otherflag", "silent", "killed"} {
		if err := os.WriteFile(failModeFile, []byte(mode), 0o644); err != nil {
			t.Fatal(err)
		}
		if logosLinkerFlagSupported(sys.ArchAMD64, []string{fakeCC}, "", "-no-pie") {
			t.Fatalf("expected failure during transient mode %q", mode)
		}
		if err := os.Remove(failModeFile); err != nil {
			t.Fatal(err)
		}
		if !logosLinkerFlagSupported(sys.ArchAMD64, []string{fakeCC}, "", "-no-pie") {
			t.Fatalf("transient mode %q poisoned persistent negative cache for -no-pie", mode)
		}
		if err := os.RemoveAll(filepath.Join(tmp, "gocache")); err != nil {
			t.Fatal(err)
		}
	}

	// Verify bypass when underlying linker identity cannot be established from driver link command.
	opaqueHits := filepath.Join(tmp, "opaque_hits")
	opaqueCC := filepath.Join(tmp, "opaque-cc")
	opaqueScript := `#!/bin/sh
for arg in "$@"; do
  case "$arg" in
    '-###') exit 1 ;;
  esac
done
echo x >> "` + opaqueHits + `"
exit 0
`
	if err := os.WriteFile(opaqueCC, []byte(opaqueScript), 0o755); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 2; i++ {
		if !logosLinkerFlagSupported(sys.ArchAMD64, []string{opaqueCC}, "", "-no-pie") {
			t.Fatal("opaqueCC probe unexpectedly false")
		}
	}
	rawHits, err := os.ReadFile(opaqueHits)
	if err != nil || len(rawHits) != 4 {
		t.Fatalf("expected unresolvable underlying linker to bypass persistent caching (2 spawns = 4 bytes), got %d bytes (err=%v)", len(rawHits), err)
	}
}

func TestLogosLinkerFlagSupportedSymlinkedTargetDrivers(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX symlink wrapper test")
	}
	tmp := t.TempDir()
	t.Setenv("GOCACHE", filepath.Join(tmp, "gocache"))
	oldTmp := *flagTmpdir
	*flagTmpdir = filepath.Join(tmp, "linktmp")
	if err := os.MkdirAll(*flagTmpdir, 0o755); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		*flagTmpdir = oldTmp
		createTrivialCOnce = sync.Once{}
		logosDriverProgMemo = sync.Map{}
	})
	createTrivialCOnce = sync.Once{}
	logosDriverProgMemo = sync.Map{}

	elfLD := filepath.Join(tmp, "ld.lld")
	coffLD := filepath.Join(tmp, "x86_64-w64-mingw32-ld")
	for _, bin := range []string{elfLD, coffLD} {
		if err := os.WriteFile(bin, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
			t.Fatal(err)
		}
	}

	sharedClang := filepath.Join(tmp, "clang-17")
	script := `#!/bin/sh
invoked="$(basename "$0")"
is_dry=0
for arg in "$@"; do
  case "$arg" in
    '-###') is_dry=1 ;;
  esac
done
if [ "$is_dry" = "1" ]; then
  echo ' "` + sharedClang + `" "-cc1" "-x" "c"' >&2
  case "$invoked" in
    *mingw32*) echo ' "` + coffLD + `" "-m" "i386pep"' >&2 ;;
    *) echo ' "` + elfLD + `" "-m" "elf_x86_64"' >&2 ;;
  esac
  exit 0
fi
case "$invoked" in
  *mingw32*)
    for arg in "$@"; do
      case "$arg" in
        *--build-id=*)
          echo "ld: unrecognized option '--build-id=0x1234567890abcdef'" >&2
          exit 1
          ;;
      esac
    done
    ;;
esac
exit 0
`
	if err := os.WriteFile(sharedClang, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}

	linuxClang := filepath.Join(tmp, "x86_64-linux-gnu-clang")
	mingwClang := filepath.Join(tmp, "x86_64-w64-mingw32-clang")
	if err := os.Symlink(sharedClang, linuxClang); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(sharedClang, mingwClang); err != nil {
		t.Fatal(err)
	}

	const probeFlag = "-Wl,--build-id=0x1234567890abcdef"
	if !logosLinkerFlagSupported(sys.ArchAMD64, []string{linuxClang}, "", probeFlag) {
		t.Fatal("expected linux target-prefixed clang symlink to accept --build-id")
	}
	if logosLinkerFlagSupported(sys.ArchAMD64, []string{mingwClang}, "", probeFlag) {
		t.Fatal("mingw target-prefixed clang symlink reused cached flag result from linux symlink sharing driverReal")
	}

	// Also verify PATH-based bare driver names sharing driverReal do not collide.
	t.Setenv("PATH", tmp+string(os.PathListSeparator)+os.Getenv("PATH"))
	if !logosLinkerFlagSupported(sys.ArchAMD64, []string{"x86_64-linux-gnu-clang"}, "", probeFlag) {
		t.Fatal("expected bare linux target-prefixed clang to accept --build-id")
	}
	if logosLinkerFlagSupported(sys.ArchAMD64, []string{"x86_64-w64-mingw32-clang"}, "", probeFlag) {
		t.Fatal("bare mingw target-prefixed clang reused cached flag result from bare linux symlink")
	}
}

func TestLogosLinkerFlagSupportedSelfHealingUnlinkAndMtimeRefresh(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX wrapper test")
	}
	tmp := t.TempDir()
	cacheRoot := filepath.Join(tmp, "gocache")
	t.Setenv("GOCACHE", cacheRoot)
	oldTmp := *flagTmpdir
	*flagTmpdir = filepath.Join(tmp, "linktmp")
	if err := os.MkdirAll(*flagTmpdir, 0o755); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		*flagTmpdir = oldTmp
		createTrivialCOnce = sync.Once{}
		logosDriverProgMemo = sync.Map{}
	})
	createTrivialCOnce = sync.Once{}
	logosDriverProgMemo = sync.Map{}

	fakeLD := filepath.Join(tmp, "fake-ld")
	if err := os.WriteFile(fakeLD, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	failFile := filepath.Join(tmp, "transient_fail")
	fakeCC := filepath.Join(tmp, "fake-cc")
	script := `#!/bin/sh
for arg in "$@"; do
  case "$arg" in
    '-###')
      echo ' "` + fakeLD + `" -m elf_x86_64' >&2
      exit 0
      ;;
  esac
done
if [ -f "` + failFile + `" ]; then
  echo "ld: No space left on device" >&2
  exit 1
fi
exit 0
`
	if err := os.WriteFile(fakeCC, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}

	if !logosLinkerFlagSupported(sys.ArchAMD64, []string{fakeCC}, "", "-no-pie") {
		t.Fatal("cold -no-pie unexpectedly false")
	}
	probeDir := filepath.Join(cacheRoot, logosProbeCacheVersion)
	entries, err := os.ReadDir(probeDir)
	if err != nil || len(entries) != 1 {
		t.Fatalf("ReadDir(%s) = %v, %v; want 1 entry", probeDir, entries, err)
	}
	entryPath := filepath.Join(probeDir, entries[0].Name())

	// Backdate >1h and confirm warm hit refreshes mtime so Trim() retains active entries.
	old := time.Now().Add(-2 * time.Hour).Truncate(time.Second)
	if err := os.Chtimes(entryPath, old, old); err != nil {
		t.Fatal(err)
	}
	if !logosLinkerFlagSupported(sys.ArchAMD64, []string{fakeCC}, "", "-no-pie") {
		t.Fatal("warm -no-pie unexpectedly false")
	}
	info, err := os.Stat(entryPath)
	if err != nil {
		t.Fatal(err)
	}
	if !info.ModTime().After(old) {
		t.Fatalf("expected warm probe hit on >1h entry to refresh mtime: got %v, old %v", info.ModTime(), old)
	}

	// Update underlying fakeLD mtime AND arm transient ENOSPC failure so no replacement is written;
	// the invalidated entry MUST be unlinked immediately instead of lingering on disk.
	if err := os.WriteFile(failFile, []byte("1"), 0o644); err != nil {
		t.Fatal(err)
	}
	future := time.Now().Add(5 * time.Second)
	if err := os.Chtimes(fakeLD, future, future); err != nil {
		t.Fatal(err)
	}
	if logosLinkerFlagSupported(sys.ArchAMD64, []string{fakeCC}, "", "-no-pie") {
		t.Fatal("expected transient failure after ld invalidation")
	}
	if _, err := os.Lstat(entryPath); !os.IsNotExist(err) {
		t.Fatalf("permanently invalidated linkprobe entry survived lookup: err=%v", err)
	}
}
