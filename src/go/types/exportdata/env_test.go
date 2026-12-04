// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package exportdata_test

// This file defines the parts of the tests that depend on their
// environment, the standard library. The tests were copied from
// golang.org/x/tools/internal/exportdata; all test files other than
// this one are identical to the ones there, modulo the import path of
// the package under test.
//
// Two files there have no counterpart here: compile_test.go, which
// runs the go1.27 compiler directly, and main.go, which writes the
// golden files for TestCompatibility (see compat_test.go). The
// golden files are generated in x/tools and copied, along with the
// rest of testdata, into this package.

import (
	"fmt"
	"go/token"
	"go/types"
	"internal/testenv"
	"internal/txtar"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"unsafe"

	"go/types/exportdata"
)

// TestMain skips all tests on small machines, approximated as those
// with 32-bit pointers, as some of them (such as TestStd) load the
// export data of the entire standard library.
// (The x/tools counterpart uses testenv.ExitIfSmallMachine.)
//
// It also skips all tests on wasm, which has 64-bit pointers but
// similarly limited resources.
//
// TODO(adonovan): refine the check if needed, for example by skipping
// only the expensive tests (via a new seam), so that the cheap codec
// tests still run on 32-bit platforms.
func TestMain(m *testing.M) {
	if unsafe.Sizeof(uintptr(0)) < 8 {
		fmt.Fprintln(os.Stderr, "skipping test: 32-bit machines lack sufficient memory")
		os.Exit(0)
	}
	if runtime.GOARCH == "wasm" {
		fmt.Fprintln(os.Stderr, "skipping test: can't execve on wasm")
		os.Exit(0)
	}
	os.Exit(m.Run())
}

// needsGoTool skips the test if the go command is not available.
func needsGoTool(t testing.TB) {
	testenv.MustHaveExec(t)
	if _, err := testenv.GoTool(); err != nil {
		t.Skipf("skipping test: %v", err)
	}
}

// needsGoBuild skips the test if the go command cannot build packages.
func needsGoBuild(t testing.TB) { testenv.MustHaveGoBuild(t) }

// needsGo1Point skips the test if the Go version is older than 1.x.
// In the standard library, the go command is always the current one.
func needsGo1Point(t testing.TB, x int) {}

// needsGOROOTDir skips the test if GOROOT/dir does not exist.
func needsGOROOTDir(t *testing.T, dir string) {
	t.Helper()
	if _, err := os.Stat(filepath.Join(testenv.GOROOT(t), dir)); err != nil {
		t.Skipf("skipping test: %v", err)
	}
}

// goTool returns the name of the go command.
func goTool() (string, error) { return testenv.GoTool() }

// parseTxtarFile parses the specified txtar archive.
func parseTxtarFile(filename string) (*txtar.Archive, error) { return txtar.ParseFile(filename) }

// stdTestPatterns returns the go list patterns of packages checked by
// TestStd, and the minimum expected number of packages.
func stdTestPatterns() ([]string, int) {
	// At the time of writing, 'GOOS=plan9 go list std | wc -l' reports 465;
	// most other platforms have more.
	return []string{"std"}, 400
}

// readExportFile reads the export data file produced by "go list
// -export" for the package of the specified path.
//
// Since go1.28, go list -export produces indexed export data,
// which is decoded by the package under test.
func readExportFile(t *testing.T, fset *token.FileSet, imports map[string]*types.Package, path, filename string) *types.Package {
	t.Helper()
	if filename == "" {
		t.Fatalf("no export data for %s", path)
	}
	data, err := os.ReadFile(filename)
	if err != nil {
		t.Fatal(err)
	}
	pkg, err := exportdata.Decode(fset, path, data, exportdata.PackagesFromMap(imports), exportdata.DecodeOptions{})
	if err != nil {
		t.Fatalf("reading export data for %s: %v", path, err)
	}
	return pkg
}
