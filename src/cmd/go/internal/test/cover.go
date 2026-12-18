// Copyright 2017 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package test

import (
	"cmd/go/internal/base"
	"cmd/go/internal/cfg"
	"cmd/go/internal/work"
	"cmd/internal/robustio"
	"fmt"
	"internal/coverage"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

var coverMerge struct {
	f          *os.File
	sync.Mutex // for f.Write
}

// initCoverProfile initializes the test coverage profile.
// It must be run before any calls to mergeCoverProfile or closeCoverProfile.
// Using this function clears the profile in case it existed from a previous run,
// or in case it doesn't exist and the test is going to fail to create it (or not run).
func initCoverProfile() {
	if testCoverProfile == "" || testC {
		return
	}
	if !filepath.IsAbs(testCoverProfile) {
		testCoverProfile = filepath.Join(testOutputDir.getAbs(), testCoverProfile)
	}

	// No mutex - caller's responsibility to call with no racing goroutines.
	f, err := os.Create(testCoverProfile)
	if err != nil {
		base.Fatalf("%v", err)
	}
	_, err = fmt.Fprintf(f, "mode: %s\n", cfg.BuildCoverMode)
	if err != nil {
		base.Fatalf("%v", err)
	}
	coverMerge.f = f
}

// mergeCoverProfile merges file into the profile stored in testCoverProfile.
// Errors encountered are logged and cause a non-zero exit status.
func mergeCoverProfile(file string) {
	if coverMerge.f == nil {
		return
	}
	coverMerge.Lock()
	defer coverMerge.Unlock()

	expect := fmt.Sprintf("mode: %s\n", cfg.BuildCoverMode)
	buf := make([]byte, len(expect))
	r, err := os.Open(file)
	if err != nil {
		// Test did not create profile, which is OK.
		return
	}
	defer r.Close()

	n, err := io.ReadFull(r, buf)
	if n == 0 {
		return
	}
	if err != nil || string(buf) != expect {
		base.Errorf("test wrote malformed coverage profile %s: header %q, expected %q: %v", file, string(buf), expect, err)
		return
	}
	_, err = io.Copy(coverMerge.f, r)
	if err != nil {
		base.Errorf("saving coverage profile: %v", err)
		return
	}
}

func closeCoverProfile() {
	if coverMerge.f == nil {
		return
	}
	if err := coverMerge.f.Close(); err != nil {
		base.Errorf("closing coverage profile: %v", err)
	}
}

// testCoverDir is the directory, from the GOCOVERDIR environment variable,
// into which the coverage data files of the tests are copied. It is empty
// if the files are not copied.
var testCoverDir string

// initCoverDir sets testCoverDir. It must be run before any calls to
// copyCoverData or copyCoverFile.
func initCoverDir() {
	dir := os.Getenv("GOCOVERDIR")
	if dir == "" || !cfg.BuildCover || testC {
		return
	}
	// Test binaries run in the directories of their packages, so a relative
	// path is resolved once, against the directory of the go command.
	if !filepath.IsAbs(dir) {
		dir = filepath.Join(base.Cwd(), dir)
	}
	fi, err := os.Stat(dir)
	if err != nil {
		base.Fatalf("GOCOVERDIR: %v", err)
	}
	if !fi.IsDir() {
		base.Fatalf("GOCOVERDIR: %s is not a directory", dir)
	}
	testCoverDir = dir
}

// copyCoverData copies the coverage data files in directory dir, the
// meta-data and counter data files which a test binary and the programs
// it runs write, into testCoverDir.
func copyCoverData(sh *work.Shell, dir string) error {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return err
	}
	for _, e := range entries {
		name := e.Name()
		// Other files in dir, like temporary files of programs which
		// failed to write their coverage data, are not coverage data.
		if !strings.HasPrefix(name, coverage.MetaFilePref+".") && !strings.HasPrefix(name, coverage.CounterFilePref+".") {
			continue
		}
		if err := copyCoverFile(sh, filepath.Join(dir, name)); err != nil {
			return err
		}
	}
	return nil
}

// copyCoverFile copies the coverage data file src into testCoverDir under
// the same name. It replaces an existing file of that name atomically, so
// that tests which run in parallel never see a partially written file.
func copyCoverFile(sh *work.Shell, src string) error {
	name := filepath.Base(src)
	dst := filepath.Join(testCoverDir, name)
	if cfg.BuildN || cfg.BuildX {
		sh.ShowCmd("", "cp %s %s", src, dst)
		if cfg.BuildN {
			return nil
		}
	}
	data, err := os.ReadFile(src)
	if err != nil {
		return err
	}
	// Tests running in parallel can copy the same meta-data file.
	if sameFileContent(dst, data) {
		return nil
	}
	// Temporary files have names which coverage tools do not read.
	f, err := os.CreateTemp(testCoverDir, "tmp."+name+".*")
	if err != nil {
		return err
	}
	tmp := f.Name()
	_, err = f.Write(data)
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err == nil {
		err = robustio.Rename(tmp, dst)
	}
	if err != nil {
		os.Remove(tmp)
		// Another test may have replaced the file at the same time.
		if sameFileContent(dst, data) {
			return nil
		}
		return fmt.Errorf("writing coverage data file %s: %v", dst, err)
	}
	return nil
}

// sameFileContent reports whether the file at path exists and has
// content data.
func sameFileContent(path string, data []byte) bool {
	existing, err := os.ReadFile(path)
	return err == nil && string(existing) == string(data)
}
