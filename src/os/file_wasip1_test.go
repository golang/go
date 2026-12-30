// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package os_test

import (
	"os"
	"path/filepath"
	"syscall"
	"testing"
)

func TestCopyOpenedFile(t *testing.T) {
	f, err := os.Create(filepath.Join(t.TempDir(), "file"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	fd := f.PollFD().Copy()
	defer fd.Close()
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	var st syscall.Stat_t
	if err := syscall.Fstat(fd.Sysfd, &st); err != nil {
		t.Fatalf("Fstat on copied descriptor after closing the original: %v", err)
	}
}
