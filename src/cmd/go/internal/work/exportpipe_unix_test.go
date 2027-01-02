// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !cmd_go_bootstrap && unix

package work

import (
	"errors"
	"io"
	"os"
	"testing"
)

func TestExportPipeCloseSentinel(t *testing.T) {
	objdir := t.TempDir()
	ep, err := newExportPipe(objdir)
	if err != nil {
		t.Fatalf("newExportPipe(%q): %v", objdir, err)
	}

	// Keep a second reader open so the FIFO buffer outlives ep.r.Close.
	extraR, err := os.Open(ep.name())
	if err != nil {
		ep.close()
		t.Fatalf("os.Open(%q): %v", ep.name(), err)
	}
	defer extraR.Close()

	ep.close()

	var b [1]byte
	n, err := extraR.Read(b[:])
	if err != nil || n != 1 {
		t.Fatalf("extraR.Read() after ep.close() = (%d, %v), want (1, nil)", n, err)
	}
	if b[0] != exportClosedByte {
		t.Fatalf("sentinel byte written by ep.close() = %#x, want %#x", b[0], exportClosedByte)
	}

	// Verify wait treats the sentinel byte as io.EOF while writers remain open.
	ep2, err := newExportPipe(objdir)
	if err != nil {
		t.Fatalf("newExportPipe(%q): %v", objdir, err)
	}
	defer ep2.close()

	if _, err := ep2.w.Write(b[:]); err != nil {
		t.Fatalf("ep2.w.Write(%#x): %v", b[0], err)
	}
	if err := ep2.wait(); !errors.Is(err, io.EOF) {
		t.Fatalf("ep2.wait() after writing %#x = %v, want io.EOF", b[0], err)
	}
}
