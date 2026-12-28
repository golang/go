// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestQuoteToolArg(t *testing.T) {
	tests := []struct {
		in      string
		want    string
		wantErr bool
	}{
		{in: "/usr/bin/gcc", want: "/usr/bin/gcc"},
		{in: `/opt/Compiler Suite/bin/gcc`, want: `'/opt/Compiler Suite/bin/gcc'`},
		{in: `/opt/bob's cc/gcc`, want: `"/opt/bob's cc/gcc"`},
		{in: `/opt/back\slash/my gcc`, want: `'/opt/back\slash/my gcc'`},
		{in: `/opt/both'and"/gcc`, wantErr: true},
	}
	for _, tc := range tests {
		got, err := quoteToolArg(tc.in)
		if tc.wantErr {
			if err == nil {
				t.Fatalf("quoteToolArg(%q) succeeded with %q, want error", tc.in, got)
			}
			continue
		}
		if err != nil {
			t.Fatalf("quoteToolArg(%q) unexpected error: %v", tc.in, err)
		}
		if got != tc.want {
			t.Fatalf("quoteToolArg(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestRunSpacedCompilerAndRelativeTempDirs(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("relink benchmark runs only on native Linux")
	}
	gcc, err := exec.LookPath("gcc")
	if err != nil {
		t.Skip("gcc not available on PATH")
	}

	root := t.TempDir()
	callerDir := filepath.Join(root, "caller")
	relTmp := filepath.Join(callerDir, "rel tmp")
	relGoTmp := filepath.Join(callerDir, "rel gotmp")
	ccDir := filepath.Join(callerDir, "Compiler Suite", "bin")
	for _, d := range []string{callerDir, relTmp, relGoTmp, ccDir} {
		if err := os.MkdirAll(d, 0755); err != nil {
			t.Fatal(err)
		}
	}
	spacedCC := filepath.Join(ccDir, "my gcc")
	if err := os.Symlink(gcc, spacedCC); err != nil {
		t.Fatal(err)
	}

	binDir := filepath.Join(callerDir, "Tool Bin")
	if err := os.MkdirAll(binDir, 0755); err != nil {
		t.Fatal(err)
	}
	binPath := filepath.Join(binDir, "relink bench")
	build := exec.Command("go", "build", "-o", binPath, ".")
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("go build relink binary: %v\n%s", err, out)
	}

	cmd := exec.Command(binPath, "-n", "1", "-cc", filepath.Join("Compiler Suite", "bin", "my gcc"))
	cmd.Dir = callerDir
	cmd.Env = withEnv(os.Environ(), "TMPDIR=rel tmp", "GOTMPDIR=rel gotmp")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("relink failed with spaced -cc and relative TMPDIR/GOTMPDIR: %v\n%s", err, out)
	}
	if !strings.Contains(string(out), "1,traced,") {
		t.Fatalf("expected traced measurement row in output, got:\n%s", out)
	}
}
