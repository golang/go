// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package mips

import (
	"bytes"
	"internal/testenv"
	"os"
	"path/filepath"
	"testing"
)

func TestNoFrameNonLeaf(t *testing.T) {
	testenv.MustHaveGoBuild(t)

	dir := t.TempDir()
	tmpfile := filepath.Join(dir, "noframe.s")
	src := "TEXT foo(SB), 512, $0-0\n\tCALL bar(SB)\n\tRET\n"
	if err := os.WriteFile(tmpfile, []byte(src), 0644); err != nil {
		t.Fatalf("Failed to write file: %v", err)
	}

	for _, goarch := range []string{"mips", "mips64"} {
		cmd := testenv.Command(t, testenv.GoToolPath(t), "tool", "asm", "-S", "-o", filepath.Join(dir, goarch+".o"), tmpfile)
		cmd.Env = append(os.Environ(), "GOARCH="+goarch, "GOOS=linux")
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("%s asm failed: %v\n%s", goarch, err, out)
		}
		callIdx := bytes.Index(out, []byte("CALL\tbar(SB)"))
		jmpIdx := bytes.Index(out, []byte("JMP\t(R31)"))
		if callIdx < 0 || jmpIdx < 0 || jmpIdx < callIdx {
			t.Errorf("%s unexpected disassembly (CALL at %d, JMP at %d):\n%s", goarch, callIdx, jmpIdx, out)
		}
	}
}
