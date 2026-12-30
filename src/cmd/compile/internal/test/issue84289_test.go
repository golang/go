// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package test

import (
	"internal/testenv"
	"os"
	"path/filepath"
	"regexp"
	"testing"
)

// Test that on arm64 a wrapper for an embedded interface method jumps to the
// method with BR (printed as JMP). RET goes to the same place, but the CPU
// predicts it as a return to the caller.
func TestIssue84289(t *testing.T) {
	testenv.MustHaveGoBuild(t)

	dir := t.TempDir()
	src := filepath.Join(dir, "x.go")
	// main.(*W).F in issue81478src is such a wrapper.
	if err := os.WriteFile(src, []byte(issue81478src), 0644); err != nil {
		t.Fatalf("could not write file: %v", err)
	}

	jmpReg := regexp.MustCompile(`\tJMP\t\(R\d+\)`)
	retReg := regexp.MustCompile(`\tRET\t\(R\d+\)`)

	// The wrapper only has a stack frame in race mode.
	for _, race := range []string{"-race=false", "-race=true"} {
		cmd := testenv.Command(t, testenv.GoToolPath(t), "tool", "compile", race, "-p=main", "-S", "-o", filepath.Join(dir, "x.o"), src)
		cmd.Env = append(cmd.Environ(), "GOOS=linux", "GOARCH=arm64")
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("compile %s failed: %v\n%s", race, err, out)
		}
		body, ok := funcBody(string(out), "main.(*W).F")
		if !ok {
			t.Fatalf("no assembly found for main.(*W).F\n%s", out)
		}
		if !jmpReg.MatchString(body) || retReg.MatchString(body) {
			t.Errorf("%s: want JMP (Rn) and no RET (Rn)\n%s", race, body)
		}
	}
}
