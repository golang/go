// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package arm

import (
	"internal/testenv"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func runAssembler(t *testing.T, srcdata string, extraArgs ...string) string {
	t.Helper()
	dir := t.TempDir()
	srcfile := filepath.Join(dir, "testdata.s")
	outfile := filepath.Join(dir, "testdata.o")
	if err := os.WriteFile(srcfile, []byte(srcdata), 0644); err != nil {
		t.Fatal(err)
	}
	args := append([]string{"tool", "asm", "-S"}, extraArgs...)
	args = append(args, "-o", outfile, srcfile)
	cmd := testenv.Command(t, testenv.GoToolPath(t), args...)
	cmd.Env = append(os.Environ(), "GOOS=linux", "GOARCH=arm")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("asm failed: %v\n%s", err, out)
	}
	return string(out)
}

func TestDynlinkConditionCodes(t *testing.T) {
	testenv.MustHaveGoBuild(t)

	tests := []struct {
		name      string
		src       string
		wantLines []string
	}{
		{
			name: "extern-load",
			src: `TEXT foo(SB), $0-0
	MOVW.EQ	global(SB), R0
	RET
`,
			wantLines: []string{
				"MOVW.EQ\tglobal@GOT(SB), R9",
				"MOVW.EQ\t(R9), R0",
			},
		},
		{
			name: "extern-store",
			src: `TEXT foo(SB), $0-0
	MOVW.NE	R0, global(SB)
	RET
`,
			wantLines: []string{
				"MOVW.NE\tglobal@GOT(SB), R9",
				"MOVW.NE\tR0, (R9)",
			},
		},
		{
			name: "extern-addr-offset",
			src: `TEXT foo(SB), $0-0
	MOVW.EQ	$global+4(SB), R0
	RET
`,
			wantLines: []string{
				"MOVW.EQ\tglobal@GOT(SB), R0",
				"ADD.EQ\t$4, R0",
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			out := runAssembler(t, tc.src, "-dynlink")
			for _, want := range tc.wantLines {
				if !strings.Contains(out, want) {
					t.Errorf("missing %q in output:\n%s", want, out)
				}
			}
		})
	}
}
