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

func TestDivModREGTMPDivisor(t *testing.T) {
	testenv.MustHaveGoBuild(t)

	tests := []struct {
		name      string
		src       string
		wantLines []string
	}{
		{
			name: "div-r11-r1-r2",
			src: `TEXT foo(SB), $0-0
	DIV	R11, R1, R2
	RET
`,
			wantLines: []string{
				"MOVW\t24(g), R8",
				"MOVW\tR11, 28(R8)",
				"MOVW\tR1, R8",
			},
		},
		{
			name: "amod-r11-r1-r2",
			src: `TEXT foo(SB), $0-0
	MOD	R11, R1, R2
	RET
`,
			wantLines: []string{
				"MOVW\t24(g), R8",
				"MOVW\tR11, 28(R8)",
				"MOVW\tR1, R8",
			},
		},
		{
			name: "div-r11-r8-r2",
			src: `TEXT foo(SB), $0-0
	DIV	R11, R8, R2
	RET
`,
			wantLines: []string{
				"MOVW\t24(g), R14",
				"MOVW\tR11, 28(R14)",
				"MOVW\tR8, R8",
			},
		},
		{
			name: "div-r11-r2-two-op",
			src: `TEXT foo(SB), $0-0
	DIV	R11, R2
	RET
`,
			wantLines: []string{
				"MOVW\t24(g), R8",
				"MOVW\tR11, 28(R8)",
				"MOVW\tR2, R8",
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			srcfile := filepath.Join(dir, "testdata.s")
			outfile := filepath.Join(dir, "testdata.o")
			if err := os.WriteFile(srcfile, []byte(tc.src), 0644); err != nil {
				t.Fatal(err)
			}
			cmd := testenv.Command(t, testenv.GoToolPath(t), "tool", "asm", "-S", "-o", outfile, srcfile)
			cmd.Env = append(os.Environ(), "GOOS=linux", "GOARCH=arm")
			outBytes, err := cmd.CombinedOutput()
			if err != nil {
				t.Fatalf("asm failed: %v\n%s", err, outBytes)
			}
			out := string(outBytes)
			for _, want := range tc.wantLines {
				if !strings.Contains(out, want) {
					t.Errorf("missing %q in output:\n%s", want, out)
				}
			}
		})
	}
}
