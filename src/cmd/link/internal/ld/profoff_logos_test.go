// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ld

import (
	"internal/testenv"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestProfOffPreservesWriteHeapDump(t *testing.T) {
	testenv.MustHaveGoBuild(t)
	testenv.MustHaveExec(t)
	t.Parallel()

	cases := []struct {
		name      string
		goos      string
		src       string
		wantLive  string
		wantPrune string
	}{
		{
			name: "no_prof_js",
			goos: "js",
			src: `package main

func main() {}
`,
			wantLive:  "-> runtime.profOffMalloc\n",
			wantPrune: "-> runtime.mProf_Malloc\n",
		},
		{
			name: "write_heap_dump_wasip1",
			goos: "wasip1",
			src: `package main

import (
	"runtime"
	"runtime/debug"
)

func main() {
	runtime.MemProfileRate = 1
	debug.WriteHeapDump(1)
}
`,
			wantLive:  "-> runtime.mProf_Malloc\n",
			wantPrune: "-> runtime.profOffMalloc\n",
		},
		{
			name: "write_heap_dump_js",
			goos: "js",
			src: `package main

import (
	"runtime"
	"runtime/debug"
)

func main() {
	runtime.MemProfileRate = 1
	debug.WriteHeapDump(1)
}
`,
			wantLive:  "-> runtime.mProf_Malloc\n",
			wantPrune: "-> runtime.profOffMalloc\n",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module example.com/m\n\ngo 1.27\n"), 0666); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(dir, "main.go"), []byte(tc.src), 0666); err != nil {
				t.Fatal(err)
			}
			out := filepath.Join(dir, "out.wasm")
			cmd := testenv.Command(t, testenv.GoToolPath(t), "build", "-ldflags=-dumpdep", "-o", out, ".")
			cmd.Dir = dir
			cmd.Env = append(os.Environ(), "GOOS="+tc.goos, "GOARCH=wasm")
			raw, err := cmd.CombinedOutput()
			if err != nil {
				t.Fatalf("go build failed: %v\n%s", err, raw)
			}
			dump := strings.ReplaceAll(string(raw), "\r\n", "\n")
			if !strings.Contains(dump, tc.wantLive) {
				t.Fatalf("expected reachable edge %q in dumpdep output", tc.wantLive)
			}
			if strings.Contains(dump, tc.wantPrune) {
				t.Fatalf("unexpected pruned edge %q in dumpdep output", tc.wantPrune)
			}
		})
	}
}
