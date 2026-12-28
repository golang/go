// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package wasm

import (
	"internal/testenv"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const structureSrc = `package p

//go:noinline
func callee(n int) int { return n + 1 }

func Loop(n int) int {
	s := 0
	for i := 0; i < n; i++ {
		if i%3 == 0 {
			continue
		}
		if s > 100 {
			break
		}
		s += callee(i)
	}
	return s
}

func Switch(n int) int {
	switch n {
	case 1:
		return callee(10)
	case 2, 3:
		return callee(20)
	case 4:
		n = callee(n)
	}
	return n
}

func JumpTable(n int) int {
	switch n {
	case 0:
		return callee(0)
	case 1:
		return callee(1)
	case 2:
		return callee(2)
	case 3:
		return callee(3)
	case 4:
		return callee(4)
	case 5:
		return callee(5)
	case 6:
		return callee(6)
	case 7:
		return callee(7)
	}
	return n
}

func DeferLoop(n int) (r int) {
	for i := 0; i < n; i++ {
		defer func() { r += callee(i) }()
	}
	return callee(n)
}

// Irreducible has a loop with two entries, A and B.
func Irreducible(n int) int {
	if n > 0 {
		goto B
	}
A:
	n = callee(n)
B:
	n = callee(n)
	if n < 100 {
		goto A
	}
	return n
}
`

// structureListing compiles structureSrc for js/wasm and returns the
// instructions of each function in its -S listing.
func structureListing(t *testing.T, gowasm, gcflags string) map[string][]string {
	t.Helper()
	testenv.MustHaveGoBuild(t)
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module p\n"), 0666); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "p.go"), []byte(structureSrc), 0666); err != nil {
		t.Fatal(err)
	}
	cmd := testenv.Command(t, testenv.GoToolPath(t), "build", "-gcflags=-S "+gcflags, "-o", filepath.Join(dir, "p.a"), ".")
	cmd.Dir = dir
	cmd.Env = append(cmd.Environ(), "GOOS=js", "GOARCH=wasm", "GOWASM="+gowasm)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("%v: %v\n%s", cmd, err, out)
	}

	// A function's listing starts with an unindented line with its name
	// and STEXT, and each of its instructions is on a line of the form
	// "\t0x0000 00000 (p.go:4)\tInsn".
	funcs := make(map[string][]string)
	var name string
	for line := range strings.Lines(string(out)) {
		line = strings.TrimRight(line, " \n")
		if !strings.HasPrefix(line, "\t") {
			name = ""
			if strings.Contains(line, " STEXT ") {
				name, _, _ = strings.Cut(line, " ")
			}
			continue
		}
		if _, in, ok := strings.Cut(line, ")\t"); ok && name != "" && strings.HasPrefix(line, "\t0x") {
			funcs[name] = append(funcs[name], in)
		}
	}
	return funcs
}

// usesDispatch reports whether a function's listing reads or sets PC_B,
// as the dispatch loop does.
func usesDispatch(ins []string) bool {
	for _, in := range ins {
		if strings.HasPrefix(in, "Get\tPC_B") || strings.HasPrefix(in, "Set\tPC_B") {
			return true
		}
	}
	return false
}

func hasBrTable(ins []string) bool {
	for _, in := range ins {
		if in == "BrTable" || strings.HasPrefix(in, "BrTable\t") {
			return true
		}
	}
	return false
}

// TestStructuredControlFlow checks that compiled functions use structured
// control flow under GOWASM=stackswitch, except for irreducible control
// flow. Without GOWASM=stackswitch, with -d=ssa/wasm_structure/off, or with
// -N -l, all functions keep the dispatch loop. Short mode checks only the
// default GOWASM=stackswitch build.
func TestStructuredControlFlow(t *testing.T) {
	funcs := []string{"p.Loop", "p.Switch", "p.JumpTable", "p.DeferLoop"}
	for _, tc := range []struct {
		gowasm, gcflags string
		structured      bool
		long            bool
	}{
		{"stackswitch", "", true, false},
		{"", "", false, true},
		{"stackswitch", "-d=ssa/wasm_structure/off", false, true},
		{"stackswitch", "-N -l", false, true},
	} {
		if tc.long && testing.Short() {
			continue
		}
		listing := structureListing(t, tc.gowasm, tc.gcflags)
		for _, name := range funcs {
			ins := listing[name]
			if len(ins) == 0 {
				t.Fatalf("GOWASM=%s %s: no listing for %s", tc.gowasm, tc.gcflags, name)
			}
			if got := !usesDispatch(ins); got != tc.structured {
				t.Errorf("GOWASM=%s %s: %s structured = %v, want %v", tc.gowasm, tc.gcflags, name, got, tc.structured)
			}
		}
		if tc.structured && !hasBrTable(listing["p.JumpTable"]) {
			t.Errorf("GOWASM=%s %s: p.JumpTable did not emit BrTable", tc.gowasm, tc.gcflags)
		}
		if ins := listing["p.Irreducible"]; !usesDispatch(ins) {
			t.Errorf("GOWASM=%s %s: p.Irreducible does not use the dispatch loop", tc.gowasm, tc.gcflags)
		}
	}
}
