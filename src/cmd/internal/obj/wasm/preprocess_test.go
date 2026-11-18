// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package wasm

import (
	"bytes"
	"flag"
	"internal/diff"
	"internal/testenv"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

var update = flag.Bool("update", false, "update testdata/*.golden files")

// stackSwitchOps lists the instructions and calls checked by
// checkNoStackSwitchOps that may only appear with GOWASM=stackswitch.
var stackSwitchOps = []string{
	"TryTable", "Throw",
	"ContNew", "ContBind", "Suspend", "Resume", "ResumeThrow", "ResumeThrowRef", "Switch",
}

// asmListing assembles testdata/preprocess.s for js/wasm with the given
// GOWASM setting and returns the -S listing.
func asmListing(t *testing.T, gowasm string) string {
	t.Helper()
	testenv.MustHaveGoBuild(t)
	cmd := testenv.Command(t, testenv.GoToolPath(t), "tool", "asm",
		"-S", "-p", "runtime",
		"-I", filepath.Join(testenv.GOROOT(t), "pkg", "include"),
		"-o", filepath.Join(t.TempDir(), "preprocess.o"),
		"preprocess.s")
	cmd.Dir = "testdata"
	cmd.Env = append(cmd.Environ(), "GOOS=js", "GOARCH=wasm", "GOWASM="+gowasm)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("%v: %v\n%s", cmd, err, stderr.Bytes())
	}
	return string(out)
}

// TestPreprocessGolden checks the instructions preprocess generates for
// the functions in testdata/preprocess.s against testdata/preprocess.golden,
// and that no function uses stackSwitchOps (stack-switching or
// exception-handling instructions). The golden file has only the
// instructions, without PCs, positions, or encodings, so that it changes
// only when the instructions do.
//
// Run with -update to rewrite the golden file.
func TestPreprocessGolden(t *testing.T) {
	listing := asmListing(t, "")
	got := instrListing(t, listing)
	golden := filepath.Join("testdata", "preprocess.golden")
	if *update {
		if err := os.WriteFile(golden, []byte(got), 0666); err != nil {
			t.Fatal(err)
		}
	} else {
		want, err := os.ReadFile(golden)
		if err != nil {
			t.Fatal(err)
		}
		if d := diff.Diff(golden, want, "GOWASM=", []byte(got)); d != nil {
			t.Errorf("preprocess output differs from %s (run with -update to update):\n%s", golden, d)
		}
	}

	for name, block := range splitListing(t, listing) {
		checkNoStackSwitchOps(t, name, instrs(block))
	}
}

// checkNoStackSwitchOps reports any stack-switching instruction in ins.
func checkNoStackSwitchOps(t *testing.T, fn string, ins []string) {
	t.Helper()
	for _, in := range ins {
		for _, op := range stackSwitchOps {
			if in == op || strings.HasPrefix(in, op+"\t") {
				t.Errorf("%s: unexpected %q without GOWASM=stackswitch", fn, in)
			}
		}
	}
}

// splitListing splits a -S listing into the listings of each function,
// keyed by function name.
func splitListing(t *testing.T, listing string) map[string]string {
	t.Helper()
	blocks := make(map[string]string)
	var name string
	var b strings.Builder
	flush := func() {
		if name != "" {
			blocks[name] = b.String()
		}
		b.Reset()
	}
	for line := range strings.Lines(listing) {
		if !strings.HasPrefix(line, "\t") {
			flush()
			name, _, _ = strings.Cut(line, " ")
			if !strings.Contains(line, " STEXT ") {
				name = "" // not a function
			}
		}
		b.WriteString(line)
	}
	flush()
	if len(blocks) == 0 {
		t.Fatalf("no functions in listing:\n%s", listing)
	}
	return blocks
}

// instrs returns the instructions in a -S listing, without their PC and
// position: lines of the form
//
//	0x0000 00000 (file.s:1)	OP	ARGS
//
// are returned as "OP\tARGS".
func instrs(listing string) []string {
	var ins []string
	for line := range strings.Lines(listing) {
		// Trim trailing spaces too, which -S may print.
		line = strings.TrimRight(strings.TrimSuffix(line, "\n"), " ")
		if !strings.HasPrefix(line, "\t0x") {
			continue
		}
		if _, in, ok := strings.Cut(line, ")\t"); ok {
			ins = append(ins, in)
		}
	}
	return ins
}

// instrListing returns the instructions of each function in a -S listing,
// in order of function name: the function's name on a line, followed by its
// instructions (see instrs), one per line, indented by a tab.
func instrListing(t *testing.T, listing string) string {
	t.Helper()
	funcs := splitListing(t, listing)
	var b strings.Builder
	for _, name := range sortedKeys(funcs) {
		b.WriteString(name + "\n")
		for _, in := range instrs(funcs[name]) {
			b.WriteString("\t" + in + "\n")
		}
	}
	return b.String()
}

func sortedKeys(m map[string]string) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	return keys
}
