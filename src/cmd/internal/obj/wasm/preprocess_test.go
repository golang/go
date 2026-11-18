// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package wasm

import (
	"bytes"
	"cmd/internal/obj"
	"flag"
	"fmt"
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
	"Call\twasm_unwind_stop(SB)",
	"Get\tFRAMEOFF", "Set\tFRAMEOFF",
}

// unwindHandlerHead is the expected instruction prefix of an unwind handler,
// from the UNDEF and End closing unwindExit through the call to
// wasm_unwind_stop. It returns 1 unless FRAMEOFF is non-zero and equals
// runtime.wasmUnwindOff; otherwise it passes the target PC (%s+*) to
// wasm_unwind_stop before the exit sequence runs.
var unwindHandlerHead = []string{
	"UNDEF",
	"End", // unwindExit
	"Loop",
	"I32Const\t$runtime.wasmUnwindOff(SB)",
	"I32Load\t$0",
	"Get\tFRAMEOFF",
	"I32Ne",
	"Get\tFRAMEOFF",
	"I32Eqz",
	"I32Or",
	"If",
	"I32Const\t$1",
	"Return",
	"End",
	"I64Const\t$%s+*(SB)", // * is the PC_B offset where runtime.recovery resumes
	"Call\twasm_unwind_stop(SB)",
}

// unwindHandlerTail is the suffix of an unwind handler: the End closing its
// loop and the trailing UNDEF.
var unwindHandlerTail = []string{
	"End", // loop
	"UNDEF",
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

// TestPreprocessStackSwitch checks the instructions preprocess generates for
// the functions in testdata/preprocess.s with GOWASM=stackswitch against
// those without it: functions that don't call deferreturn are the same, and
// a function that calls deferreturn gets an unwind handler.
func TestPreprocessStackSwitch(t *testing.T) {
	off := splitListing(t, asmListing(t, ""))
	on := splitListing(t, asmListing(t, "stackswitch"))

	// Functions that don't call deferreturn are the same either way, except
	// that under stackswitch the prologue's morestack check is in a loop:
	// runtime.morestack returns to the prologue, which branches back to
	// check again, rather than re-entering the function at its start.
	for name := range off {
		if name == "runtime.wasmTestDeferReturn" {
			continue
		}
		if a, b := instrs(off[name]), withoutPrologueLoop(t, name, instrs(on[name])); !slices.Equal(a, b) {
			t.Errorf("GOWASM=stackswitch changed %s:\n%s", name,
				diff.Diff("GOWASM=", []byte(strings.Join(a, "\n")), "GOWASM=stackswitch", []byte(strings.Join(b, "\n"))))
		}
	}
	if !slices.Equal(sortedKeys(off), sortedKeys(on)) {
		t.Errorf("functions = %v with GOWASM=stackswitch, want %v", sortedKeys(on), sortedKeys(off))
	}

	const fn = "runtime.wasmTestDeferReturn"
	checkUnwindHandler(t, fn, instrs(on[fn]))
}

// checkNoStackSwitchOps reports any instruction or call in stackSwitchOps
// that appears in ins.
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

// prologue returns the stack check at the start of ins: the instructions
// from the first Get SP through the call to morestack, or nil if there is
// none.
func prologue(ins []string) []string {
	start := slices.Index(ins, "Get\tSP")
	if start < 0 {
		return nil
	}
	for i := start; i < len(ins); i++ {
		if strings.HasPrefix(ins[i], "Call\truntime.morestack") {
			return ins[start : i+1]
		}
	}
	return nil
}

// checkSamePrologue checks that fn's stack check is the same with and
// without GOWASM=stackswitch.
func checkSamePrologue(t *testing.T, fn string, off, on []string) {
	t.Helper()
	if a, b := prologue(off), prologue(on); !slices.Equal(a, b) {
		t.Errorf("%s: GOWASM=stackswitch changed the stack check:\n\t%s\nwant\n\t%s", fn,
			strings.Join(b, "\n\t"), strings.Join(a, "\n\t"))
	}
}

// withoutPrologueLoop returns ins, generated with GOWASM=stackswitch,
// without the loop around its stack check, as generated without
// GOWASM=stackswitch. With the loop, the call to morestack is followed by
// BrIf $n+1 (to unwindExit, one level further out) and Br $1 (back to the
// check) instead of BrIf $n. It reports an error if the stack check is not
// in such a loop.
func withoutPrologueLoop(t *testing.T, fn string, ins []string) []string {
	t.Helper()
	p := prologue(ins)
	if p == nil {
		return ins
	}
	start := slices.Index(ins, "Get\tSP")
	call := start + len(p) - 1
	n := -1
	if call+1 < len(ins) {
		fmt.Sscanf(ins[call+1], "BrIf\t$%d", &n)
	}
	if start == 0 || ins[start-1] != "Loop" || call+4 >= len(ins) || n < 1 ||
		ins[call+2] != "Br\t$1" || ins[call+3] != "End" || ins[call+4] != "End" {
		t.Errorf("%s: stack check not in a loop with GOWASM=stackswitch:\n%s", fn, strings.Join(ins, "\n"))
		return ins
	}
	out := slices.Concat(ins[:start-1], ins[start:call+1])
	out = append(out, fmt.Sprintf("BrIf\t$%d", n-1), "End")
	return append(out, ins[call+5:]...)
}

// checkUnwindHandler checks that fn's instructions contain no TryTable, set
// FRAMEOFF once (after the stack check and before non-morestack calls), and
// include a self-contained unwind handler whose exit sequence calls
// runtime.deferreturn once without using PC_B.
func checkUnwindHandler(t *testing.T, fn string, ins []string) {
	t.Helper()
	if n := count(ins, "TryTable"); n != 0 {
		t.Errorf("%s: %d TryTable instructions, want 0:\n%s", fn, n, strings.Join(ins, "\n"))
		return
	}
	if n := count(ins, "Set\tFRAMEOFF"); n != 1 {
		t.Errorf("%s: FRAMEOFF set %d times, want once:\n%s", fn, n, strings.Join(ins, "\n"))
		return
	}
	set := slices.Index(ins, "Set\tFRAMEOFF")
	// FRAMEOFF is set after the prologue's stack check and frame allocation
	// (SP -= framesize), and before the body's calls.
	if i := slices.IndexFunc(ins, func(in string) bool {
		return strings.HasPrefix(in, "Call\t") && !strings.HasPrefix(in, "Call\truntime.morestack")
	}); i >= 0 && i < set {
		t.Errorf("%s: %q before FRAMEOFF is set", fn, ins[i])
	}
	if p := prologue(ins); p != nil && slices.Index(ins, p[len(p)-1]) > set {
		t.Errorf("%s: FRAMEOFF is set before the stack check", fn)
	}
	head := slices.Clone(unwindHandlerHead)
	for i, s := range head {
		head[i] = strings.Replace(s, "%s", fn, 1)
	}
	start := -1
	for i := range ins {
		if slices.EqualFunc(ins[i:min(len(ins), i+len(head))], head, matchInstr) {
			start = i
			break
		}
	}
	if start < 0 {
		t.Errorf("%s: no handler starting with\n\t%s\nin\n%s", fn, strings.Join(head, "\n\t"), strings.Join(ins, "\n"))
		return
	}
	handler := ins[start+len(head):]
	end := -1
	for i := range handler {
		if slices.Equal(handler[i:min(len(handler), i+len(unwindHandlerTail))], unwindHandlerTail) {
			end = i
			break
		}
	}
	if end < 0 {
		t.Errorf("%s: handler doesn't end with %q:\n%s", fn, unwindHandlerTail, strings.Join(handler, "\n"))
		return
	}
	exit := handler[:end]
	const want = "Call\truntime.deferreturn(SB)"
	if count(exit, want) != 1 {
		t.Errorf("%s: exit sequence doesn't call %s once:\n%s", fn, want, strings.Join(exit, "\n"))
	}
	for _, in := range exit {
		if strings.Contains(in, "PC_B") {
			t.Errorf("%s: exit sequence uses PC_B: %q", fn, in)
		}
	}
}

// matchInstr reports whether the instruction in matches want, in which a *
// matches a non-empty decimal number.
func matchInstr(in, want string) bool {
	before, after, ok := strings.Cut(want, "*")
	if !ok {
		return in == want
	}
	n, ok := strings.CutPrefix(in, before)
	if !ok {
		return false
	}
	n, ok = strings.CutSuffix(n, after)
	return ok && n != "" && strings.Trim(n, "0123456789") == ""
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

func count(ins []string, op string) int {
	n := 0
	for _, in := range ins {
		if in == op || strings.HasPrefix(in, op+"\t") {
			n++
		}
	}
	return n
}

func sortedKeys(m map[string]string) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	return keys
}

// compileListing builds a small Go package for js/wasm with the given
// GOWASM setting and returns the compiler's -S listing.
func compileListing(t *testing.T, gowasm string) string {
	t.Helper()
	testenv.MustHaveGoBuild(t)
	dir := t.TempDir()
	src := `package p

//go:noinline
func callee(n int) int { return n + 1 }

func WithDefer(n int) (r int) {
	defer func() { r = callee(r) }()
	return callee(n)
}

func NoDefer(n int) int {
	var a [8]int
	for i := range a {
		a[i] = callee(i)
	}
	return a[n&7]
}
`
	if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module p\n"), 0666); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "p.go"), []byte(src), 0666); err != nil {
		t.Fatal(err)
	}
	cmd := testenv.Command(t, testenv.GoToolPath(t), "build", "-gcflags=-S", "-o", filepath.Join(dir, "p.a"), ".")
	cmd.Dir = dir
	cmd.Env = append(cmd.Environ(), "GOOS=js", "GOARCH=wasm", "GOWASM="+gowasm)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("%v: %v\n%s", cmd, err, out)
	}
	// Drop the "# p" line that go build prints before the listing.
	_, listing, _ := strings.Cut(string(out), "\n")
	return listing
}

// TestPreprocessCompiledDefer checks that under GOWASM=stackswitch, a
// compiled function with a defer (p.WithDefer) gets an unwind handler
// while functions without defers (p.NoDefer, p.callee) keep the same stack
// check and do not read FRAMEOFF, and that without GOWASM=stackswitch no
// function uses stackSwitchOps.
func TestPreprocessCompiledDefer(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping in short mode: builds the runtime for js/wasm twice")
	}
	off := splitListing(t, compileListing(t, ""))
	on := splitListing(t, compileListing(t, "stackswitch"))

	for name, block := range off {
		checkNoStackSwitchOps(t, name, instrs(block))
	}
	for _, name := range []string{"p.NoDefer", "p.callee"} {
		if off[name] == "" {
			t.Errorf("no listing for %s", name)
		}
		checkSamePrologue(t, name, instrs(off[name]), instrs(on[name]))
		if n := count(instrs(on[name]), "Get\tFRAMEOFF"); n != 0 {
			t.Errorf("%s: unwind handler with GOWASM=stackswitch, want none", name)
		}
	}
	checkUnwindHandler(t, "p.WithDefer", instrs(on["p.WithDefer"]))
}

// TestUnwindHandlerControlFlow checks that preprocess rejects control flow
// between a call to deferreturn and the RET, which the unwind handler's copy
// of the exit sequence can't run.
func TestUnwindHandlerControlFlow(t *testing.T) {
	setStackSwitch(t, true)
	ctxt := obj.Linknew(&Linkwasm)
	ctxt.Arch.Init(ctxt) // sets deferreturn
	_, diags := preprocessTest(t,
		&obj.Prog{As: obj.ACALL, To: obj.Addr{Type: obj.TYPE_MEM, Name: obj.NAME_EXTERN, Sym: deferreturn}},
		&obj.Prog{As: AI32Const, From: constAddr(0)},
		&obj.Prog{As: AIf},
		&obj.Prog{As: AEnd})
	if !slices.ContainsFunc(*diags, func(d string) bool { return strings.Contains(d, "has control flow") }) {
		t.Errorf("diagnostics = %q, want one about control flow after deferreturn", *diags)
	}
}
