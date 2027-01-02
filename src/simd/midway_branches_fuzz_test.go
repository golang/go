// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build goexperiment.simdstable

package simd_test

import (
	"bytes"
	"fmt"
	"internal/testenv"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestMidwayBranchesDifferential generates random paired reference (non-SIMD)
// and SIMD functions combining nested chunked LoadInt32sPart loops, rangefunc
// loops (including SIMD-yielding, generic, method, inline, and chunked
// iterators), regular loops, switch/type-switch/select, labeled and unlabeled
// break/continue, forward/backward goto, fallthrough, defer, panic/recover,
// label-shadowing FuncLits, blank labels, and stacked labels. It compiles and
// executes the generated program under the current GODEBUG setting and checks
// that traces, returned slices (after stack clobbering), accumulators, and
// defer logs match identically.
func TestMidwayBranchesDifferential(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping generated subprocess test in -short mode")
	}
	testenv.MustHaveGoRun(t)
	runMidwayBranchDiff(t, 20261201, 32)
}

// FuzzMidwayBranches runs the same differential generator as
// TestMidwayBranchesDifferential on fuzzer-supplied RNG seeds.
func FuzzMidwayBranches(f *testing.F) {
	testenv.MustHaveGoRun(f)
	for _, seed := range []uint64{1, 42, 20261201, 0xfeedface} {
		f.Add(seed)
	}
	f.Fuzz(func(t *testing.T, seed uint64) {
		if testing.Short() {
			t.Skip("skipping generated subprocess test in -short mode")
		}
		runMidwayBranchDiff(t, seed, 8)
	})
}

// runMidwayBranchDiff generates a standalone module with nFuncs paired
// reference/SIMD functions from seed, compiles it with the current GOEXPERIMENT,
// and executes it under the current GODEBUG setting (so "go test simd -run-godebugs"
// exercises every supported vector width plus emulation).
func runMidwayBranchDiff(t *testing.T, seed uint64, nFuncs int) {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module midwaybranchdiff\n\ngo 1.28\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	src := generateMidwayBranchProgram(seed, nFuncs)
	if err := os.WriteFile(filepath.Join(dir, "main.go"), []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}

	bin := filepath.Join(dir, "prog.exe")
	build := testenv.Command(t, testenv.GoToolPath(t), "build", "-C", dir, "-o", bin, ".")
	build.Env = append(build.Environ(), "GOEXPERIMENT="+testdataGOEXPERIMENT())
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("seed=%d build failed: %v\n%s", seed, err, out)
	}

	run := testenv.Command(t, bin)
	if out, err := run.CombinedOutput(); err != nil {
		t.Fatalf("seed=%d run failed: %v\n%s", seed, err, out)
	}
}

// The diff* types below form a tiny two-pass AST for generating paired scalar
// (refFnN) and SIMD (simdFnN) functions that are always valid Go, always
// terminate, and behave identically across vector widths and emulation:
//
//   - Unused labels: diffLabel.used is set only when a generated break,
//     continue, or goto references that label; render omits unused labels so
//     the generated program never fails with "label defined and not used".
//   - Valid gotos and termination: all function-level locals are declared
//     before any generated statement so forward gotos never jump over a
//     variable declaration; genBlock saves and restores backLabels so backward
//     gotos never jump across switch/select cases or into inner blocks; and
//     gotoBudget caps backward jumps per call.
//   - Width-independent SIMD values: vector accumulators hold broadcast scalars
//     read back with ReduceMax(), which gives the same int32 for 128/256/512-bit
//     and emulated vectors. The "simd_scan" container uses a single for loop
//     advancing ci = idx + 1 so unlabeled/labeled break and continue match the
//     scalar loop one-for-one.
//   - Determinism: condExpr is sampled once per AST node so ref and simd share
//     identical nextTick predicates, and every select pairs a nil channel with
//     exactly one ready case (<-closedCh or default).

type diffLabel struct {
	name string
	used bool
}

type diffContainer struct {
	label       *diffLabel
	canContinue bool
}

// diffNode renders a statement as either scalar reference Go (isSimd == false)
// or SIMD-specialized Go (isSimd == true).
type diffNode interface {
	render(buf *bytes.Buffer, indent int, isSimd bool)
}

type diffRaw struct {
	ref  string
	simd string
}

func (r *diffRaw) render(buf *bytes.Buffer, indent int, isSimd bool) {
	s := r.ref
	if isSimd {
		s = r.simd
	}
	for _, line := range strings.Split(s, "\n") {
		if line == "" {
			continue
		}
		writeTabs(buf, indent)
		buf.WriteString(line)
		buf.WriteByte('\n')
	}
}

// diffLabelStmt renders a standalone goto label followed by an empty statement
// so it stays valid even if it lands at the end of a block.
type diffLabelStmt struct {
	lbl *diffLabel
}

func (l *diffLabelStmt) render(buf *bytes.Buffer, indent int, _ bool) {
	if !l.lbl.used {
		return
	}
	writeTabs(buf, indent)
	fmt.Fprintf(buf, "%s:\n", l.lbl.name)
	writeTabs(buf, indent)
	buf.WriteString(";\n")
}

type diffBlankLabel struct {
	inner diffNode
}

func (b *diffBlankLabel) render(buf *bytes.Buffer, indent int, isSimd bool) {
	writeTabs(buf, indent)
	buf.WriteString("_:\n")
	b.inner.render(buf, indent, isSimd)
}

type diffBlock struct {
	outerGoto *diffLabel
	label     *diffLabel
	headRef   string
	headSimd  string
	body      []diffNode
}

func (b *diffBlock) render(buf *bytes.Buffer, indent int, isSimd bool) {
	if b.outerGoto != nil && b.outerGoto.used {
		writeTabs(buf, indent)
		fmt.Fprintf(buf, "%s:\n", b.outerGoto.name)
	}
	if b.label != nil && b.label.used {
		writeTabs(buf, indent)
		fmt.Fprintf(buf, "%s:\n", b.label.name)
	}
	head := b.headRef
	if isSimd {
		head = b.headSimd
	}
	writeTabs(buf, indent)
	buf.WriteString(head)
	buf.WriteString(" {\n")
	for _, st := range b.body {
		st.render(buf, indent+1, isSimd)
	}
	writeTabs(buf, indent)
	buf.WriteString("}\n")
}

type diffCase struct {
	headRef  string
	headSimd string
	body     []diffNode
}

type diffSwitch struct {
	outerGoto *diffLabel
	label     *diffLabel
	headRef   string
	headSimd  string
	cases     []diffCase
}

func (s *diffSwitch) render(buf *bytes.Buffer, indent int, isSimd bool) {
	if s.outerGoto != nil && s.outerGoto.used {
		writeTabs(buf, indent)
		fmt.Fprintf(buf, "%s:\n", s.outerGoto.name)
	}
	if s.label != nil && s.label.used {
		writeTabs(buf, indent)
		fmt.Fprintf(buf, "%s:\n", s.label.name)
	}
	head := s.headRef
	if isSimd {
		head = s.headSimd
	}
	writeTabs(buf, indent)
	buf.WriteString(head)
	buf.WriteString(" {\n")
	for _, c := range s.cases {
		ch := c.headRef
		if isSimd {
			ch = c.headSimd
		}
		writeTabs(buf, indent)
		buf.WriteString(ch)
		buf.WriteByte('\n')
		for _, st := range c.body {
			st.render(buf, indent+1, isSimd)
		}
	}
	writeTabs(buf, indent)
	buf.WriteString("}\n")
}

func writeTabs(buf *bytes.Buffer, n int) {
	for range n {
		buf.WriteByte('\t')
	}
}

// diffGen tracks active enclosing containers and goto scopes while recursively
// building one function (or nested FuncLit) body.
type diffGen struct {
	rng           *rand.Rand
	labelSeq      int
	varSeq        int
	stepSeq       int
	stack         []diffContainer // enclosing loops, switches, and selects
	backLabels    []*diffLabel    // backward goto targets visible in the current block
	fwdLabels     []*diffLabel    // forward goto targets emitted after enclosing statements
	usedPkgLabels map[string]bool // guards once-per-scope reuse of package-level SIMD names as labels
	inClosure     bool
	namedReturn   bool
	allowClosure  bool
}

func (g *diffGen) nextLabel(prefix string) *diffLabel {
	// Occasionally reuse a package-level SIMD declaration's name as a label to
	// ensure DeepCopier does not rename label identifiers.
	if g.rng.IntN(14) == 0 {
		for _, name := range []string{"pkgSimdVar", "pkgSimdFunc"} {
			if !g.usedPkgLabels[name] {
				g.usedPkgLabels[name] = true
				return &diffLabel{name: name}
			}
		}
	}
	id := g.labelSeq
	g.labelSeq++
	return &diffLabel{name: fmt.Sprintf("%s%d", prefix, id)}
}

func (g *diffGen) nextStep() int {
	id := g.stepSeq
	g.stepSeq++
	return id
}

func (g *diffGen) condExpr() string {
	mod := 2 + g.rng.IntN(4)
	rem := g.rng.IntN(mod)
	return fmt.Sprintf("nextTick(&tick, seed)%%%d == %d", mod, rem)
}

func (g *diffGen) traceNode(tag int) diffNode {
	delta := int32((tag%7)+1) * int32(1-2*(tag%2))
	return &diffRaw{
		ref:  fmt.Sprintf("trace = append(trace, %d); acc += %d; vref += %d; ret = append(ret, uint64(acc)^0x12345678)", tag, delta, delta),
		simd: fmt.Sprintf("trace = append(trace, %d); acc += %d; vsimd = vsimd.Add(simd.BroadcastInt32s(%d)); ret = append(ret, uint64(acc)^0x12345678)", tag, delta, delta),
	}
}

func (g *diffGen) simdOpNode(tag int) diffNode {
	k := int32((tag % 5) + 1)
	switch g.rng.IntN(4) {
	case 0:
		return &diffRaw{
			ref:  fmt.Sprintf("if vref > %d { vref -= %d } else { vref += %d }", k, k, k),
			simd: fmt.Sprintf("vsimd = vsimd.Sub(simd.BroadcastInt32s(%d)).IfElse(vsimd.Greater(simd.BroadcastInt32s(%d)), vsimd.Add(simd.BroadcastInt32s(%d)))", k, k, k),
		}
	case 1:
		return &diffRaw{
			ref:  fmt.Sprintf("vref = max(vref, %d)", -k),
			simd: fmt.Sprintf("vsimd = vsimd.Max(simd.BroadcastInt32s(%d))", -k),
		}
	case 2:
		return &diffRaw{
			ref:  fmt.Sprintf("vref = helperRef(vref, %d)", k),
			simd: fmt.Sprintf("vsimd = helperSimd(vsimd, %d)", k),
		}
	default:
		return &diffRaw{
			ref:  "acc += int(vref)",
			simd: "acc += int(vsimd.ReduceMax())",
		}
	}
}

// genBlock generates 1..maxStmts statements at the given nesting depth.
// Backward labels declared inside this block are popped on return so sibling
// blocks (such as adjacent switch/select cases) cannot jump into it.
func (g *diffGen) genBlock(depth, maxStmts int) []diffNode {
	savedBack := len(g.backLabels)
	defer func() { g.backLabels = g.backLabels[:savedBack] }()

	var out []diffNode
	n := 1 + g.rng.IntN(maxStmts)
	for range n {
		if depth <= 0 {
			out = append(out, g.genLeaf())
			continue
		}
		if g.rng.IntN(4) == 0 {
			bl := g.nextLabel("B")
			out = append(out, &diffLabelStmt{lbl: bl})
			g.backLabels = append(g.backLabels, bl)
		}
		var fwd *diffLabel
		if g.rng.IntN(4) == 0 {
			fwd = g.nextLabel("F")
			g.fwdLabels = append(g.fwdLabels, fwd)
		}

		roll := g.rng.IntN(100)
		var st diffNode
		switch {
		case roll < 60:
			st = g.genContainer(depth - 1)
		case roll < 78:
			st = g.genLeaf()
		case roll < 88:
			st = g.simdOpNode(g.nextStep())
		case roll < 94 && g.allowClosure && !g.inClosure:
			st = g.genNestedClosure(depth - 1)
		default:
			st = g.genDeferOrRecover()
		}

		if g.rng.IntN(10) == 0 {
			st = &diffBlankLabel{inner: st}
		}
		out = append(out, st)

		if fwd != nil {
			g.fwdLabels = g.fwdLabels[:len(g.fwdLabels)-1]
			out = append(out, &diffLabelStmt{lbl: fwd})
		}
	}
	return out
}

func (g *diffGen) genDeferOrRecover() diffNode {
	tag := g.nextStep()
	cond := g.condExpr()
	if g.rng.IntN(2) == 0 {
		return &diffRaw{
			ref:  fmt.Sprintf("if %s { defer func(x int32) { *dlog = append(*dlog, %d*100+int(x)) }(vref) }", cond, tag),
			simd: fmt.Sprintf("if %s { defer func(x simd.Int32s) { *dlog = append(*dlog, %d*100+int(x.ReduceMax())) }(vsimd) }", cond, tag),
		}
	}
	return &diffRaw{
		ref: fmt.Sprintf(`if %s {
	func() {
		defer func() {
			if r := recover(); r != nil {
				trace = append(trace, %d)
			}
		}()
		for x := range seq3 {
			vref += int32(x)
			if x == 2 {
				panic(%d)
			}
		}
	}()
}`, cond, tag, tag),
		simd: fmt.Sprintf(`if %s {
	func() {
		defer func() {
			if r := recover(); r != nil {
				trace = append(trace, %d)
			}
		}()
		for x := range seq3 {
			vsimd = vsimd.Add(simd.BroadcastInt32s(int32(x)))
			if x == 2 {
				panic(%d)
			}
		}
	}()
}`, cond, tag, tag),
	}
}

func (g *diffGen) genNestedClosure(depth int) diffNode {
	// Reset labelSeq to 0 so the closure reuses the enclosing function's label names.
	sub := &diffGen{
		rng:           g.rng,
		labelSeq:      0,
		varSeq:        g.varSeq + 100,
		stepSeq:       g.stepSeq + 1000,
		usedPkgLabels: map[string]bool{},
		inClosure:     true,
		namedReturn:   g.rng.IntN(2) == 0,
		allowClosure:  false,
	}
	body := sub.genBlock(min(depth, 2), 2)
	g.stepSeq = sub.stepSeq + 10
	g.varSeq = sub.varSeq + 10

	var refBody, simdBody bytes.Buffer
	for _, st := range body {
		st.render(&refBody, 1, false)
		st.render(&simdBody, 1, true)
	}
	header := "func() (ret []uint64) {\n\tgotoBudget := 2\n\t_ = gotoBudget\n"
	if !sub.namedReturn {
		header = "func() []uint64 {\n\tvar ret []uint64\n\tgotoBudget := 2\n\t_ = gotoBudget\n"
	}
	footer := "\treturn ret\n}()"
	return &diffRaw{
		ref:  "ret = append(ret, " + header + refBody.String() + footer + "...)",
		simd: "ret = append(ret, " + header + simdBody.String() + footer + "...)",
	}
}

func (g *diffGen) genContainer(depth int) diffNode {
	kinds := []string{
		"rf", "rf", "rf_noinline", "rf_inline",
		"rf_simd", "rf_simd", "rf_generic", "rf_method", "rf_chunk",
		"simd_scan", "simd_scan", "for", "int_range", "slice",
		"switch", "switch", "typeswitch", "select",
	}
	kind := kinds[g.rng.IntN(len(kinds))]
	lbl := g.nextLabel("L")
	var outerGoto *diffLabel
	if g.rng.IntN(6) == 0 {
		outerGoto = g.nextLabel("G")
		g.backLabels = append(g.backLabels, outerGoto)
	}

	c := diffContainer{
		label:       lbl,
		canContinue: kind != "switch" && kind != "typeswitch" && kind != "select",
	}
	savedBack := len(g.backLabels)
	g.stack = append(g.stack, c)
	defer func() {
		g.stack = g.stack[:len(g.stack)-1]
		g.backLabels = g.backLabels[:savedBack]
	}()

	vid := g.varSeq
	g.varSeq++
	tag := g.nextStep()

	switch kind {
	case "rf", "rf_noinline":
		iterName := "seq3"
		if kind == "rf_noinline" {
			iterName = "seqNoinline"
		}
		body := append([]diffNode{
			g.traceNode(tag),
			&diffRaw{
				ref:  fmt.Sprintf("acc += x%d; vref += int32(x%d)", vid, vid),
				simd: fmt.Sprintf("acc += x%d; vsimd = vsimd.Add(simd.BroadcastInt32s(int32(x%d)))", vid, vid),
			},
		}, g.genBlock(depth, 3)...)
		h := fmt.Sprintf("for x%d := range %s", vid, iterName)
		return &diffBlock{outerGoto: outerGoto, label: lbl, headRef: h, headSimd: h, body: body}

	case "rf_inline":
		body := append([]diffNode{
			g.traceNode(tag),
			&diffRaw{
				ref:  fmt.Sprintf("acc += x%d; vref += int32(x%d)", vid, vid),
				simd: fmt.Sprintf("acc += x%d; vsimd = vsimd.Add(simd.BroadcastInt32s(int32(x%d)))", vid, vid),
			},
		}, g.genBlock(depth, 3)...)
		hRef := fmt.Sprintf("for x%d := range func(yield func(int) bool) { L0: for k := 1; k <= 3; k++ { if !yield(k) { break L0 } } }", vid)
		hSimd := fmt.Sprintf("for x%d := range func(yield func(int) bool) { L0: for k := 1; k <= 3; k++ { _ = simd.BroadcastInt32s(int32(k)); if !yield(k) { break L0 } } }", vid)
		return &diffBlock{outerGoto: outerGoto, label: lbl, headRef: hRef, headSimd: hSimd, body: body}

	case "rf_simd":
		body := append([]diffNode{
			g.traceNode(tag),
			&diffRaw{
				ref:  fmt.Sprintf("vref += xv%d; acc += int(xv%d)", vid, vid),
				simd: fmt.Sprintf("vsimd = vsimd.Add(xv%d); acc += int(xv%d.ReduceMax())", vid, vid),
			},
		}, g.genBlock(depth, 3)...)
		return &diffBlock{
			outerGoto: outerGoto,
			label:     lbl,
			headRef:   fmt.Sprintf("for xv%d := range seqElemRef", vid),
			headSimd:  fmt.Sprintf("for xv%d := range seqElemSimd", vid),
			body:      body,
		}

	case "rf_generic":
		body := append([]diffNode{
			g.traceNode(tag),
			&diffRaw{
				ref:  fmt.Sprintf("vref += xv%d; acc += int(xv%d)", vid, vid),
				simd: fmt.Sprintf("vsimd = vsimd.Add(xv%d); acc += int(xv%d.ReduceMax())", vid, vid),
			},
		}, g.genBlock(depth, 3)...)
		return &diffBlock{
			outerGoto: outerGoto,
			label:     lbl,
			headRef:   fmt.Sprintf("for xv%d := range genSeq([]int32{2, 5, 9})", vid),
			headSimd:  fmt.Sprintf("for xv%d := range genSeq([]simd.Int32s{simd.BroadcastInt32s(2), simd.BroadcastInt32s(5), simd.BroadcastInt32s(9)})", vid),
			body:      body,
		}

	case "rf_method":
		body := append([]diffNode{
			g.traceNode(tag),
			&diffRaw{
				ref:  fmt.Sprintf("acc += idx%d + int(xv%d); vref += xv%d", vid, vid, vid),
				simd: fmt.Sprintf("acc += idx%d + int(xv%d.ReduceMax()); vsimd = vsimd.Add(xv%d)", vid, vid, vid),
			},
		}, g.genBlock(depth, 3)...)
		return &diffBlock{
			outerGoto: outerGoto,
			label:     lbl,
			headRef:   fmt.Sprintf("for idx%d, xv%d := range (boxRef{base: 3}).Items", vid, vid),
			headSimd:  fmt.Sprintf("for idx%d, xv%d := range (boxSimd{base: simd.BroadcastInt32s(3)}).Items", vid, vid),
			body:      body,
		}

	case "rf_chunk":
		body := append([]diffNode{
			g.traceNode(tag),
			&diffRaw{
				ref:  fmt.Sprintf("acc += xc%d; vref += int32(xc%d)", vid, vid),
				simd: fmt.Sprintf("acc += xc%d; vsimd = vsimd.Add(simd.BroadcastInt32s(int32(xc%d)))", vid, vid),
			},
		}, g.genBlock(depth, 3)...)
		return &diffBlock{
			outerGoto: outerGoto,
			label:     lbl,
			headRef:   fmt.Sprintf("for xc%d := range matchSeqRef(sampleData, 5)", vid),
			headSimd:  fmt.Sprintf("for xc%d := range matchSeqSimd(sampleData, 5)", vid),
			body:      body,
		}

	case "simd_scan":
		// Single-loop LoadInt32sPart + Mask32s scan matching target=5 so that
		// break, continue, labeled break/continue, goto, and return all have
		// identical semantics to the scalar loop regardless of VectorBits().
		preamble := &diffRaw{
			ref: fmt.Sprintf("if sampleData[ci%d] != 5 { ci%d++; continue }\nidx%d := ci%d\nci%d = idx%d + 1\nacc += idx%d",
				vid, vid, vid, vid, vid, vid, vid),
			simd: fmt.Sprintf("cv%d, cn%d := simd.LoadInt32sPart(sampleData[ci%d:])\ncm%d := cv%d.Equal(simd.BroadcastInt32s(5))\ntz%d := cm%d.TrailingZeros()\nif cm%d.None() || tz%d >= cn%d { ci%d += cn%d; continue }\nidx%d := ci%d + tz%d\nci%d = idx%d + 1\nacc += idx%d",
				vid, vid, vid, vid, vid, vid, vid, vid, vid, vid, vid, vid, vid, vid, vid, vid, vid, vid),
		}
		body := append([]diffNode{preamble, g.traceNode(tag)}, g.genBlock(depth, 3)...)
		h := fmt.Sprintf("for ci%d := 0; ci%d < len(sampleData);", vid, vid)
		return &diffBlock{outerGoto: outerGoto, label: lbl, headRef: h, headSimd: h, body: body}

	case "for":
		body := append([]diffNode{g.traceNode(tag)}, g.genBlock(depth, 3)...)
		if g.rng.IntN(3) == 0 {
			hRef := fmt.Sprintf("for i%d := func() int { s := 0; for z := range seq3 { s += z; if z == 1 { break } }; return s - 1 }(); i%d < 3; i%d++", vid, vid, vid)
			hSimd := fmt.Sprintf("for i%d := func() int { _ = simd.BroadcastInt32s(1); s := 0; for z := range seq3 { s += z; if z == 1 { break } }; return s - 1 }(); i%d < 3; i%d++", vid, vid, vid)
			return &diffBlock{outerGoto: outerGoto, label: lbl, headRef: hRef, headSimd: hSimd, body: body}
		}
		h := fmt.Sprintf("for i%d := 0; i%d < 3; i%d++", vid, vid, vid)
		return &diffBlock{outerGoto: outerGoto, label: lbl, headRef: h, headSimd: h, body: body}

	case "int_range":
		body := append([]diffNode{
			g.traceNode(tag),
			&diffRaw{
				ref:  fmt.Sprintf("acc += ir%d", vid),
				simd: fmt.Sprintf("acc += ir%d", vid),
			},
		}, g.genBlock(depth, 3)...)
		h := fmt.Sprintf("for ir%d := range 3", vid)
		return &diffBlock{outerGoto: outerGoto, label: lbl, headRef: h, headSimd: h, body: body}

	case "slice":
		body := append([]diffNode{
			g.traceNode(tag),
			&diffRaw{
				ref:  fmt.Sprintf("acc += int(el%d)", vid),
				simd: fmt.Sprintf("acc += int(el%d)", vid),
			},
		}, g.genBlock(depth, 3)...)
		h := fmt.Sprintf("for _, el%d := range []int32{1, 2, 3}", vid)
		return &diffBlock{outerGoto: outerGoto, label: lbl, headRef: h, headSimd: h, body: body}

	case "switch":
		var cases []diffCase
		for ci := range 3 {
			cb := append([]diffNode{g.traceNode(g.nextStep())}, g.genBlock(depth, 2)...)
			if ci < 2 && g.rng.IntN(2) == 0 {
				cb = append(cb, &diffRaw{ref: "fallthrough", simd: "fallthrough"})
			}
			ch := fmt.Sprintf("case %d:", ci)
			if ci == 2 {
				ch = "default:"
			}
			cases = append(cases, diffCase{headRef: ch, headSimd: ch, body: cb})
		}
		hRef := "switch nextTick(&tick, seed) % 3"
		hSimd := hRef
		if g.rng.IntN(3) == 0 {
			hRef = "switch func() int { r := 0; for z := range seq3 { r = z; break }; return (nextTick(&tick, seed) + r) % 3 }()"
			hSimd = "switch func() int { _ = simd.BroadcastInt32s(7); r := 0; for z := range seq3 { r = z; break }; return (nextTick(&tick, seed) + r) % 3 }()"
		}
		return &diffSwitch{outerGoto: outerGoto, label: lbl, headRef: hRef, headSimd: hSimd, cases: cases}

	case "typeswitch":
		cb0 := append([]diffNode{
			g.traceNode(g.nextStep()),
			&diffRaw{
				ref:  fmt.Sprintf("acc += int(tv%d)", vid),
				simd: fmt.Sprintf("acc += int(tv%d.ReduceMax())", vid),
			},
		}, g.genBlock(depth, 2)...)
		cb1 := append([]diffNode{g.traceNode(g.nextStep())}, g.genBlock(depth, 2)...)
		return &diffSwitch{
			outerGoto: outerGoto,
			label:     lbl,
			headRef:   fmt.Sprintf("switch tv%d := pickAnyRef(nextTick(&tick, seed), vref).(type)", vid),
			headSimd:  fmt.Sprintf("switch tv%d := pickAnySimd(nextTick(&tick, seed), vsimd).(type)", vid),
			cases: []diffCase{
				{headRef: "case int32:", headSimd: "case simd.Int32s:", body: cb0},
				{headRef: "default:", headSimd: "default:", body: cb1},
			},
		}

	default: // deterministic select: one nil channel, one ready case
		cb0 := append([]diffNode{g.traceNode(g.nextStep())}, g.genBlock(depth, 2)...)
		cb1 := append([]diffNode{g.traceNode(g.nextStep())}, g.genBlock(depth, 2)...)
		ready := "default:"
		if g.rng.IntN(2) == 0 {
			ready = "case <-closedCh:"
		}
		return &diffSwitch{
			outerGoto: outerGoto,
			label:     lbl,
			headRef:   "select",
			headSimd:  "select",
			cases: []diffCase{
				{headRef: "case <-nilCh:", headSimd: "case <-nilCh:", body: cb0},
				{headRef: ready, headSimd: ready, body: cb1},
			},
		}
	}
}

func (g *diffGen) genLeaf() diffNode {
	tag := g.nextStep()
	var choices []func() string

	if len(g.stack) > 0 {
		choices = append(choices, func() string { return "break" })
		choices = append(choices, func() string {
			c := g.stack[g.rng.IntN(len(g.stack))]
			c.label.used = true
			return "break " + c.label.name
		})
		var contTargets []diffContainer
		for _, c := range g.stack {
			if c.canContinue {
				contTargets = append(contTargets, c)
			}
		}
		if len(contTargets) > 0 {
			choices = append(choices, func() string { return "continue" })
			choices = append(choices, func() string {
				c := contTargets[g.rng.IntN(len(contTargets))]
				c.label.used = true
				return "continue " + c.label.name
			})
		}
	}
	if len(g.fwdLabels) > 0 {
		choices = append(choices, func() string {
			l := g.fwdLabels[g.rng.IntN(len(g.fwdLabels))]
			l.used = true
			return "goto " + l.name
		})
	}
	if len(g.backLabels) > 0 {
		choices = append(choices, func() string {
			l := g.backLabels[g.rng.IntN(len(g.backLabels))]
			l.used = true
			return fmt.Sprintf("if gotoBudget > 0 { gotoBudget--; goto %s }", l.name)
		})
	}
	choices = append(choices, func() string {
		if g.inClosure {
			if g.namedReturn {
				return "return"
			}
			return "return ret"
		}
		if g.namedReturn {
			return "return"
		}
		return "RETURN_EXPLICIT"
	})

	if g.rng.IntN(6) == 0 {
		return g.traceNode(tag)
	}
	action := choices[g.rng.IntN(len(choices))]()
	cond := g.condExpr()
	if action == "RETURN_EXPLICIT" {
		return &diffRaw{
			ref:  fmt.Sprintf("if %s { trace = append(trace, %d); return trace, ret, acc, vref }", cond, tag),
			simd: fmt.Sprintf("if %s { trace = append(trace, %d); return trace, ret, acc, vsimd.ReduceMax() }", cond, tag),
		}
	}
	if action == "return" && !g.inClosure {
		return &diffRaw{
			ref:  fmt.Sprintf("if %s { trace = append(trace, %d); outV = vref; return }", cond, tag),
			simd: fmt.Sprintf("if %s { trace = append(trace, %d); outV = vsimd.ReduceMax(); return }", cond, tag),
		}
	}
	s := fmt.Sprintf("if %s { trace = append(trace, %d); %s }", cond, tag, action)
	return &diffRaw{ref: s, simd: s}
}

// generateMidwayBranchProgram returns the Go source for a complete package main
// containing nFuncs paired refFnN/simdFnN functions (all sharing one file so
// midway reuses a single DeepCopier across them) and a driver that compares
// traces, returned slices (after stackClobber), accumulators, vector values,
// and defer logs across 10 input seeds per function.
func generateMidwayBranchProgram(seed uint64, nFuncs int) string {
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	var buf bytes.Buffer
	buf.WriteString(`package main

import (
	"fmt"
	"iter"
	"os"
	"simd"
	"slices"
)

var (
	nilCh      chan struct{}
	closedCh   = func() chan struct{} { c := make(chan struct{}); close(c); return c }()
	sampleData = []int32{3, -1, 4, 5, 9, -2, 6, 5, 3, 5, -8, 9, 7, 9, 3, 2, 5}
	pkgSimdVar = simd.BroadcastInt32s(11)
)

func pkgSimdFunc(v simd.Int32s) simd.Int32s { return v.Add(simd.BroadcastInt32s(1)) }

func nextTick(tick *int, seed int) int {
	*tick++
	x := uint64(*tick)*0x9e3779b97f4a7c15 ^ uint64(seed)*0xbf58476d1ce4e5b9
	x ^= x >> 30
	return int(x & 0x7fffffff)
}

func seq3(yield func(int) bool) {
	for i := 1; i <= 3; i++ {
		if !yield(i) {
			return
		}
	}
}

//go:noinline
func seqNoinline(yield func(int) bool) {
	for i := 1; i <= 3; i++ {
		if !yield(i) {
			return
		}
	}
}

func seqElemRef(yield func(int32) bool) {
	for i := int32(1); i <= 3; i++ {
		if !yield(i * 2) {
			return
		}
	}
}

func seqElemSimd(yield func(simd.Int32s) bool) {
	for i := int32(1); i <= 3; i++ {
		if !yield(simd.BroadcastInt32s(i * 2)) {
			return
		}
	}
}

func genSeq[T any](xs []T) iter.Seq[T] {
	return func(yield func(T) bool) {
		for _, x := range xs {
			if !yield(x) {
				return
			}
		}
	}
}

type boxRef struct{ base int32 }

func (b boxRef) Items(yield func(int, int32) bool) {
	for i := range 3 {
		if !yield(i, b.base+int32(i)) {
			return
		}
	}
}

type boxSimd struct{ base simd.Int32s }

func (b boxSimd) Items(yield func(int, simd.Int32s) bool) {
	for i := range 3 {
		if !yield(i, b.base.Add(simd.BroadcastInt32s(int32(i)))) {
			return
		}
	}
}

func matchSeqRef(data []int32, target int32) iter.Seq[int] {
	return func(yield func(int) bool) {
		for i, x := range data {
			if x != target {
				continue
			}
			if !yield(i) {
				return
			}
		}
	}
}

func matchSeqSimd(data []int32, target int32) iter.Seq[int] {
	return func(yield func(int) bool) {
		tv := simd.BroadcastInt32s(target)
	chunk:
		for i := 0; i < len(data); {
			v, n := simd.LoadInt32sPart(data[i:])
			m := v.Equal(tv)
			tz := m.TrailingZeros()
			if m.None() || tz >= n {
				i += n
				continue chunk
			}
			idx := i + tz
			i = idx + 1
			if !yield(idx) {
				break chunk
			}
		}
	}
}

func helperRef(v, k int32) int32 {
	for x := range seq3 {
		v += int32(x)
		if x == int(k) {
			break
		}
	}
	return v
}

func helperSimd(v simd.Int32s, k int32) simd.Int32s {
	for x := range seq3 {
		v = v.Add(simd.BroadcastInt32s(int32(x)))
		if x == int(k) {
			break
		}
	}
	return v
}

func pickAnyRef(t int, v int32) any {
	if t%2 == 0 {
		return v
	}
	return "other"
}

func pickAnySimd(t int, v simd.Int32s) any {
	if t%2 == 0 {
		return v
	}
	return "other"
}

var clobberInner = func(fill uint64) uint64 {
	var buf [64]uint64
	for i := range buf {
		buf[i] = fill
	}
	var idx int
	return buf[idx]
}
var clobberStack = func(fill uint64) uint64 { return clobberInner(fill) }
`)

	for i := range nFuncs {
		named := rng.IntN(2) == 0
		depth := 2 + rng.IntN(2)
		fg := &diffGen{
			rng:           rng,
			usedPkgLabels: map[string]bool{},
			namedReturn:   named,
			allowClosure:  true,
		}
		stmts := fg.genBlock(depth, 3)
		for _, isSimd := range []bool{false, true} {
			name := fmt.Sprintf("refFn%d", i)
			if isSimd {
				name = fmt.Sprintf("simdFn%d", i)
			}
			if named {
				fmt.Fprintf(&buf, "\nfunc %s(seed int, dlog *[]int) (trace []int, ret []uint64, acc int, outV int32) {\n", name)
			} else {
				fmt.Fprintf(&buf, "\nfunc %s(seed int, dlog *[]int) ([]int, []uint64, int, int32) {\n", name)
				buf.WriteString("\tvar trace []int\n\tvar ret []uint64\n\tvar acc int\n")
			}
			buf.WriteString("\ttick := 0\n\tgotoBudget := 2\n\t_ = tick\n\t_ = gotoBudget\n")
			if isSimd {
				buf.WriteString("\tvsimd := pkgSimdFunc(simd.BroadcastInt32s(int32(seed % 11)))\n\t_ = vsimd\n\t_ = pkgSimdVar\n")
			} else {
				buf.WriteString("\tvref := int32(seed%11) + 1\n\t_ = vref\n")
			}
			for _, st := range stmts {
				st.render(&buf, 1, isSimd)
			}
			if named {
				if isSimd {
					buf.WriteString("\toutV = vsimd.ReduceMax()\n\treturn\n}\n")
				} else {
					buf.WriteString("\toutV = vref\n\treturn\n}\n")
				}
			} else {
				if isSimd {
					buf.WriteString("\treturn trace, ret, acc, vsimd.ReduceMax()\n}\n")
				} else {
					buf.WriteString("\treturn trace, ret, acc, vref\n}\n")
				}
			}
		}
	}

	buf.WriteString("\nfunc main() {\n")
	for i := range nFuncs {
		fmt.Fprintf(&buf, `	for s := range 10 {
		var dR, dS []int
		tR, rR, aR, vR := refFn%d(s, &dR)
		_ = clobberStack(0xdeadbeefcafebabe)
		tS, rS, aS, vS := simdFn%d(s, &dS)
		_ = clobberStack(0xdeadbeefcafebabe)
		if !slices.Equal(tR, tS) || !slices.Equal(rR, rS) || aR != aS || vR != vS || !slices.Equal(dR, dS) {
			fmt.Printf("FAIL fn%d seed=%%d:\n  trace ref=%%v simd=%%v\n  ret   ref=%%v simd=%%v\n  acc   ref=%%d simd=%%d\n  val   ref=%%d simd=%%d\n  defer ref=%%v simd=%%v\n", s, tR, tS, rR, rS, aR, aS, vR, vS, dR, dS)
			os.Exit(1)
		}
	}
`, i, i, i)
	}
	buf.WriteString("}\n")
	return buf.String()
}
