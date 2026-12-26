// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package logosparse

import (
	"bytes"
	"fmt"
	"strings"
	"testing"

	"cmd/compile/internal/syntax"
	"cmd/internal/edit"
)

type coverCounterRange struct {
	start, end, numStmt int
}

func annotateCoverForTest(t *testing.T, src string) (string, []coverCounterRange) {
	t.Helper()
	return annotateCoverWithOptsForTest(t, "test.lgo", src, nil, false, 0)
}

func annotateCoverWithPeersForTest(t *testing.T, name, src string, peers []CoverPeerFile, incomplete bool) (string, []coverCounterRange) {
	t.Helper()
	return annotateCoverWithOptsForTest(t, name, src, peers, incomplete, 0)
}

func annotateCoverWithOptsForTest(t *testing.T, name, src string, peers []CoverPeerFile, incomplete bool, wordBytes int) (string, []coverCounterRange) {
	t.Helper()
	content := []byte(src)
	edits := edit.NewBuffer(content)
	var ranges []coverCounterRange
	counter := 0
	h := &CoverHooks{
		Content:       content,
		PeerFiles:     peers,
		IncompletePkg: incomplete,
		WordBytes:     wordBytes,
		PkgName:       "p",
		Mode:          "set",
		Granularity:   "perblock",
		Insert:        edits.Insert,
		Replace:       edits.Replace,
		NewCounter: func(startOff, endOff, numStmt int) string {
			ranges = append(ranges, coverCounterRange{startOff, endOff, numStmt})
			text := fmt.Sprintf("coverCounter%d = 1", counter)
			counter++
			return text
		},
	}
	advanced, err := AnnotateCover(name, h, true, nil)
	if err != nil {
		t.Fatalf("AnnotateCover error: %v", err)
	}
	if advanced {
		t.Fatalf("AnnotateCover unexpectedly reports only advanced syntax")
	}
	return edits.String(), ranges
}

func parseLoGOsForTest(t *testing.T, out string) {
	t.Helper()
	var first error
	errh := func(err error) {
		if first == nil {
			first = err
		}
	}
	_, err := syntax.Parse(syntax.NewFileBase("test.lgo"), bytes.NewReader([]byte(out)), errh, nil, syntax.CheckBranches|syntax.LogosMode)
	if err != nil {
		t.Fatalf("instrumented source does not parse: %v\n%s", err, out)
	}
	if first != nil {
		t.Fatalf("instrumented source does not parse: %v\n%s", first, out)
	}
}

func TestAnnotateCoverParsesAfterControlBeforeDecl(t *testing.T) {
	src := `package p

func f(x int) int {
	if x > 0 {
		println(x)
	}
	var result = 1
	if result == 0 {
		println(result)
	}
	values := []int{0}
	values[0:1][0] = result
	return values[0]
}
`
	out, _ := annotateCoverForTest(t, src)
	parseLoGOsForTest(t, out)
}

func TestAnnotateCoverParsesAfterControlBeforeLabel(t *testing.T) {
	src := `package p

func f(x int) int {
	result := 0
	if x > 0 {
		println(x)
	}
done:
	result++
	if result < 2 {
		goto done
	}
	return result
}
`
	out, _ := annotateCoverForTest(t, src)
	parseLoGOsForTest(t, out)
}

func TestAnnotateCoverParsesElseAdjacentComment(t *testing.T) {
	src := `package p

func f(x bool) int {
	if x {
		return 1
	} else/* fallback */ {
		return 0
	}
}
`
	out, _ := annotateCoverForTest(t, src)
	parseLoGOsForTest(t, out)
}

func TestAnnotateCoverGroupParentStatements(t *testing.T) {
	src := `package p

func f() {
	go group (nil) {
		go {
			println(1)
		}
		println(2)
	}
}
`
	_, ranges := annotateCoverForTest(t, src)
	parent := strings.Index(src, "println(2)")
	for _, r := range ranges {
		if r.start <= parent && parent < r.end {
			return
		}
	}
	t.Fatalf("no coverage unit contains the group parent statement at offset %d: %#v", parent, ranges)
}

func TestAnnotateCoverInterpolatedIfElse(t *testing.T) {
	src := `package p

func f(flag bool) string {
	return $"value={{x}}:{func() int { if flag { return 1 } else { return 2 } }()}"
}
`
	out, ranges := annotateCoverForTest(t, src)
	parseLoGOsForTest(t, out)
	for _, text := range []string{"return 1", "return 2"} {
		off := strings.Index(src, text)
		found := false
		for _, r := range ranges {
			if r.start <= off && off < r.end && r.numStmt > 0 {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("no statement-bearing coverage unit contains interpolated %q at offset %d: %#v", text, off, ranges)
		}
	}
}

func TestAnnotateCoverInterpolatedElseIf(t *testing.T) {
	src := `package p

func f(n int) string {
	return $"{func() int { if n == 0 { return 1 } else if n == 1 { return 2 }; return 3 }()}"
}
`
	out, _ := annotateCoverForTest(t, src)
	parseLoGOsForTest(t, out)
	if !strings.Contains(out, "/*logos:cover-else-if*/{") {
		t.Fatalf("synthetic else-if wrapper lost its marker:\n%s", out)
	}
}

func TestAnnotateCoverConstIfNumericComparisonDropsDeadBranch(t *testing.T) {
	src := `package p

func f() {
	const if 1<<1 == 3 {
		println(1)
	} else {
		println(2)
	}
}
`
	out, _ := annotateCoverForTest(t, src)
	parseLoGOsForTest(t, out)
	thenOff := strings.Index(out, "const if")
	printlnOne := strings.Index(out, "println(1)")
	if strings.Contains(out[thenOff:printlnOne], "coverCounter") {
		t.Fatalf("dead const-if then branch received a counter:\n%s", out)
	}
}

func TestAnnotateCoverConstIfDropsDeadBranch(t *testing.T) {
	src := `package p

func f() {
	const if true {
		println(1)
	} else {
		println(2)
	}
}
`
	out, _ := annotateCoverForTest(t, src)
	parseLoGOsForTest(t, out)
	elseOff := strings.Index(out, "else")
	deadEnd := strings.Index(out[elseOff:], "println(2)") + elseOff
	if strings.Contains(out[elseOff:deadEnd], "coverCounter") {
		t.Fatalf("dead const-if branch received a counter:\n%s", out)
	}
}

func TestAnnotateCoverConstIfIntDivisionDropsDeadBranch(t *testing.T) {
	src := `package p

func f() {
	const if 3/2 == 1 {
		println(1)
	} else {
		println(2)
	}
	const if 3.0/2 == 1 {
		println(3)
	} else {
		println(4)
	}
}
`
	out, _ := annotateCoverForTest(t, src)
	parseLoGOsForTest(t, out)
	firstElse := strings.Index(out, "else")
	printlnOne := strings.Index(out, "println(1)")
	printlnTwo := strings.Index(out, "println(2)")
	if !strings.Contains(out[:printlnOne], "coverCounter") {
		t.Fatalf("live const-if 3/2 == 1 then branch lost its counter:\n%s", out)
	}
	if strings.Contains(out[firstElse:printlnTwo], "coverCounter") {
		t.Fatalf("dead const-if 3/2 == 1 else branch received a counter:\n%s", out)
	}
	secondConst := strings.LastIndex(out, "const if")
	printlnThree := strings.Index(out, "println(3)")
	printlnFour := strings.Index(out, "println(4)")
	if strings.Contains(out[secondConst:printlnThree], "coverCounter") {
		t.Fatalf("dead const-if 3.0/2 == 1 then branch received a counter:\n%s", out)
	}
	if !strings.Contains(out[printlnThree:printlnFour], "coverCounter") {
		t.Fatalf("live const-if 3.0/2 == 1 else branch lost its counter:\n%s", out)
	}
}

func TestAnnotateCoverSwitchInterpolatedCaseRangesDoNotOverlap(t *testing.T) {
	src := `package p

func f(n int) string {
	var s string
	switch n {
	case 0:
		s = $"zero"
	case 1:
		s = "one"
	case 2:
		s = $"{n} two"
	default:
		s = $""
	}
	return s
}
`
	out, ranges := annotateCoverForTest(t, src)
	parseLoGOsForTest(t, out)

	caseAssigns := []string{
		`s = $"zero"`,
		`s = "one"`,
		`s = $"{n} two"`,
		`s = $""`,
	}
	var caseRanges []coverCounterRange
	for _, stmt := range caseAssigns {
		start := strings.Index(src, stmt)
		end := start + len(stmt)
		matched := false
		for _, r := range ranges {
			if r.start <= start && end <= r.end {
				caseRanges = append(caseRanges, r)
				matched = true
				break
			}
		}
		if !matched {
			t.Fatalf("no coverage range spans %q [%d..%d]: %#v", stmt, start, end, ranges)
		}
	}
	for i := 0; i+1 < len(caseRanges); i++ {
		if caseRanges[i].end > caseRanges[i+1].start {
			t.Fatalf("switch case range %d (%#v) overlaps next case range %d (%#v)", i, caseRanges[i], i+1, caseRanges[i+1])
		}
	}
}

func TestAnnotateCoverFieldDefaultFunctionLiteral(t *testing.T) {
	src := `package p

type S struct { F func() int = func() int { if true { return 1 }; return 2 } }

func f() int { return S{}.F() }
`
	_, ranges := annotateCoverForTest(t, src)
	for _, text := range []string{"return 1", "return 2"} {
		off := strings.Index(src, text)
		found := false
		for _, r := range ranges {
			if r.start <= off && off < r.end && r.numStmt > 0 {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("no statement-bearing coverage unit contains field-default %q at offset %d: %#v", text, off, ranges)
		}
	}
}

func TestAnnotateCoverGroupedFieldDefaultFunctionLiteralOnce(t *testing.T) {
	src := `package p

type S struct { A, B uintptr = unsafe.Sizeof(func() { println(1) }) }

func f() int { return int(S{}.A) }
`
	out, ranges := annotateCoverForTest(t, src)
	parseLoGOsForTest(t, out)
	off := strings.Index(src, "println(1)")
	covered := 0
	for _, r := range ranges {
		if r.start <= off && off < r.end {
			covered++
		}
	}
	if covered != 1 {
		t.Fatalf("grouped field default was instrumented %d times, want once: %#v", covered, ranges)
	}
}

func coverRangeAt(ranges []coverCounterRange, off int) int {
	for i, r := range ranges {
		if r.start <= off && off < r.end {
			return i
		}
	}
	return -1
}

func TestAnnotateCoverPropagatingChainLambdaSplitsBlock(t *testing.T) {
	src := `package p

func parseAll(xs []string) ([]int, error) {
	ys := xs.map(x => strconv.Atoi(x)?)
	println("done")
	return ys, nil
}
`
	_, ranges := annotateCoverForTest(t, src)
	chain := coverRangeAt(ranges, strings.Index(src, "ys :="))
	after := coverRangeAt(ranges, strings.Index(src, "println(\"done\")"))
	if chain < 0 || after < 0 {
		t.Fatalf("missing chain or following coverage range: %#v", ranges)
	}
	if chain == after {
		t.Fatalf("propagating chain and following statement share coverage range %#v", ranges[chain])
	}
}

func TestAnnotateCoverDeferredArgumentTrySplitsBlock(t *testing.T) {
	src := `package p

func f(load func(string, int) (int, error), note func(string, int)) (int, error) {
	defer note("d", switch n := load("s", 1)?; n { case 7 => 70; default => 1 })
	return 5, nil
}
`
	_, ranges := annotateCoverForTest(t, src)
	deferOff := coverRangeAt(ranges, strings.Index(src, "defer note"))
	ret := coverRangeAt(ranges, strings.Index(src, "return 5"))
	if deferOff < 0 || ret < 0 {
		t.Fatalf("missing defer or return coverage range: %#v", ranges)
	}
	if deferOff == ret {
		t.Fatalf("immediately evaluated defer argument and following return share coverage range %#v", ranges[deferOff])
	}
}

func TestAnnotateCoverDeferredCalleeTrySplitsBlock(t *testing.T) {
	src := `package p

func f(load func(string, int) (int, error), note func(), schedule func(func(int) (int, error)), scheduleBlock func(func(int))) (int, error) {
	defer (switch n := load("s", 1)?; n { case 7 => note; default => note })()
	println("after")
	defer schedule(x => load("s", x)?)
	println("together")
	defer func() error {
		_ = load("s", 2)?
		return nil
	}()
	println("after-defer-closure")
	go func() {
		println("go-body")
	}()
	println("after-go-closure")
	errdefer func() {
		println("errdefer-body")
	}()
	println("after-errdefer-closure")
	{
		scope defer func() {
			println("scopedefer-body")
		}()
		println("after-scopedefer-closure")
	}
	defer scheduleBlock(x => {
		println(x, "block-lambda-body")
	})
	println("after-block-lambda")
	return 5, nil
}
`
	out, ranges := annotateCoverForTest(t, src)
	parseLoGOsForTest(t, out)
	deferCallee := coverRangeAt(ranges, strings.Index(src, "defer (switch"))
	after := coverRangeAt(ranges, strings.Index(src, `println("after")`))
	if deferCallee < 0 || after < 0 {
		t.Fatalf("missing deferred callee or following coverage range: %#v", ranges)
	}
	if deferCallee == after {
		t.Fatalf("immediately evaluated defer callee and following statement share coverage range %#v", ranges[deferCallee])
	}
	deferLambda := coverRangeAt(ranges, strings.Index(src, "defer schedule("))
	together := coverRangeAt(ranges, strings.Index(src, `println("together")`))
	if deferLambda < 0 || together < 0 {
		t.Fatalf("missing deferred expression-lambda or following coverage range: %#v", ranges)
	}
	if deferLambda != together {
		t.Fatalf("deferred expression-lambda propagation unexpectedly split enclosing block: %#v vs %#v", ranges[deferLambda], ranges[together])
	}
	for _, tc := range []struct {
		outerNeedle string
		braceNeedle string
		innerNeedle string
		afterNeedle string
	}{
		{"defer func() error", "defer func() error {", `_ = load("s", 2)?`, `println("after-defer-closure")`},
		{"go func()", "go func() {", `println("go-body")`, `println("after-go-closure")`},
		{"errdefer func()", "errdefer func() {", `println("errdefer-body")`, `println("after-errdefer-closure")`},
		{"scope defer func()", "scope defer func() {", `println("scopedefer-body")`, `println("after-scopedefer-closure")`},
		{"defer scheduleBlock(", "defer scheduleBlock(x => {", `println(x, "block-lambda-body")`, `println("after-block-lambda")`},
	} {
		outerIdx := coverRangeAt(ranges, strings.Index(src, tc.outerNeedle))
		afterIdx := coverRangeAt(ranges, strings.Index(src, tc.afterNeedle))
		braceOff := strings.Index(src, tc.braceNeedle) + len(tc.braceNeedle) - 1
		innerOff := strings.Index(src, tc.innerNeedle)
		if outerIdx < 0 || afterIdx < 0 || braceOff < 0 || innerOff < 0 {
			t.Fatalf("missing range or offset for %q: outer=%d after=%d brace=%d inner=%d ranges=%#v", tc.outerNeedle, outerIdx, afterIdx, braceOff, innerOff, ranges)
		}
		if ranges[outerIdx].end > braceOff+1 {
			t.Fatalf("outer range %#v for %q extended past closure '{' at %d", ranges[outerIdx], tc.outerNeedle, braceOff)
		}
		if outerIdx == afterIdx {
			t.Fatalf("outer range %#v for %q merged across block literal into %q", ranges[outerIdx], tc.outerNeedle, tc.afterNeedle)
		}
		containing := 0
		for _, r := range ranges {
			if r.start <= innerOff && innerOff < r.end {
				containing++
			}
		}
		if containing != 1 {
			t.Fatalf("closure body %q covered by %d ranges, want 1 (non-overlapping): %#v", tc.innerNeedle, containing, ranges)
		}
	}
}

func TestAnnotateCoverInlineStructCompositeLitFieldDefault(t *testing.T) {
	src := `package p

func f() int {
	s := struct { F func() int = func() int { if true { return 1 }; return 2 } }{}
	g := struct { A, B uintptr = unsafe.Sizeof(func() { println(9) }) }{}
	_ = g
	return s.F()
}
`
	out, ranges := annotateCoverForTest(t, src)
	parseLoGOsForTest(t, out)
	for _, text := range []string{"return 1", "return 2", "return s.F()"} {
		off := strings.Index(src, text)
		found := false
		for _, r := range ranges {
			if r.start <= off && off < r.end && r.numStmt > 0 {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("no statement-bearing coverage unit contains inline field-default %q at offset %d: %#v", text, off, ranges)
		}
	}
	groupedOff := strings.Index(src, "println(9)")
	covered := 0
	for _, r := range ranges {
		if r.start <= groupedOff && groupedOff < r.end {
			covered++
		}
	}
	if covered != 1 {
		t.Fatalf("inline grouped field default was instrumented %d times, want once: %#v", covered, ranges)
	}
}

func TestAnnotateCoverConstIfShadowedBoolSelectsLiveBranch(t *testing.T) {
	src := `package p

func localShadow() {
	const true = 1 == 2
	const if true {
		println("dead-local")
	} else {
		println("live-local")
	}
}

func pkgShadow() {
	const if false {
		println("live-pkg")
	} else {
		println("dead-pkg")
	}
}

func unknownShadow() {
	const true = computeConst()
	const if true {
		println("keep-then")
	} else {
		println("keep-else")
	}
}

const false = 1 == 1
`
	out, ranges := annotateCoverForTest(t, src)
	parseLoGOsForTest(t, out)
	hasStmtRange := func(needle string) bool {
		off := strings.Index(src, needle)
		if off < 0 {
			t.Fatalf("missing %q in test source", needle)
		}
		for _, r := range ranges {
			if r.start <= off && off < r.end && r.numStmt > 0 {
				return true
			}
		}
		return false
	}
	if hasStmtRange(`println("dead-local")`) {
		t.Errorf("dead branch under local `const true = 1 == 2` received a counter:\n%s", out)
	}
	if !hasStmtRange(`println("live-local")`) {
		t.Errorf("live branch under local `const true = 1 == 2` lost its counter:\n%s", out)
	}
	if !hasStmtRange(`println("live-pkg")`) {
		t.Errorf("live branch under package `const false = 1 == 1` lost its counter:\n%s", out)
	}
	if hasStmtRange(`println("dead-pkg")`) {
		t.Errorf("dead branch under package `const false = 1 == 1` received a counter:\n%s", out)
	}
	if !hasStmtRange(`println("keep-then")`) || !hasStmtRange(`println("keep-else")`) {
		t.Errorf("non-evaluable shadowed `const true` pruned a potentially live branch:\n%s", out)
	}
}

func TestAnnotateCoverConstSwitchDropsDiscardedCases(t *testing.T) {
	src := `package p

type StrAlias = string
type MyInt int

func concrete() {
	const switch int {
	case int:
		println("live-int")
	case string:
		println("dead-string")
	}
	const switch StrAlias {
	case int, string:
		println("live-alias")
	default:
		println("dead-default")
	}
	const switch MyInt {
	case int:
		println("dead-exact")
	case ~int:
		println("live-tilde")
	default:
		println("dead-tilde-default")
	}
	const switch float64 {
	case int:
		println("dead-no-match-1")
	case string:
		println("dead-no-match-2")
	}
}

func genericSwitch[T any]() {
	const switch T {
	case int:
		println("runtime-int")
	case string:
		println("runtime-string")
	}
}
`
	out, ranges := annotateCoverForTest(t, src)
	parseLoGOsForTest(t, out)
	hasStmtRange := func(needle string) bool {
		off := strings.Index(src, needle)
		if off < 0 {
			t.Fatalf("missing %q in test source", needle)
		}
		for _, r := range ranges {
			if r.start <= off && off < r.end && r.numStmt > 0 {
				return true
			}
		}
		return false
	}
	for _, live := range []string{
		`println("live-int")`,
		`println("live-alias")`,
		`println("live-tilde")`,
		`println("runtime-int")`,
		`println("runtime-string")`,
	} {
		if !hasStmtRange(live) {
			t.Errorf("live const-switch case %s lost its coverage unit:\n%s", live, out)
		}
	}
	for _, dead := range []string{
		`println("dead-string")`,
		`println("dead-default")`,
		`println("dead-exact")`,
		`println("dead-tilde-default")`,
		`println("dead-no-match-1")`,
		`println("dead-no-match-2")`,
	} {
		if hasStmtRange(dead) {
			t.Errorf("statically discarded const-switch case %s received a coverage unit:\n%s", dead, out)
		}
	}
}

func TestAnnotateCoverConstIfTypedUnsignedComplementAndFloatDiv(t *testing.T) {
	src := `package p

const pkgHalf float64 = 1
const (
	grpA float64 = 1
	grpB
	grpUntyped = 1
)

func f() {
	const mask uint8 = 0
	const if ^mask == 255 {
		println("live-u8")
	} else {
		println("dead-u8")
	}

	const archMask uint = 0
	const if ^archMask == 255 {
		println("keep-arch-then")
	} else {
		println("keep-arch-else")
	}

	const localHalf float64 = 1
	const if localHalf/2 > 0 {
		println("live-local-f64")
	} else {
		println("dead-local-f64")
	}

	const if pkgHalf/2 > 0 {
		println("live-pkg-f64")
	} else {
		println("dead-pkg-f64")
	}

	const if grpB/2 > 0 {
		println("live-grp-f64")
	} else {
		println("dead-grp-f64")
	}

	const if grpUntyped/2 > 0 {
		println("dead-grp-untyped")
	} else {
		println("live-grp-untyped")
	}

	const if float64(1)/2 > 0 {
		println("live-conv-f64")
	} else {
		println("dead-conv-f64")
	}
}
`
	out, ranges := annotateCoverForTest(t, src)
	parseLoGOsForTest(t, out)
	hasStmtRange := func(needle string) bool {
		off := strings.Index(src, needle)
		if off < 0 {
			t.Fatalf("missing %q in test source", needle)
		}
		for _, r := range ranges {
			if r.start <= off && off < r.end && r.numStmt > 0 {
				return true
			}
		}
		return false
	}
	for _, live := range []string{
		`println("live-u8")`,
		`println("keep-arch-then")`,
		`println("keep-arch-else")`,
		`println("live-local-f64")`,
		`println("live-pkg-f64")`,
		`println("live-grp-f64")`,
		`println("live-grp-untyped")`,
		`println("live-conv-f64")`,
	} {
		if !hasStmtRange(live) {
			t.Errorf("expected live/conservative branch %s to keep counter:\n%s", live, out)
		}
	}
	for _, dead := range []string{
		`println("dead-u8")`,
		`println("dead-local-f64")`,
		`println("dead-pkg-f64")`,
		`println("dead-grp-f64")`,
		`println("dead-grp-untyped")`,
		`println("dead-conv-f64")`,
	} {
		if hasStmtRange(dead) {
			t.Errorf("expected dead branch %s to be pruned:\n%s", dead, out)
		}
	}
}

func TestAnnotateCoverConstSwitchPointerMethodAndInterfaceIdentity(t *testing.T) {
	src := `package p

type S struct{}

func (*S) M() {}

func f() {
	const switch *S {
	case interface{ M() }:
		println("keep-ptr-method")
	default:
		println("keep-ptr-default")
	}

	const switch *struct{ S } {
	case interface{ M() }:
		println("keep-embed-ptr-method")
	default:
		println("keep-embed-ptr-default")
	}

	const switch *int {
	case interface{ M() }:
		println("dead-int-ptr-method")
	default:
		println("live-int-ptr-default")
	}

	const switch []interface{ M() } {
	case []interface{ N() }:
		println("keep-slice-iface-1")
	case []interface{ M() }:
		println("keep-slice-iface-2")
	}

	const switch []error {
	case []interface{ Error() string }:
		println("keep-slice-err-1")
	default:
		println("keep-slice-err-2")
	}
}
`
	out, ranges := annotateCoverForTest(t, src)
	parseLoGOsForTest(t, out)
	hasStmtRange := func(needle string) bool {
		off := strings.Index(src, needle)
		if off < 0 {
			t.Fatalf("missing %q in test source", needle)
		}
		for _, r := range ranges {
			if r.start <= off && off < r.end && r.numStmt > 0 {
				return true
			}
		}
		return false
	}
	for _, live := range []string{
		`println("keep-ptr-method")`,
		`println("keep-ptr-default")`,
		`println("keep-embed-ptr-method")`,
		`println("keep-embed-ptr-default")`,
		`println("live-int-ptr-default")`,
		`println("keep-slice-iface-1")`,
		`println("keep-slice-iface-2")`,
		`println("keep-slice-err-1")`,
		`println("keep-slice-err-2")`,
	} {
		if !hasStmtRange(live) {
			t.Errorf("expected live/conservative case %s to keep counter:\n%s", live, out)
		}
	}
	if hasStmtRange(`println("dead-int-ptr-method")`) {
		t.Errorf("expected *int against method interface to be pruned:\n%s", out)
	}
}

func TestAnnotateCoverPeerFileAndIncompletePkgUniverseShadowing(t *testing.T) {
	peerGo := `package p

type byte string
const true = 1 == 2
`
	src := `package p

func f() {
	const switch byte {
	case uint8:
		println("dead-peer-uint8")
	case string:
		println("dead-peer-exact-string")
	case ~string:
		println("live-peer-tilde-string")
	}

	const if true {
		println("dead-peer-true")
	} else {
		println("live-peer-false")
	}
}
`
	peers := []CoverPeerFile{
		{Name: "peer.go", Content: []byte(peerGo)},
		{Name: "main.lgo", Content: []byte(src)},
	}
	out, ranges := annotateCoverWithPeersForTest(t, "main.lgo", src, peers, false)
	parseLoGOsForTest(t, out)
	hasStmtRange := func(rs []coverCounterRange, needle string) bool {
		off := strings.Index(src, needle)
		if off < 0 {
			t.Fatalf("missing %q in test source", needle)
		}
		for _, r := range rs {
			if r.start <= off && off < r.end && r.numStmt > 0 {
				return true
			}
		}
		return false
	}
	if !hasStmtRange(ranges, `println("live-peer-tilde-string")`) || !hasStmtRange(ranges, `println("live-peer-false")`) {
		t.Errorf("peer-shadowed live branches lost counters:\n%s", out)
	}
	for _, dead := range []string{
		`println("dead-peer-uint8")`,
		`println("dead-peer-exact-string")`,
		`println("dead-peer-true")`,
	} {
		if hasStmtRange(ranges, dead) {
			t.Errorf("peer-shadowed dead branch %s received a counter:\n%s", dead, out)
		}
	}

	outInc, rangesInc := annotateCoverWithPeersForTest(t, "main.lgo", src, nil, true)
	parseLoGOsForTest(t, outInc)
	for _, kept := range []string{
		`println("dead-peer-uint8")`,
		`println("dead-peer-exact-string")`,
		`println("live-peer-tilde-string")`,
		`println("dead-peer-true")`,
		`println("live-peer-false")`,
	} {
		if !hasStmtRange(rangesInc, kept) {
			t.Errorf("IncompletePkg pruned branch %s without full package scope:\n%s", kept, outInc)
		}
	}
}

func TestAnnotateCoverTypeParamShadowingInFieldDefaults(t *testing.T) {
	src := `package p

type Box[int any] struct {
	F func() = func() {
		const switch int {
		case string:
			println("pkg-box-string")
		default:
			println("pkg-box-default")
		}
	}
}

type AliasBox[int any] = struct {
	F func() = func() {
		const switch int {
		case string:
			println("pkg-alias-string")
		default:
			println("pkg-alias-default")
		}
	}
}

func genericSig[int any](cfg struct {
	F func() = func() {
		const switch int {
		case string:
			println("sig-fn-string")
		default:
			println("sig-fn-default")
		}
	}
}) {
	_ = cfg
}

func (b Box[int]) methodSig(cfg struct {
	F func() = func() {
		const switch int {
		case string:
			println("sig-recv-string")
		default:
			println("sig-recv-default")
		}
	}
}) {
	_ = cfg
}

func localGeneric() {
	type LocalBox[int any] struct {
		F func() = func() {
			const switch int {
			case string:
				println("local-box-string")
			default:
				println("local-box-default")
			}
		}
	}
	type LocalAlias[int any] = struct {
		F func() = func() {
			const switch int {
			case string:
				println("local-alias-string")
			default:
				println("local-alias-default")
			}
		}
	}
	const switch int {
	case int:
		println("after-local-int")
	case string:
		println("after-local-dead-string")
	}
}
`
	out, ranges := annotateCoverForTest(t, src)
	parseLoGOsForTest(t, out)
	hasStmtRange := func(needle string) bool {
		off := strings.Index(src, needle)
		if off < 0 {
			t.Fatalf("missing %q in test source", needle)
		}
		for _, r := range ranges {
			if r.start <= off && off < r.end && r.numStmt > 0 {
				return true
			}
		}
		return false
	}
	for _, live := range []string{
		`println("pkg-box-string")`,
		`println("pkg-box-default")`,
		`println("pkg-alias-string")`,
		`println("pkg-alias-default")`,
		`println("sig-fn-string")`,
		`println("sig-fn-default")`,
		`println("sig-recv-string")`,
		`println("sig-recv-default")`,
		`println("local-box-string")`,
		`println("local-box-default")`,
		`println("local-alias-string")`,
		`println("local-alias-default")`,
		`println("after-local-int")`,
	} {
		if !hasStmtRange(live) {
			t.Errorf("expected generic/live branch %s to keep counter:\n%s", live, out)
		}
	}
	if hasStmtRange(`println("after-local-dead-string")`) {
		t.Errorf("type parameter leaked into enclosing block scope:\n%s", out)
	}
}

func TestAnnotateCoverWordSizedConstants32And64Bit(t *testing.T) {
	if got := CoverWordBytesForArch("amd64"); got != 8 {
		t.Fatalf("CoverWordBytesForArch(amd64) = %d, want 8", got)
	}
	if got := CoverWordBytesForArch("386"); got != 4 {
		t.Fatalf("CoverWordBytesForArch(386) = %d, want 4", got)
	}
	if got := CoverWordBytesForArch("unknown"); got != 0 {
		t.Fatalf("CoverWordBytesForArch(unknown) = %d, want 0", got)
	}

	src64 := `package p

const pkgBig int = 5000000000

func f() {
	const localBig int = 5000000000
	const localBigU uint = 5000000000
	const ptrZero uintptr = 0

	const if pkgBig > 0 {
		println("live-pkg-64")
	} else {
		println("dead-pkg-64")
	}

	const if localBig > 0 {
		println("live-local-64")
	} else {
		println("dead-local-64")
	}

	const if localBigU > 0 {
		println("live-uint-64")
	} else {
		println("dead-uint-64")
	}

	const if ^ptrZero>>63 == 1 {
		println("live-ptr-64")
	} else {
		println("dead-ptr-64")
	}
}
`
	hasRange := func(src string, ranges []coverCounterRange, needle string) bool {
		off := strings.Index(src, needle)
		if off < 0 {
			t.Fatalf("missing %q in test source", needle)
		}
		for _, r := range ranges {
			if r.start <= off && off < r.end && r.numStmt > 0 {
				return true
			}
		}
		return false
	}

	out64, ranges64 := annotateCoverWithOptsForTest(t, "test.lgo", src64, nil, false, 8)
	parseLoGOsForTest(t, out64)
	for _, live := range []string{
		`println("live-pkg-64")`,
		`println("live-local-64")`,
		`println("live-uint-64")`,
		`println("live-ptr-64")`,
	} {
		if !hasRange(src64, ranges64, live) {
			t.Errorf("64-bit target lost counter on %s:\n%s", live, out64)
		}
	}
	for _, dead := range []string{
		`println("dead-pkg-64")`,
		`println("dead-local-64")`,
		`println("dead-uint-64")`,
		`println("dead-ptr-64")`,
	} {
		if hasRange(src64, ranges64, dead) {
			t.Errorf("64-bit target counted dead branch %s:\n%s", dead, out64)
		}
	}

	outUnknown, rangesUnknown := annotateCoverWithOptsForTest(t, "test.lgo", src64, nil, false, 0)
	parseLoGOsForTest(t, outUnknown)
	for _, kept := range []string{
		`println("live-pkg-64")`,
		`println("dead-pkg-64")`,
		`println("live-local-64")`,
		`println("dead-local-64")`,
		`println("live-uint-64")`,
		`println("dead-uint-64")`,
		`println("live-ptr-64")`,
		`println("dead-ptr-64")`,
	} {
		if !hasRange(src64, rangesUnknown, kept) {
			t.Errorf("unknown word size failed conservative fallback on %s:\n%s", kept, outUnknown)
		}
	}

	src32 := `package p

func f() {
	const uZero uint = 0
	const ptrZero uintptr = 0

	const if ^uZero == 1<<32-1 {
		println("live-uint-32")
	} else {
		println("dead-uint-32")
	}

	const if ^ptrZero>>63 == 0 {
		println("live-ptr-32")
	} else {
		println("dead-ptr-32")
	}
}
`
	out32, ranges32 := annotateCoverWithOptsForTest(t, "test.lgo", src32, nil, false, 4)
	parseLoGOsForTest(t, out32)
	for _, live := range []string{
		`println("live-uint-32")`,
		`println("live-ptr-32")`,
	} {
		if !hasRange(src32, ranges32, live) {
			t.Errorf("32-bit target lost counter on %s:\n%s", live, out32)
		}
	}
	for _, dead := range []string{
		`println("dead-uint-32")`,
		`println("dead-ptr-32")`,
	} {
		if hasRange(src32, ranges32, dead) {
			t.Errorf("32-bit target counted dead branch %s:\n%s", dead, out32)
		}
	}
}

func TestAnnotateCoverLocalTypeUsesDeclarationTimeScope(t *testing.T) {
	src := `package p

const N = 1

func f() {
	type S [][N]int
	const N = 2
	const switch S {
	case ~[][1]int:
		println("live-declaration-scope")
	default:
		println("dead-declaration-scope")
	}
}
`
	out, ranges := annotateCoverForTest(t, src)
	parseLoGOsForTest(t, out)
	hasStmtRange := func(needle string) bool {
		off := strings.Index(src, needle)
		if off < 0 {
			t.Fatalf("missing %q in test source", needle)
		}
		for _, r := range ranges {
			if r.start <= off && off < r.end && r.numStmt > 0 {
				return true
			}
		}
		return false
	}
	if !hasStmtRange(`println("live-declaration-scope")`) {
		t.Errorf("live arm using declaration-time constants lost its counter:\n%s", out)
	}
	if hasStmtRange(`println("dead-declaration-scope")`) {
		t.Errorf("dead arm using declaration-time constants received a counter:\n%s", out)
	}
}

func TestAnnotateCoverConstSwitchRecursiveGenericUnionsAndAnyUnion(t *testing.T) {
	src := `package p

type Scalar = interface{ int | string }
type Node[T any] struct {
	Next *Node[Scalar]
}

type Reader = interface{ Read([]byte) (int, error) }
type MethodNode[T any] struct {
	Next *MethodNode[Reader]
}

type PolyChain[T any] struct {
	Next *PolyChain[*T]
}

func f() {
	const switch Node[int] {
	case Node[int]:
		println("live-node-int")
	case Node[string]:
		println("dead-node-string")
	}

	const switch MethodNode[int] {
	case MethodNode[int]:
		println("keep-mnode-int")
	case MethodNode[string]:
		println("keep-mnode-string")
	}

	const switch PolyChain[int] {
	case PolyChain[int]:
		println("keep-poly-int")
	default:
		println("keep-poly-default")
	}

	const switch string {
	case interface{ any | int }:
		println("live-union-any")
	default:
		println("dead-union-any")
	}

	const switch error {
	case interface{ int | any }:
		println("live-iface-union-any")
	default:
		println("dead-iface-union-any")
	}

	const switch int {
	default:
		println("dead-early-default")
	case int:
		println("live-after-default")
	}
}
`
	out, ranges := annotateCoverForTest(t, src)
	parseLoGOsForTest(t, out)
	hasStmtRange := func(needle string) bool {
		off := strings.Index(src, needle)
		if off < 0 {
			t.Fatalf("missing %q in test source", needle)
		}
		for _, r := range ranges {
			if r.start <= off && off < r.end && r.numStmt > 0 {
				return true
			}
		}
		return false
	}
	for _, live := range []string{
		`println("live-node-int")`,
		`println("keep-mnode-int")`,
		`println("keep-mnode-string")`,
		`println("keep-poly-int")`,
		`println("keep-poly-default")`,
		`println("live-union-any")`,
		`println("live-iface-union-any")`,
		`println("live-after-default")`,
	} {
		if !hasStmtRange(live) {
			t.Errorf("expected live/conservative case %s to keep counter:\n%s", live, out)
		}
	}
	for _, dead := range []string{
		`println("dead-node-string")`,
		`println("dead-union-any")`,
		`println("dead-iface-union-any")`,
		`println("dead-early-default")`,
	} {
		if hasStmtRange(dead) {
			t.Errorf("expected dead case %s to be pruned:\n%s", dead, out)
		}
	}
}
