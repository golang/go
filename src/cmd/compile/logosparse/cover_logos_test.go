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
	content := []byte(src)
	edits := edit.NewBuffer(content)
	var ranges []coverCounterRange
	counter := 0
	h := &CoverHooks{
		Content:     content,
		PkgName:     "p",
		Mode:        "set",
		Granularity: "perblock",
		Insert:      edits.Insert,
		Replace:     edits.Replace,
		NewCounter: func(startOff, endOff, numStmt int) string {
			ranges = append(ranges, coverCounterRange{startOff, endOff, numStmt})
			text := fmt.Sprintf("coverCounter%d = 1", counter)
			counter++
			return text
		},
	}
	advanced, err := AnnotateCover("test.lgo", h, true, nil)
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
