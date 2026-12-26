// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package logosparse

import (
	"bytes"
	"cmp"
	"fmt"
	"go/constant"
	"go/scanner"
	"go/token"
	"slices"

	"cmd/compile/internal/syntax"
)

// CoverHooks supplies cmd/cover callbacks to AnnotateCover without exposing
// cmd/compile/internal/syntax outside cmd/compile.
type CoverHooks struct {
	Content       []byte
	PkgPath       string
	PkgName       string
	Mode          string
	Granularity   string
	AtomicPkgName string
	AtomicPkgPath string
	AtomicPrefix  string
	AtomicSelf    bool // atomic mode on sync/atomic itself

	Insert      func(offset int, text string)
	Replace     func(start, end int, text string)
	NewCounter  func(startOff, endOff, numStmt int) string
	PreFunc     func()
	PostFunc    func(fnOff int, funcName string, flit bool, bodyBraceOff int)
	InFuncScope func() bool
}

// CoverFuncExtent describes a function's 1-based line/column extent for cover -func.
type CoverFuncExtent struct {
	Name      string
	StartLine int
	StartCol  int
	EndLine   int
	EndCol    int
}

// FindCoverFuncs parses a LoGOs source file and returns its runtime function extents.
func FindCoverFuncs(name string) ([]CoverFuncExtent, error) {
	parsedFile, err := syntax.ParseFile(name, nil, nil, syntax.LogosMode)
	if err != nil {
		return nil, err
	}
	var funcs []CoverFuncExtent
	syntax.Inspect(parsedFile, func(n syntax.Node) bool {
		switch fn := n.(type) {
		case *syntax.ConstFuncDecl:
			return false
		case *syntax.FuncDecl:
			if fn.Body == nil {
				return false
			}
			start := fn.Pos()
			end := fn.Body.Rbrace
			funcs = append(funcs, CoverFuncExtent{
				Name:      fn.Name.Value,
				StartLine: int(start.Line()),
				StartCol:  int(start.Col()),
				EndLine:   int(end.Line()),
				EndCol:    int(end.Col()) + 1,
			})
		}
		return true
	})
	return funcs, nil
}

// AnnotateCover parses content in LogosMode and emits coverage edits through h.
// If parsing fails, advanced reports whether the LoGOs parser progressed past
// goParseErr's first error position.
func AnnotateCover(name string, h *CoverHooks, emitCounters bool, goParseErr error) (advanced bool, syntaxErr error) {
	var firstErr error
	errh := func(err error) {
		if firstErr == nil {
			firstErr = err
		}
	}
	astFile, err := syntax.Parse(syntax.NewFileBase(name), bytes.NewReader(h.Content), errh, nil, syntax.CheckBranches|syntax.LogosMode)
	if err != nil || firstErr != nil {
		if firstErr == nil {
			firstErr = err
		}
		return syntaxAdvancedPastGoParser(firstErr, goParseErr), firstErr
	}

	lf := &coverWalker{
		h:          h,
		content:    h.Content,
		masked:     maskLogosForGoScanner(h.Content),
		lineStarts: computeLineStarts(h.Content),
	}

	pkgNameEnd := lf.posOffset(syntax.EndPos(astFile.PkgName))
	if h.Mode == "atomic" && h.PkgPath != "sync/atomic" {
		h.Insert(pkgNameEnd, fmt.Sprintf("; import %s %q", h.AtomicPkgName, h.AtomicPkgPath))
	}
	if h.PkgName == "main" {
		h.Insert(pkgNameEnd, "; import _ \"runtime/coverage\"")
	}

	if emitCounters {
		lf.walkFile(astFile)
	}
	return false, nil
}

func syntaxAdvancedPastGoParser(syntaxErr, goParseErr error) bool {
	se, ok1 := syntaxErr.(syntax.Error)
	errs, ok2 := goParseErr.(scanner.ErrorList)
	if !ok1 || !ok2 || len(errs) == 0 {
		return false
	}
	gp := errs[0].Pos
	if int(se.Pos.Line()) != gp.Line {
		return int(se.Pos.Line()) > gp.Line
	}
	return int(se.Pos.Col()) > gp.Column
}

type coverRange struct {
	posOff int
	endOff int
}

type coverRangeStmts struct {
	coverRange
	numStmt int
}

const coverElseIfMarker = "/*logos:cover-else-if*/"

type coverWalker struct {
	h          *CoverHooks
	content    []byte
	masked     []byte
	lineStarts []int
}

func computeLineStarts(src []byte) []int {
	starts := []int{0}
	for i, b := range src {
		if b == '\n' {
			starts = append(starts, i+1)
		}
	}
	return starts
}

func (lf *coverWalker) stmtStartOffset(st syntax.Stmt) int {
	switch n := st.(type) {
	case *syntax.LabeledStmt:
		return lf.posOffset(n.Label.Pos())
	case *syntax.ExprStmt:
		return lf.posOffset(coverExprStartPos(n.X))
	case *syntax.AssignStmt:
		return lf.posOffset(coverExprStartPos(n.Lhs))
	case *syntax.SendStmt:
		return lf.posOffset(coverExprStartPos(n.Chan))
	}
	return lf.posOffset(syntax.StartPos(st))
}

func coverExprStartPos(e syntax.Expr) syntax.Pos {
	switch n := e.(type) {
	case *syntax.CompositeLit:
		if n.Type != nil {
			return coverExprStartPos(n.Type)
		}
	case *syntax.KeyValueExpr:
		return coverExprStartPos(n.Key)
	case *syntax.SelectorExpr:
		return coverExprStartPos(n.X)
	case *syntax.IndexExpr:
		return coverExprStartPos(n.X)
	case *syntax.SliceExpr:
		return coverExprStartPos(n.X)
	case *syntax.AssertExpr:
		return coverExprStartPos(n.X)
	case *syntax.TypeSwitchGuard:
		if n.Lhs != nil {
			return coverExprStartPos(n.Lhs)
		}
		return coverExprStartPos(n.X)
	case *syntax.Operation:
		if n.Y != nil {
			return coverExprStartPos(n.X)
		}
	case *syntax.CallExpr:
		return coverExprStartPos(n.Fun)
	case *syntax.ListExpr:
		if len(n.ElemList) > 0 {
			return coverExprStartPos(n.ElemList[0])
		}
	case *syntax.TryExpr:
		return coverExprStartPos(n.X)
	case *syntax.SpreadExpr:
		return coverExprStartPos(n.X)
	case *syntax.FieldProjExpr:
		return coverExprStartPos(n.X)
	case *syntax.CoalesceExpr:
		return coverExprStartPos(n.X)
	case *syntax.OptSelectExpr:
		return coverExprStartPos(n.X)
	}
	return syntax.StartPos(e)
}

func (lf *coverWalker) posOffset(pos syntax.Pos) int {
	line := int(pos.Line())
	col := int(pos.Col())
	if line < 1 {
		return 0
	}
	if line > len(lf.lineStarts) {
		return len(lf.content)
	}
	off := lf.lineStarts[line-1] + col - 1
	if off < 0 {
		return 0
	}
	if off > len(lf.content) {
		return len(lf.content)
	}
	return off
}

func (lf *coverWalker) walkFile(f *syntax.File) {
	for _, d := range f.DeclList {
		lf.walkDecl(d)
	}
}

func (lf *coverWalker) walkDecl(d syntax.Decl) {
	switch n := d.(type) {
	case *syntax.ConstFuncDecl:
		return
	case *syntax.FuncDecl:
		if n.Name.Value == "_" || n.Body == nil {
			return
		}
		fname := n.Name.Value
		if lf.h.AtomicSelf && (fname == "AddUint32" || fname == "StoreUint32") {
			return
		}
		if n.Recv != nil && n.Recv.Type != nil {
			if rname, star := logosRecvTypeName(n.Recv.Type); rname != "" {
				fname = star + rname + "." + fname
			}
		}
		walkBody := true
		if lf.h.PreFunc != nil {
			lf.h.PreFunc()
			if lf.h.Granularity == "perfunc" {
				walkBody = false
			}
		}
		if walkBody {
			lf.walkBlock(n.Body)
		}
		if lf.h.PostFunc != nil {
			lf.h.PostFunc(lf.posOffset(n.Pos()), fname, false, lf.posOffset(n.Body.Pos()))
		}
	case *syntax.VarDecl:
		if n.Values != nil {
			lf.walkExpr(n.Values)
		}
	case *syntax.ConstDecl:
		if n.Values != nil {
			lf.walkExpr(n.Values)
		}
	case *syntax.TypeDecl:
		seenDefaults := make(map[*syntax.FieldDefault]bool)
		syntax.Inspect(n.Type, func(cur syntax.Node) bool {
			if fd, ok := cur.(*syntax.FieldDefault); ok {
				if !seenDefaults[fd] {
					seenDefaults[fd] = true
					lf.walkExpr(fd.Default)
				}
				return false
			}
			return true
		})
	}
}

func logosRecvTypeName(t syntax.Expr) (name, star string) {
	for {
		switch x := t.(type) {
		case *syntax.ParenExpr:
			t = x.X
		case *syntax.ConstType:
			t = x.Elem
		case *syntax.Operation:
			if x.Op == syntax.Mul && x.Y == nil {
				star = "*"
				t = x.X
				continue
			}
			return "", ""
		case *syntax.IndexExpr:
			t = x.X
		case *syntax.Name:
			return x.Value, star
		default:
			return "", ""
		}
	}
}

func (lf *coverWalker) walkBlock(b *syntax.BlockStmt) {
	if b == nil {
		return
	}
	lbraceOff := lf.posOffset(b.Pos())
	rbraceEndOff := lf.posOffset(b.Rbrace) + 1
	lf.addCounters(lbraceOff, lbraceOff+1, rbraceEndOff, b.List, true)
	for _, s := range b.List {
		lf.walkStmt(s)
	}
}

func (lf *coverWalker) walkStmt(s syntax.Stmt) {
	if s == nil {
		return
	}
	switch n := s.(type) {
	case *syntax.BlockStmt:
		lf.walkBlock(n)
	case *syntax.LabeledStmt:
		lf.walkStmt(n.Stmt)
	case *syntax.ExprStmt:
		lf.walkExpr(n.X)
	case *syntax.SendStmt:
		lf.walkExpr(n.Chan)
		lf.walkExpr(n.Value)
	case *syntax.DeclStmt:
		for _, d := range n.DeclList {
			lf.walkDecl(d)
		}
	case *syntax.AssignStmt:
		lf.walkExpr(n.Lhs)
		if n.Rhs != nil {
			lf.walkExpr(n.Rhs)
		}
	case *syntax.CallStmt:
		lf.walkExpr(n.Call)
	case *syntax.ReturnStmt:
		if n.Results != nil {
			lf.walkExpr(n.Results)
		}
	case *syntax.ErrdeferStmt:
		lf.walkExpr(n.Call)
	case *syntax.ScopeDeferStmt:
		lf.walkExpr(n.Call)
	case *syntax.YieldStmt:
		if n.Value != nil {
			lf.walkExpr(n.Value)
		}
	case *syntax.IfStmt:
		if n.Init != nil {
			lf.walkStmt(n.Init)
		}
		lf.walkExpr(n.Cond)
		lf.walkBlock(n.Then)
		if n.Else == nil {
			return
		}
		switch stmt := n.Else.(type) {
		case *syntax.IfStmt:
			elseOffset := lf.findText(lf.posOffset(n.Then.Rbrace)+1, "else")
			if elseOffset < 0 {
				panic("lost else")
			}
			elseEnd := lf.stmtEndOffset(stmt)
			lf.h.Insert(elseOffset+4, coverElseIfMarker+"{")
			lf.h.Insert(elseEnd, "}")
			lf.addCounters(elseOffset+4, elseOffset+4, elseEnd, []syntax.Stmt{stmt}, true)
			lf.walkStmt(stmt)
		case *syntax.BlockStmt:
			lf.walkBlock(stmt)
		default:
			panic("unexpected node type in if else")
		}
	case *syntax.ConstIfStmt:
		lf.walkExpr(n.Cond)
		if live, known := coverConstBool(n.Cond); known {
			if live {
				lf.walkBlock(n.Then)
			} else if n.Else != nil {
				lf.walkStmt(n.Else)
			}
		} else {
			lf.walkBlock(n.Then)
			if n.Else != nil {
				lf.walkStmt(n.Else)
			}
		}
	case *syntax.ForStmt:
		if n.Init != nil {
			lf.walkSimpleOrRange(n.Init)
		}
		if n.Cond != nil {
			lf.walkExpr(n.Cond)
		}
		if n.Post != nil {
			lf.walkStmt(n.Post)
		}
		lf.walkBlock(n.Body)
	case *syntax.ConstForStmt:
		lf.walkExpr(n.Range)
		lf.walkBlock(n.Body)
	case *syntax.SwitchStmt:
		if n.Init != nil {
			lf.walkStmt(n.Init)
		}
		if n.Tag != nil {
			lf.walkSwitchTag(n.Tag)
		}
		if len(n.Body) == 0 {
			return
		}
		for _, clause := range n.Body {
			if clause.Cases != nil {
				lf.walkExpr(clause.Cases)
			}
			colonAfter := lf.posOffset(clause.Colon) + 1
			clauseEnd := colonAfter
			if len(clause.Body) > 0 {
				clauseEnd = lf.stmtEndOffset(clause.Body[len(clause.Body)-1])
			}
			lf.addCounters(colonAfter, colonAfter, clauseEnd, clause.Body, false)
			for _, st := range clause.Body {
				lf.walkStmt(st)
			}
		}
	case *syntax.ConstSwitchStmt:
		lf.walkSwitchTag(n.Targ)
		if len(n.Cases) == 0 {
			return
		}
		for _, clause := range n.Cases {
			colonAfter := lf.posOffset(clause.Colon) + 1
			clauseEnd := colonAfter
			if len(clause.Body) > 0 {
				clauseEnd = lf.stmtEndOffset(clause.Body[len(clause.Body)-1])
			}
			lf.addCounters(colonAfter, colonAfter, clauseEnd, clause.Body, false)
			for _, st := range clause.Body {
				lf.walkStmt(st)
			}
		}
	case *syntax.SelectStmt:
		if len(n.Body) == 0 {
			return
		}
		for _, clause := range n.Body {
			if clause.Comm != nil {
				lf.walkStmt(clause.Comm)
			}
			colonAfter := lf.posOffset(clause.Colon) + 1
			clauseEnd := colonAfter
			if len(clause.Body) > 0 {
				clauseEnd = lf.stmtEndOffset(clause.Body[len(clause.Body)-1])
			}
			lf.addCounters(colonAfter, colonAfter, clauseEnd, clause.Body, false)
			for _, st := range clause.Body {
				lf.walkStmt(st)
			}
		}
	case *syntax.GroupStmt:
		if n.Ctx != nil {
			lf.walkExpr(n.Ctx)
		}
		if n.Limit != nil {
			lf.walkExpr(n.Limit)
		}
		lf.walkBlock(n.Body)
	case *syntax.GroupChild:
		lf.walkBlock(n.Body)
	}
}

func (lf *coverWalker) walkSimpleOrRange(s syntax.SimpleStmt) {
	if rc, ok := s.(*syntax.RangeClause); ok {
		if rc.Lhs != nil {
			lf.walkExpr(rc.Lhs)
		}
		lf.walkExpr(rc.X)
		return
	}
	lf.walkStmt(s)
}

func (lf *coverWalker) walkSwitchTag(e syntax.Expr) {
	if tsg, ok := e.(*syntax.TypeSwitchGuard); ok {
		lf.walkExpr(tsg.X)
		return
	}
	lf.walkExpr(e)
}

func (lf *coverWalker) walkExpr(e syntax.Expr) {
	if e == nil {
		return
	}
	switch n := e.(type) {
	case *syntax.FuncLit:
		lf.walkFuncLitOrBlockLambda(n.Pos(), n.Body)
	case *syntax.LambdaExpr:
		if body, ok := n.Body.(*syntax.BlockStmt); ok {
			lf.walkFuncLitOrBlockLambda(n.Pos(), body)
		} else if expr, ok := n.Body.(syntax.Expr); ok {
			lf.walkExpr(expr)
		}
	case *syntax.CompositeLit:
		for _, el := range n.ElemList {
			lf.walkExpr(el)
		}
	case *syntax.KeyValueExpr:
		lf.walkExpr(n.Key)
		lf.walkExpr(n.Value)
	case *syntax.ParenExpr:
		lf.walkExpr(n.X)
	case *syntax.SelectorExpr:
		lf.walkExpr(n.X)
	case *syntax.IndexExpr:
		lf.walkExpr(n.X)
		lf.walkExpr(n.Index)
	case *syntax.SliceExpr:
		lf.walkExpr(n.X)
		for _, ix := range n.Index {
			if ix != nil {
				lf.walkExpr(ix)
			}
		}
	case *syntax.AssertExpr:
		lf.walkExpr(n.X)
	case *syntax.Operation:
		lf.walkExpr(n.X)
		if n.Y != nil {
			lf.walkExpr(n.Y)
		}
	case *syntax.CallExpr:
		lf.walkExpr(n.Fun)
		for _, arg := range n.ArgList {
			lf.walkExpr(arg)
		}
	case *syntax.ListExpr:
		for _, el := range n.ElemList {
			lf.walkExpr(el)
		}
	case *syntax.TryExpr:
		lf.walkExpr(n.X)
	case *syntax.SpreadExpr:
		lf.walkExpr(n.X)
	case *syntax.InterpExpr:
		for _, ex := range n.Exprs {
			lf.walkExpr(ex)
		}
	case *syntax.CoalesceExpr:
		lf.walkExpr(n.X)
		lf.walkExpr(n.Y)
	case *syntax.OptSelectExpr:
		lf.walkExpr(n.X)
	case *syntax.FieldProjExpr:
		lf.walkExpr(n.X)
	case *syntax.TupleLit:
		for _, el := range n.Elems {
			lf.walkExpr(el)
		}
	case *syntax.SwitchExpr:
		if n.Init != nil {
			lf.walkStmt(n.Init)
		}
		if n.Tag != nil {
			lf.walkSwitchTag(n.Tag)
		}
		for _, arm := range n.Arms {
			if arm.Cases != nil {
				lf.walkExpr(arm.Cases)
			}
			lf.walkExpr(arm.Body)
		}
	}
}

func (lf *coverWalker) walkFuncLitOrBlockLambda(pos syntax.Pos, body *syntax.BlockStmt) {
	if body == nil {
		return
	}
	if lf.h.InFuncScope != nil && lf.h.InFuncScope() {
		lf.walkBlock(body)
		return
	}
	fname := fmt.Sprintf("func.L%d.C%d", pos.Line(), pos.Col())
	if lf.h.PreFunc != nil {
		lf.h.PreFunc()
	}
	if lf.h.Granularity != "perfunc" {
		lf.walkBlock(body)
	}
	if lf.h.PostFunc != nil {
		lf.h.PostFunc(lf.posOffset(pos), fname, true, lf.posOffset(body.Pos()))
	}
}

func (lf *coverWalker) addCounters(posOff, insertOff, blockEndOff int, list []syntax.Stmt, extendToClosingBrace bool) {
	if len(list) == 0 {
		r := lf.codeRanges(insertOff, blockEndOff)[0]
		lf.h.Insert(r.posOff, lf.h.NewCounter(r.posOff, r.endOff, 0)+";")
		return
	}
	list = append([]syntax.Stmt(nil), list...)
	for {
		var last int
		endOff := blockEndOff
		for last = 0; last < len(list); last++ {
			stmt := list[last]
			endOff = lf.statementBoundaryOffset(stmt)
			if lf.endsBasicBlock(stmt) {
				if label, isLabel := stmt.(*syntax.LabeledStmt); isLabel && !lf.isControl(label.Stmt) {
					empty := &syntax.EmptyStmt{}
					empty.SetPos(syntax.StartPos(label.Stmt))
					newLabel := *label
					newLabel.Stmt = empty
					endOff = lf.stmtStartOffset(label)
					list[last] = &newLabel
					list = append(list, nil)
					copy(list[last+1:], list[last:])
					list[last+1] = label.Stmt
				}
				last++
				extendToClosingBrace = false
				break
			}
		}
		if extendToClosingBrace {
			endOff = blockEndOff
		}
		if posOff != endOff {
			ranges := lf.codeRanges(posOff, endOff)
			for i, r := range lf.mergeRangesWithinStatements(ranges, list[:last]) {
				ins := r.posOff
				if i == 0 {
					ins = insertOff
				}
				lf.h.Insert(ins, lf.h.NewCounter(r.posOff, r.endOff, r.numStmt)+";")
			}
		}
		list = list[last:]
		if len(list) == 0 {
			break
		}
		posOff = lf.stmtStartOffset(list[0])
		insertOff = posOff
	}
}

func (lf *coverWalker) codeRanges(startOffset, endOffset int) []coverRange {
	if endOffset < startOffset {
		endOffset = startOffset
	}
	src := lf.masked[startOffset:endOffset]
	scanFile := token.NewFileSet().AddFile("", -1, len(src))

	var s scanner.Scanner
	s.Init(scanFile, src, func(token.Position, string) {}, 0)

	var ranges []coverRange
	var codeStart int
	prevEndLine := 0

	for {
		pos, tok, lit := s.Scan()
		if tok == token.EOF {
			break
		}
		if tok == token.LBRACE || tok == token.RBRACE {
			continue
		}
		if tok == token.SEMICOLON && lit == "\n" {
			continue
		}

		startLine := scanFile.PositionFor(pos, false).Line
		endLine := startLine
		if tok == token.STRING {
			endLine = scanFile.PositionFor(pos+token.Pos(len(lit)), false).Line
		}

		if prevEndLine == 0 {
			codeStart = startOffset + scanFile.Offset(pos)
		} else if startLine > prevEndLine+1 {
			codeEnd := startOffset + scanFile.Offset(scanFile.LineStart(prevEndLine+1))
			ranges = append(ranges, coverRange{posOff: codeStart, endOff: codeEnd})
			codeStart = startOffset + scanFile.Offset(pos)
		}

		if endLine > prevEndLine {
			prevEndLine = endLine
		}
	}

	if prevEndLine > 0 {
		if prevEndLine < scanFile.LineCount() {
			codeEnd := startOffset + scanFile.Offset(scanFile.LineStart(prevEndLine+1))
			ranges = append(ranges, coverRange{posOff: codeStart, endOff: codeEnd})
		} else {
			ranges = append(ranges, coverRange{posOff: codeStart, endOff: endOffset})
		}
	}
	if len(ranges) == 0 {
		return []coverRange{{posOff: startOffset, endOff: startOffset}}
	}
	return ranges
}

func (lf *coverWalker) insideStatement(off int, stmts []syntax.Stmt) bool {
	i, _ := slices.BinarySearchFunc(stmts, off, func(s syntax.Stmt, p int) int {
		return cmp.Compare(lf.stmtStartOffset(s), p)
	})
	return i > 0 && off < lf.stmtEndOffset(stmts[i-1])
}

func (lf *coverWalker) mergeRangesWithinStatements(ranges []coverRange, stmts []syntax.Stmt) []coverRangeStmts {
	merged := make([]coverRangeStmts, 0, len(ranges))
	for _, r := range ranges {
		first, _ := slices.BinarySearchFunc(stmts, r.posOff, func(s syntax.Stmt, p int) int {
			return cmp.Compare(lf.stmtStartOffset(s), p)
		})
		last, _ := slices.BinarySearchFunc(stmts, r.endOff, func(s syntax.Stmt, p int) int {
			return cmp.Compare(lf.stmtStartOffset(s), p)
		})
		numStmt := last - first

		if len(merged) > 0 && lf.insideStatement(r.posOff, stmts) {
			prev := &merged[len(merged)-1]
			prev.endOff = r.endOff
			prev.numStmt += numStmt
		} else {
			merged = append(merged, coverRangeStmts{coverRange: r, numStmt: numStmt})
		}
	}
	return merged
}

func (lf *coverWalker) statementBoundaryOffset(s syntax.Stmt) int {
	switch s := s.(type) {
	case *syntax.BlockStmt:
		return lf.posOffset(s.Pos())
	case *syntax.GroupStmt:
		return lf.posOffset(s.Body.Pos())
	case *syntax.GroupChild:
		return lf.posOffset(s.Body.Pos())
	case *syntax.IfStmt:
		if found, pos := hasLogosBlockLiteral(s.Init); found {
			return lf.posOffset(pos)
		}
		if found, pos := hasLogosBlockLiteral(s.Cond); found {
			return lf.posOffset(pos)
		}
		return lf.posOffset(s.Then.Pos())
	case *syntax.ConstIfStmt:
		return lf.posOffset(s.Then.Pos())
	case *syntax.ForStmt:
		if rc, ok := s.Init.(*syntax.RangeClause); ok {
			if found, pos := hasLogosBlockLiteral(rc.X); found {
				return lf.posOffset(pos)
			}
			return lf.posOffset(s.Body.Pos())
		}
		if found, pos := hasLogosBlockLiteral(s.Init); found {
			return lf.posOffset(pos)
		}
		if found, pos := hasLogosBlockLiteral(s.Cond); found {
			return lf.posOffset(pos)
		}
		if found, pos := hasLogosBlockLiteral(s.Post); found {
			return lf.posOffset(pos)
		}
		return lf.posOffset(s.Body.Pos())
	case *syntax.ConstForStmt:
		if found, pos := hasLogosBlockLiteral(s.Range); found {
			return lf.posOffset(pos)
		}
		return lf.posOffset(s.Body.Pos())
	case *syntax.LabeledStmt:
		return lf.statementBoundaryOffset(s.Stmt)
	case *syntax.SwitchStmt:
		if found, pos := hasLogosBlockLiteral(s.Init); found {
			return lf.posOffset(pos)
		}
		if found, pos := hasLogosBlockLiteral(s.Tag); found {
			return lf.posOffset(pos)
		}
		return lf.findText(lf.posOffset(s.Pos()), "{")
	case *syntax.ConstSwitchStmt:
		return lf.posOffset(s.Lbrace)
	case *syntax.SelectStmt:
		return lf.findText(lf.posOffset(s.Pos()), "{")
	}
	if found, pos := hasLogosBlockLiteral(s); found {
		return lf.posOffset(pos)
	}
	return lf.stmtEndOffset(s)
}

func (lf *coverWalker) stmtEndOffset(s syntax.Stmt) int {
	switch n := s.(type) {
	case *syntax.EmptyStmt:
		return lf.posOffset(n.Pos())
	case *syntax.BlockStmt, *syntax.IfStmt, *syntax.ForStmt, *syntax.SwitchStmt, *syntax.SelectStmt,
		*syntax.GroupStmt, *syntax.GroupChild, *syntax.ConstForStmt:
		return lf.posOffset(syntax.EndPos(n)) + 1
	case *syntax.ConstIfStmt, *syntax.ConstSwitchStmt:
		return lf.posOffset(syntax.EndPos(n))
	case *syntax.LabeledStmt:
		return lf.stmtEndOffset(n.Stmt)
	default:
		startOff := lf.stmtStartOffset(s)
		endOff := lf.scanStmtEnd(startOff)
		if astEnd := lf.posOffset(syntax.EndPos(s)); astEnd > endOff {
			endOff = astEnd
		}
		return endOff
	}
}

func (lf *coverWalker) scanStmtEnd(startOff int) int {
	if startOff >= len(lf.masked) {
		return len(lf.masked)
	}
	seg := lf.masked[startOff:]
	scanFile := token.NewFileSet().AddFile("", -1, len(seg))
	var s scanner.Scanner
	s.Init(scanFile, seg, func(token.Position, string) {}, 0)

	parenDepth, brackDepth, braceDepth := 0, 0, 0
	lastTokEnd := startOff
	for {
		pos, tok, lit := s.Scan()
		if tok == token.EOF {
			return lastTokEnd
		}
		off := scanFile.Offset(pos)
		switch tok {
		case token.LPAREN:
			parenDepth++
			lastTokEnd = startOff + off + 1
		case token.RPAREN:
			if parenDepth > 0 {
				parenDepth--
			}
			lastTokEnd = startOff + off + 1
		case token.LBRACK:
			brackDepth++
			lastTokEnd = startOff + off + 1
		case token.RBRACK:
			if brackDepth > 0 {
				brackDepth--
			}
			lastTokEnd = startOff + off + 1
		case token.LBRACE:
			braceDepth++
			lastTokEnd = startOff + off + 1
		case token.RBRACE:
			if braceDepth == 0 && parenDepth == 0 && brackDepth == 0 {
				return lastTokEnd
			}
			if braceDepth > 0 {
				braceDepth--
			}
			lastTokEnd = startOff + off + 1
		case token.SEMICOLON:
			if parenDepth == 0 && brackDepth == 0 && braceDepth == 0 {
				return lastTokEnd
			}
			if lit != "\n" {
				lastTokEnd = startOff + off + 1
			}
		default:
			lastTokEnd = startOff + coverTokenEnd(seg, off, tok, lit)
		}
	}
}

func coverTokenEnd(seg []byte, off int, kind token.Token, lit string) int {
	switch {
	case kind == token.STRING && len(lit) > 0 && lit[0] == '`':
		if i := bytes.IndexByte(seg[off+1:], '`'); i >= 0 {
			return off + 1 + i + 1
		}
		return len(seg)
	case lit != "":
		return off + len(lit)
	default:
		s := kind.String()
		if off+len(s) <= len(seg) {
			return off + len(s)
		}
		return off + 1
	}
}

func (lf *coverWalker) endsBasicBlock(s syntax.Stmt) bool {
	switch s := s.(type) {
	case *syntax.BlockStmt, *syntax.BranchStmt, *syntax.ForStmt, *syntax.IfStmt,
		*syntax.LabeledStmt, *syntax.SwitchStmt, *syntax.SelectStmt,
		*syntax.GroupStmt, *syntax.GroupChild, *syntax.ConstIfStmt,
		*syntax.ConstForStmt, *syntax.ConstSwitchStmt, *syntax.YieldStmt:
		return true
	case *syntax.ExprStmt:
		if call, ok := s.X.(*syntax.CallExpr); ok {
			if ident, ok := call.Fun.(*syntax.Name); ok && ident.Value == "panic" && len(call.ArgList) == 1 {
				return true
			}
		}
	}
	if hasImmediateTryExpr(s) {
		return true
	}
	found, _ := hasLogosBlockLiteral(s)
	return found
}

func (lf *coverWalker) isControl(s syntax.Stmt) bool {
	switch s.(type) {
	case *syntax.ForStmt, *syntax.SwitchStmt, *syntax.SelectStmt, *syntax.ConstForStmt, *syntax.ConstSwitchStmt:
		return true
	}
	return false
}

func hasLogosBlockLiteral(n syntax.Node) (bool, syntax.Pos) {
	if n == nil {
		return false, syntax.Pos{}
	}
	var found bool
	var pos syntax.Pos
	syntax.Inspect(n, func(cur syntax.Node) bool {
		if found || cur == nil {
			return false
		}
		switch fn := cur.(type) {
		case *syntax.FuncLit:
			if fn.Body != nil {
				found = true
				pos = fn.Body.Pos()
				return false
			}
		case *syntax.LambdaExpr:
			if body, ok := fn.Body.(*syntax.BlockStmt); ok && body != nil {
				found = true
				pos = body.Pos()
				return false
			}
		}
		return true
	})
	return found, pos
}

func hasImmediateTryExpr(s syntax.Stmt) bool {
	switch n := s.(type) {
	case nil:
		return false
	case *syntax.CallStmt:
		return hasImmediateTryInDeferredCall(n.Call)
	case *syntax.ErrdeferStmt:
		return hasImmediateTryInDeferredCall(n.Call)
	case *syntax.ScopeDeferStmt:
		return hasImmediateTryInDeferredCall(n.Call)
	}
	return hasImmediateTryNode(s)
}

func hasImmediateTryInDeferredCall(e syntax.Expr) bool {
	for {
		t, ok := syntax.Unparen(e).(*syntax.TryExpr)
		if !ok {
			break
		}
		e = t.X
	}
	call, ok := syntax.Unparen(e).(*syntax.CallExpr)
	if !ok {
		return false
	}
	for _, arg := range call.ArgList {
		if hasImmediateTryNode(arg) {
			return true
		}
	}
	return false
}

func hasImmediateTryNode(n syntax.Node) bool {
	found := false
	syntax.Inspect(n, func(cur syntax.Node) bool {
		if found || cur == nil {
			return false
		}
		switch cur := cur.(type) {
		case *syntax.FuncLit, *syntax.LambdaExpr, *syntax.GroupStmt, *syntax.GroupChild:
			return false
		case *syntax.CallExpr:
			if coverChainCallTry(cur) {
				found = true
				return false
			}
		case *syntax.TryExpr:
			found = true
			return false
		}
		return true
	})
	return found
}

func coverChainCallTry(call *syntax.CallExpr) bool {
	sel, ok := syntax.Unparen(call.Fun).(*syntax.SelectorExpr)
	if !ok || sel.Sel == nil || !coverChainMethod(sel.Sel.Value) {
		return false
	}
	for _, arg := range call.ArgList {
		if lam, ok := syntax.Unparen(arg).(*syntax.LambdaExpr); ok && coverLambdaTry(lam) {
			return true
		}
	}
	return false
}

func coverChainMethod(name string) bool {
	switch name {
	case "filter", "map", "find", "any", "all", "sortBy", "first", "last", "get", "take", "drop", "sum", "count":
		return true
	}
	return false
}

func coverLambdaTry(lam *syntax.LambdaExpr) bool {
	if block, ok := lam.Body.(*syntax.BlockStmt); ok {
		found := false
		syntax.Inspect(block, func(cur syntax.Node) bool {
			if found || cur == nil {
				return false
			}
			switch cur.(type) {
			case *syntax.FuncLit, *syntax.LambdaExpr:
				return false
			case *syntax.TryExpr:
				found = true
				return false
			}
			return true
		})
		return found
	}
	if body, ok := lam.Body.(syntax.Expr); ok {
		_, ok = syntax.Unparen(body).(*syntax.TryExpr)
		return ok
	}
	return false
}

func (lf *coverWalker) findText(startOff int, text string) int {
	b := []byte(text)
	s := lf.masked
	for i := startOff; i < len(s); {
		if bytes.HasPrefix(s[i:], b) {
			return i
		}
		switch s[i] {
		case '"', '\'', '`':
			i = coverGoLitEnd(s, i)
		case '/':
			if i+1 < len(s) && (s[i+1] == '/' || s[i+1] == '*') {
				i = coverCommentEnd(s, i)
			} else {
				i++
			}
		default:
			i++
		}
	}
	return -1
}

func maskLogosForGoScanner(seg []byte) []byte {
	var out []byte
	ensureCopy := func() {
		if out == nil {
			out = append([]byte(nil), seg...)
		}
	}
	for i := 0; i < len(seg); i++ {
		if i+1 < len(seg) && seg[i] == '$' && (seg[i+1] == '"' || seg[i+1] == '`') {
			end := coverInterpLitEnd(seg, i+1)
			ensureCopy()
			maskCoverInterpLiteral(out, seg, i, end)
			i = end - 1
			continue
		}
		if i+1 < len(seg) && seg[i] == '?' && seg[i+1] == '?' {
			ensureCopy()
			out[i] = '|'
			out[i+1] = '|'
			i++
			continue
		}
		switch seg[i] {
		case '"', '\'', '`':
			i = coverGoLitEnd(seg, i) - 1
		case '/':
			if i+1 < len(seg) && (seg[i+1] == '/' || seg[i+1] == '*') {
				i = coverCommentEnd(seg, i) - 1
			}
		}
	}
	if out == nil {
		return seg
	}
	return out
}

func maskCoverInterpLiteral(out, seg []byte, start, end int) {
	if end-start < 3 || seg[end-1] != seg[start+1] {
		for i := start; i < end; i++ {
			maskCoverByte(out, i)
		}
		return
	}
	quoted := seg[start+1]
	out[start] = '('
	maskCoverByte(out, start+1)
	out[end-1] = ')'
	if start+2 >= end-1 {
		return
	}
	for i := start + 2; i < end-1; {
		if quoted != '`' && seg[i] == '\\' {
			maskCoverByte(out, i)
			i++
			if i < end-1 {
				maskCoverByte(out, i)
				i++
			}
			continue
		}
		if seg[i] == '{' && i+1 < end-1 && seg[i+1] == '{' {
			maskCoverByte(out, i)
			maskCoverByte(out, i+1)
			i += 2
			continue
		}
		if seg[i] == '}' && i+1 < end-1 && seg[i+1] == '}' {
			maskCoverByte(out, i)
			maskCoverByte(out, i+1)
			i += 2
			continue
		}
		if seg[i] != '{' {
			maskCoverByte(out, i)
			i++
			continue
		}
		exprEnd := coverInterpExprEnd(seg, i, end)
		if exprEnd <= i+1 {
			maskCoverByte(out, i)
			i++
			continue
		}
		out[i] = '('
		out[exprEnd-1] = ')'
		copy(out[i+1:exprEnd-1], maskLogosForGoScanner(seg[i+1:exprEnd-1]))
		i = exprEnd
	}
}

func coverInterpExprEnd(seg []byte, open, limit int) int {
	depth := 1
	for i := open + 1; i < limit; {
		if i+1 < limit && seg[i] == '$' && (seg[i+1] == '"' || seg[i+1] == '`') {
			i = coverInterpLitEnd(seg, i+1)
			continue
		}
		switch seg[i] {
		case '"', '\'', '`':
			i = coverGoLitEnd(seg, i)
		case '/':
			if i+1 < limit && (seg[i+1] == '/' || seg[i+1] == '*') {
				i = coverCommentEnd(seg, i)
			} else {
				i++
			}
		case '{':
			depth++
			i++
		case '}':
			depth--
			i++
			if depth == 0 {
				return i
			}
		default:
			i++
		}
	}
	return -1
}

func maskCoverByte(out []byte, off int) {
	if out[off] != '\n' {
		out[off] = ' '
	}
}

func coverInterpLitEnd(seg []byte, off int) int {
	q := seg[off]
	depth := 0
	for i := off + 1; i < len(seg); {
		switch c := seg[i]; {
		case depth == 0 && c == '\\' && q != '`':
			i += 2
		case depth == 0 && c == q:
			return i + 1
		case depth == 0 && c == '{' && i+1 < len(seg) && seg[i+1] == '{':
			i += 2
		case depth == 0 && c == '}':
			i++
			if i < len(seg) && seg[i] == '}' {
				i++
			}
		case c == '{':
			depth++
			i++
		case depth > 0 && c == '}':
			depth--
			i++
		case depth > 0 && (c == '"' || c == '\'' || c == '`'):
			i = coverGoLitEnd(seg, i)
		case depth > 0 && c == '/':
			i = coverCommentEnd(seg, i)
		default:
			i++
		}
	}
	return len(seg)
}

func coverCommentEnd(seg []byte, off int) int {
	if off+1 >= len(seg) {
		return off + 1
	}
	switch seg[off+1] {
	case '/':
		for i := off + 2; i < len(seg); i++ {
			if seg[i] == '\n' {
				return i
			}
		}
		return len(seg)
	case '*':
		for i := off + 2; i+1 < len(seg); i++ {
			if seg[i] == '*' && seg[i+1] == '/' {
				return i + 2
			}
		}
		return len(seg)
	default:
		return off + 1
	}
}

func coverGoLitEnd(seg []byte, off int) int {
	q := seg[off]
	for i := off + 1; i < len(seg); {
		switch c := seg[i]; {
		case c == '\\' && q != '`':
			i += 2
		case c == q:
			return i + 1
		default:
			i++
		}
	}
	return len(seg)
}

func coverConstBool(e syntax.Expr) (bool, bool) {
	v, ok := coverConstValue(e)
	if !ok || v.Kind() != constant.Bool {
		return false, false
	}
	return constant.BoolVal(v), true
}

func coverConstValue(e syntax.Expr) (value constant.Value, ok bool) {
	defer func() {
		if recover() != nil {
			value = nil
			ok = false
		}
	}()
	switch n := e.(type) {
	case *syntax.Name:
		switch n.Value {
		case "true":
			return constant.MakeBool(true), true
		case "false":
			return constant.MakeBool(false), true
		}
	case *syntax.BasicLit:
		var kind token.Token
		switch n.Kind {
		case syntax.IntLit:
			kind = token.INT
		case syntax.FloatLit:
			kind = token.FLOAT
		case syntax.ImagLit:
			kind = token.IMAG
		case syntax.RuneLit:
			kind = token.CHAR
		case syntax.StringLit:
			kind = token.STRING
		default:
			return nil, false
		}
		value := constant.MakeFromLiteral(n.Value, kind, 0)
		return value, value != nil
	case *syntax.ParenExpr:
		return coverConstValue(n.X)
	case *syntax.Operation:
		op, ok := coverConstToken(n.Op)
		if !ok {
			return nil, false
		}
		x, ok := coverConstValue(n.X)
		if !ok {
			return nil, false
		}
		if n.Y == nil {
			value := constant.UnaryOp(op, x, 0)
			return value, value != nil
		}
		if n.Op == syntax.AndAnd || n.Op == syntax.OrOr {
			if x.Kind() != constant.Bool {
				return nil, false
			}
			xbool := constant.BoolVal(x)
			if n.Op == syntax.AndAnd && !xbool {
				return constant.MakeBool(false), true
			}
			if n.Op == syntax.OrOr && xbool {
				return constant.MakeBool(true), true
			}
		}
		y, ok := coverConstValue(n.Y)
		if !ok {
			return nil, false
		}
		switch n.Op {
		case syntax.Eql, syntax.Neq, syntax.Lss, syntax.Leq, syntax.Gtr, syntax.Geq:
			return constant.MakeBool(constant.Compare(x, op, y)), true
		case syntax.Shl, syntax.Shr:
			shift, ok := constant.Uint64Val(y)
			if !ok || uint64(uint(shift)) != shift {
				return nil, false
			}
			value := constant.Shift(x, op, uint(shift))
			return value, value != nil && value.Kind() != constant.Unknown
		}
		if (n.Op == syntax.Div || n.Op == syntax.Rem) && constant.Sign(y) == 0 {
			return nil, false
		}
		if n.Op == syntax.Div && x.Kind() == constant.Int && y.Kind() == constant.Int {
			op = token.QUO_ASSIGN
		}
		value := constant.BinaryOp(x, op, y)
		return value, value != nil && value.Kind() != constant.Unknown
	}
	return nil, false
}

func coverConstToken(op syntax.Operator) (token.Token, bool) {
	switch op {
	case syntax.Not:
		return token.NOT, true
	case syntax.OrOr:
		return token.LOR, true
	case syntax.AndAnd:
		return token.LAND, true
	case syntax.Eql:
		return token.EQL, true
	case syntax.Neq:
		return token.NEQ, true
	case syntax.Lss:
		return token.LSS, true
	case syntax.Leq:
		return token.LEQ, true
	case syntax.Gtr:
		return token.GTR, true
	case syntax.Geq:
		return token.GEQ, true
	case syntax.Add:
		return token.ADD, true
	case syntax.Sub:
		return token.SUB, true
	case syntax.Or:
		return token.OR, true
	case syntax.Xor:
		return token.XOR, true
	case syntax.Mul:
		return token.MUL, true
	case syntax.Div:
		return token.QUO, true
	case syntax.Rem:
		return token.REM, true
	case syntax.And:
		return token.AND, true
	case syntax.AndNot:
		return token.AND_NOT, true
	case syntax.Shl:
		return token.SHL, true
	case syntax.Shr:
		return token.SHR, true
	}
	return token.ILLEGAL, false
}
