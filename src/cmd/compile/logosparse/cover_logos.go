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
	"internal/logosfile"
	"math"
	"slices"
	"strconv"
	"strings"

	"cmd/compile/internal/syntax"
)

// CoverPeerFile holds the logical filename and source bytes of a sibling file
// in the same package so package-level declarations across files participate
// in constant and type resolution before falling back to universe names.
type CoverPeerFile struct {
	Name    string
	Content []byte
}

// CoverHooks supplies cmd/cover callbacks to AnnotateCover without exposing
// cmd/compile/internal/syntax outside cmd/compile.
type CoverHooks struct {
	Content       []byte
	PeerFiles     []CoverPeerFile
	IncompletePkg bool
	WordBytes     int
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

// CoverWordBytesForArch returns the word size in bytes (4 or 8) for a known
// Go target architecture, or 0 when the architecture is unknown.
func CoverWordBytesForArch(arch string) int {
	switch arch {
	case "386", "amd64p32", "arm", "armbe", "mips", "mipsle",
		"mips64p32", "mips64p32le", "ppc", "riscv", "s390", "sparc":
		return 4
	case "amd64", "arm64", "arm64be", "loong64", "mips64", "mips64le",
		"ppc64", "ppc64le", "riscv64", "s390x", "sparc64", "wasm":
		return 8
	default:
		return 0
	}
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
		lf.walkFile(name, astFile)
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

type coverBindingKind uint8

const (
	coverBindOther coverBindingKind = iota
	coverBindConst
	coverBindType
)

type coverConstVal struct {
	val constant.Value
	typ *coverType
}

func (c coverConstVal) basic() string {
	if c.typ == nil {
		return ""
	}
	u := c.typ.underlying()
	if u == nil || u.kind != coverTypeBasic {
		return ""
	}
	return u.basic
}

type coverConstSpec struct {
	expr    syntax.Expr
	typExpr syntax.Expr
	iota    int
	scope   *coverScope
	done    bool
	ok      bool
	val     coverConstVal
}

type coverTypeBinding struct {
	decl     *syntax.TypeDecl
	scope    *coverScope
	param    bool
	resolved *coverType
}

type coverBinding struct {
	kind      coverBindingKind
	hasVal    bool
	val       coverConstVal
	constSpec *coverConstSpec
	typ       *coverTypeBinding
}

type coverScope struct {
	parent    *coverScope
	bindings  map[string]coverBinding
	dotImport bool
}

func newCoverScope(parent *coverScope) *coverScope {
	return &coverScope{parent: parent}
}

func (s *coverScope) bind(name string, b coverBinding) {
	if s == nil || name == "" || name == "_" {
		return
	}
	if s.bindings == nil {
		s.bindings = make(map[string]coverBinding)
	}
	s.bindings[name] = b
}

func (s *coverScope) lookup(name string) (coverBinding, bool) {
	for cur := s; cur != nil; cur = cur.parent {
		if b, ok := cur.bindings[name]; ok {
			return b, true
		}
	}
	return coverBinding{}, false
}

func (s *coverScope) hasDotImport() bool {
	for cur := s; cur != nil; cur = cur.parent {
		if cur.dotImport {
			return true
		}
	}
	return false
}

type coverWalker struct {
	h             *CoverHooks
	content       []byte
	masked        []byte
	lineStarts    []int
	seenDefaults  map[*syntax.FieldDefault]bool
	scope         *coverScope
	resolving     map[*coverConstSpec]bool
	incompletePkg bool
}

func (lf *coverWalker) unresolvedUniverse(scope *coverScope) bool {
	if lf.h != nil && lf.h.IncompletePkg {
		return true
	}
	return lf.incompletePkg || scope.hasDotImport()
}

func (lf *coverWalker) wordBytes() int {
	if lf.h == nil {
		return 0
	}
	switch lf.h.WordBytes {
	case 4, 8:
		return lf.h.WordBytes
	default:
		return 0
	}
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

func (lf *coverWalker) walkFile(name string, f *syntax.File) {
	pkgScope := newCoverScope(nil)
	if lf.h != nil {
		for _, peer := range lf.h.PeerFiles {
			if peer.Name == name {
				continue
			}
			var peerFirstErr error
			peerErrh := func(err error) {
				if peerFirstErr == nil {
					peerFirstErr = err
				}
			}
			var mode syntax.Mode
			if logosfile.Is(peer.Name) {
				mode = syntax.LogosMode
			}
			peerFile, err := syntax.Parse(syntax.NewFileBase(peer.Name), bytes.NewReader(peer.Content), peerErrh, nil, mode)
			if err != nil || peerFirstErr != nil || peerFile == nil {
				lf.incompletePkg = true
				continue
			}
			peerScope := newCoverScope(pkgScope)
			lf.initFileScopes(peerFile, pkgScope, peerScope)
		}
	}
	fileScope := newCoverScope(pkgScope)
	lf.initFileScopes(f, pkgScope, fileScope)
	lf.scope = fileScope
	for _, d := range f.DeclList {
		lf.walkDecl(d)
	}
}

func coverImportPkgName(d *syntax.ImportDecl) string {
	if d == nil {
		return ""
	}
	if d.LocalPkgName != nil {
		return d.LocalPkgName.Value
	}
	if d.Path == nil || d.Path.Bad {
		return ""
	}
	path, err := strconv.Unquote(d.Path.Value)
	if err != nil || path == "" {
		return ""
	}
	if i := strings.LastIndexByte(path, '/'); i >= 0 {
		path = path[i+1:]
	}
	if !token.IsIdentifier(path) {
		return ""
	}
	return path
}

func coverUnpackListExpr(e syntax.Expr) []syntax.Expr {
	if e == nil {
		return nil
	}
	if list, ok := e.(*syntax.ListExpr); ok {
		return list.ElemList
	}
	return []syntax.Expr{e}
}

func (lf *coverWalker) initFileScopes(f *syntax.File, pkgScope, fileScope *coverScope) {
	var prevGroup *syntax.Group
	var prevValues syntax.Expr
	var prevType syntax.Expr
	constIota := 0
	for _, d := range f.DeclList {
		switch n := d.(type) {
		case *syntax.ImportDecl:
			if n.LocalPkgName != nil && n.LocalPkgName.Value == "." {
				fileScope.dotImport = true
			} else if name := coverImportPkgName(n); name != "" && name != "_" && name != "." {
				fileScope.bind(name, coverBinding{kind: coverBindOther})
			}
		case *syntax.ConstFuncDecl:
			if n.Func != nil && n.Func.Recv == nil && n.Func.Name != nil && n.Func.Name.Value != "_" {
				pkgScope.bind(n.Func.Name.Value, coverBinding{kind: coverBindOther})
			}
		case *syntax.FuncDecl:
			if n.Recv == nil && n.Name != nil && n.Name.Value != "_" {
				pkgScope.bind(n.Name.Value, coverBinding{kind: coverBindOther})
			}
		case *syntax.VarDecl:
			for _, name := range n.NameList {
				if name != nil && name.Value != "_" {
					pkgScope.bind(name.Value, coverBinding{kind: coverBindOther})
				}
			}
		case *syntax.TypeDecl:
			if n.Name != nil && n.Name.Value != "_" {
				pkgScope.bind(n.Name.Value, coverBinding{
					kind: coverBindType,
					typ:  &coverTypeBinding{decl: n, scope: fileScope},
				})
			}
		case *syntax.ConstDecl:
			var vals, typExpr syntax.Expr
			if n.Group == nil {
				prevGroup = nil
				prevValues = nil
				prevType = nil
				constIota = 0
				vals = n.Values
				typExpr = n.Type
			} else {
				if n.Group != prevGroup {
					prevGroup = n.Group
					prevValues = nil
					prevType = nil
					constIota = 0
				} else {
					constIota++
				}
				if n.Values != nil {
					prevValues = n.Values
					prevType = n.Type
				}
				vals = prevValues
				typExpr = prevType
			}
			exprs := coverUnpackListExpr(vals)
			for i, name := range n.NameList {
				if name == nil || name.Value == "_" {
					continue
				}
				if i < len(exprs) {
					pkgScope.bind(name.Value, coverBinding{
						kind: coverBindConst,
						constSpec: &coverConstSpec{
							expr:    exprs[i],
							typExpr: typExpr,
							iota:    constIota,
							scope:   fileScope,
						},
					})
				} else {
					pkgScope.bind(name.Value, coverBinding{kind: coverBindOther})
				}
			}
		}
	}
}

func (lf *coverWalker) walkTypeDefaults(t syntax.Expr) {
	if t == nil {
		return
	}
	syntax.Inspect(t, func(cur syntax.Node) bool {
		if fd, ok := cur.(*syntax.FieldDefault); ok {
			lf.walkTypeDefaults(fd.Type)
			if !lf.seenDefaults[fd] {
				if lf.seenDefaults == nil {
					lf.seenDefaults = make(map[*syntax.FieldDefault]bool)
				}
				lf.seenDefaults[fd] = true
				lf.walkExpr(fd.Default)
			}
			return false
		}
		return true
	})
}

func (lf *coverWalker) walkFieldListDefaults(list []*syntax.Field) {
	for _, f := range list {
		if f != nil {
			lf.walkTypeDefaults(f.Type)
		}
	}
}

func (lf *coverWalker) bindTypeParamList(scope *coverScope, list []*syntax.Field) {
	if scope == nil {
		return
	}
	for _, tp := range list {
		if tp != nil && tp.Name != nil && tp.Name.Value != "_" {
			scope.bind(tp.Name.Value, coverBinding{
				kind: coverBindType,
				typ:  &coverTypeBinding{param: true},
			})
		}
	}
}

func (lf *coverWalker) walkTypeDeclDefaults(n *syntax.TypeDecl) {
	if len(n.TParamList) == 0 {
		lf.walkTypeDefaults(n.Type)
		return
	}
	saved := lf.scope
	tpScope := newCoverScope(saved)
	lf.bindTypeParamList(tpScope, n.TParamList)
	lf.scope = tpScope
	lf.walkFieldListDefaults(n.TParamList)
	lf.walkTypeDefaults(n.Type)
	lf.scope = saved
}

func (lf *coverWalker) bindFuncDeclScope(n *syntax.FuncDecl) {
	if n.Recv != nil {
		lf.bindRecvTypeParams(n.Recv.Type)
		if n.Recv.Name != nil && n.Recv.Name.Value != "_" {
			lf.scope.bind(n.Recv.Name.Value, coverBinding{kind: coverBindOther})
		}
	}
	lf.bindTypeParamList(lf.scope, n.TParamList)
	lf.bindFuncTypeScope(n.Type)
}

func (lf *coverWalker) bindRecvTypeParams(t syntax.Expr) {
	lf.bindRecvTypeParamsIn(lf.scope, t)
}

func (lf *coverWalker) bindRecvTypeParamsIn(scope *coverScope, t syntax.Expr) {
	if scope == nil {
		return
	}
	for {
		switch x := t.(type) {
		case *syntax.ParenExpr:
			t = x.X
		case *syntax.ConstType:
			t = x.Elem
		case *syntax.Operation:
			if x.Op == syntax.Mul && x.Y == nil {
				t = x.X
				continue
			}
			return
		case *syntax.IndexExpr:
			for _, elem := range coverUnpackListExpr(x.Index) {
				if id, ok := syntax.Unparen(elem).(*syntax.Name); ok && id.Value != "_" {
					scope.bind(id.Value, coverBinding{
						kind: coverBindType,
						typ:  &coverTypeBinding{param: true},
					})
				}
			}
			return
		default:
			return
		}
	}
}

func (lf *coverWalker) bindFuncTypeScope(ft *syntax.FuncType) {
	if ft == nil {
		return
	}
	for _, p := range ft.ParamList {
		if p.Name != nil && p.Name.Value != "_" {
			lf.scope.bind(p.Name.Value, coverBinding{kind: coverBindOther})
		}
	}
	for _, r := range ft.ResultList {
		if r.Name != nil && r.Name.Value != "_" {
			lf.scope.bind(r.Name.Value, coverBinding{kind: coverBindOther})
		}
	}
}

func (lf *coverWalker) bindLhsNames(lhs syntax.Expr) {
	if lf.scope == nil {
		return
	}
	for _, elem := range coverUnpackListExpr(lhs) {
		if id, ok := elem.(*syntax.Name); ok && id.Value != "_" {
			lf.scope.bind(id.Value, coverBinding{kind: coverBindOther})
		}
	}
}

func (lf *coverWalker) walkDecl(d syntax.Decl) {
	switch n := d.(type) {
	case *syntax.ConstFuncDecl:
		return
	case *syntax.FuncDecl:
		fname := n.Name.Value
		if lf.h.AtomicSelf && (fname == "AddUint32" || fname == "StoreUint32") {
			return
		}
		sigScope := lf.scope
		if n.Recv != nil || len(n.TParamList) > 0 {
			sigScope = newCoverScope(lf.scope)
			if n.Recv != nil {
				lf.bindRecvTypeParamsIn(sigScope, n.Recv.Type)
			}
			lf.bindTypeParamList(sigScope, n.TParamList)
		}
		savedSigScope := lf.scope
		lf.scope = sigScope
		if n.Recv != nil {
			lf.walkTypeDefaults(n.Recv.Type)
		}
		lf.walkFieldListDefaults(n.TParamList)
		lf.walkTypeDefaults(n.Type)
		lf.scope = savedSigScope
		if fname == "_" || n.Body == nil {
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
			saved := lf.scope
			lf.scope = newCoverScope(saved)
			lf.bindFuncDeclScope(n)
			lf.walkBlock(n.Body)
			lf.scope = saved
		}
		if lf.h.PostFunc != nil {
			lf.h.PostFunc(lf.posOffset(n.Pos()), fname, false, lf.posOffset(n.Body.Pos()))
		}
	case *syntax.VarDecl:
		lf.walkTypeDefaults(n.Type)
		if n.Values != nil {
			lf.walkExpr(n.Values)
		}
	case *syntax.ConstDecl:
		lf.walkTypeDefaults(n.Type)
		if n.Values != nil {
			lf.walkExpr(n.Values)
		}
	case *syntax.TypeDecl:
		lf.walkTypeDeclDefaults(n)
	}
}

func (lf *coverWalker) walkLocalDecls(list []syntax.Decl) {
	var prevGroup *syntax.Group
	var prevValues syntax.Expr
	var prevType syntax.Expr
	constIota := 0
	for _, d := range list {
		switch n := d.(type) {
		case *syntax.ConstDecl:
			lf.walkTypeDefaults(n.Type)
			if n.Values != nil {
				lf.walkExpr(n.Values)
			}
			var vals, typExpr syntax.Expr
			if n.Group == nil {
				prevGroup = nil
				prevValues = nil
				prevType = nil
				constIota = 0
				vals = n.Values
				typExpr = n.Type
			} else {
				if n.Group != prevGroup {
					prevGroup = n.Group
					prevValues = nil
					prevType = nil
					constIota = 0
				} else {
					constIota++
				}
				if n.Values != nil {
					prevValues = n.Values
					prevType = n.Type
				}
				vals = prevValues
				typExpr = prevType
			}
			var declTyp *coverType
			declTypOK := true
			if typExpr != nil {
				r := &coverTypeResolver{lf: lf}
				declTyp, declTypOK = r.resolve(typExpr, lf.scope)
			}
			exprs := coverUnpackListExpr(vals)
			evaluated := make([]coverBinding, len(n.NameList))
			for i := range n.NameList {
				if i < len(exprs) && declTypOK {
					if v, ok := lf.constValueInScope(exprs[i], lf.scope, constIota); ok {
						if declTyp != nil {
							v, ok = coerceConstToType(v, declTyp, false, lf.wordBytes())
						}
						if ok {
							evaluated[i] = coverBinding{kind: coverBindConst, hasVal: true, val: v}
							continue
						}
					}
				}
				evaluated[i] = coverBinding{kind: coverBindOther}
			}
			for i, name := range n.NameList {
				if name != nil && name.Value != "_" {
					lf.scope.bind(name.Value, evaluated[i])
				}
			}
		case *syntax.VarDecl:
			lf.walkTypeDefaults(n.Type)
			if n.Values != nil {
				lf.walkExpr(n.Values)
			}
			for _, name := range n.NameList {
				if name != nil && name.Value != "_" {
					lf.scope.bind(name.Value, coverBinding{kind: coverBindOther})
				}
			}
		case *syntax.TypeDecl:
			prior := lf.scope
			next := prior
			if n.Name != nil && n.Name.Value != "_" {
				next = newCoverScope(prior)
				tb := &coverTypeBinding{decl: n, scope: prior}
				binding := coverBinding{kind: coverBindType, typ: tb}
				if !n.Alias {
					declScope := newCoverScope(prior)
					tb.scope = declScope
					declScope.bind(n.Name.Value, binding)
				}
				next.bind(n.Name.Value, binding)
			}
			walkScope := next
			if n.Alias {
				walkScope = prior
			}
			if len(n.TParamList) > 0 {
				walkScope = newCoverScope(walkScope)
				lf.bindTypeParamList(walkScope, n.TParamList)
			}
			lf.scope = walkScope
			lf.walkFieldListDefaults(n.TParamList)
			lf.walkTypeDefaults(n.Type)
			lf.scope = next
		default:
			lf.walkDecl(d)
		}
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
	saved := lf.scope
	lf.scope = newCoverScope(saved)
	defer func() { lf.scope = saved }()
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
		lf.walkLocalDecls(n.DeclList)
	case *syntax.AssignStmt:
		lf.walkExpr(n.Lhs)
		if n.Rhs != nil {
			lf.walkExpr(n.Rhs)
		}
		if n.Op == syntax.Def {
			lf.bindLhsNames(n.Lhs)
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
		saved := lf.scope
		lf.scope = newCoverScope(saved)
		defer func() { lf.scope = saved }()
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
		if live, known := lf.constBool(n.Cond); known {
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
		saved := lf.scope
		lf.scope = newCoverScope(saved)
		defer func() { lf.scope = saved }()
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
		saved := lf.scope
		lf.scope = newCoverScope(saved)
		defer func() { lf.scope = saved }()
		lf.walkExpr(n.Range)
		if n.Index != nil && n.Index.Value != "_" {
			lf.scope.bind(n.Index.Value, coverBinding{kind: coverBindOther})
		}
		if n.Field != nil && n.Field.Value != "_" {
			lf.scope.bind(n.Field.Value, coverBinding{kind: coverBindOther})
		}
		lf.walkBlock(n.Body)
	case *syntax.SwitchStmt:
		saved := lf.scope
		lf.scope = newCoverScope(saved)
		defer func() { lf.scope = saved }()
		if n.Init != nil {
			lf.walkStmt(n.Init)
		}
		if n.Tag != nil {
			lf.walkSwitchTag(n.Tag)
		}
		if len(n.Body) == 0 {
			return
		}
		switchScope := lf.scope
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
			lf.scope = newCoverScope(switchScope)
			if tsg, ok := n.Tag.(*syntax.TypeSwitchGuard); ok && tsg.Lhs != nil && tsg.Lhs.Value != "_" {
				lf.scope.bind(tsg.Lhs.Value, coverBinding{kind: coverBindOther})
			}
			for _, st := range clause.Body {
				lf.walkStmt(st)
			}
			lf.scope = switchScope
		}
	case *syntax.ConstSwitchStmt:
		lf.walkSwitchTag(n.Targ)
		if len(n.Cases) == 0 {
			return
		}
		live := lf.liveConstSwitchCases(n)
		saved := lf.scope
		defer func() { lf.scope = saved }()
		for _, clause := range live {
			for _, el := range clause.Elems {
				lf.walkTypeDefaults(el.Type)
			}
			colonAfter := lf.posOffset(clause.Colon) + 1
			clauseEnd := colonAfter
			if len(clause.Body) > 0 {
				clauseEnd = lf.stmtEndOffset(clause.Body[len(clause.Body)-1])
			}
			lf.addCounters(colonAfter, colonAfter, clauseEnd, clause.Body, false)
			lf.scope = newCoverScope(saved)
			for _, st := range clause.Body {
				lf.walkStmt(st)
			}
		}
	case *syntax.SelectStmt:
		if len(n.Body) == 0 {
			return
		}
		saved := lf.scope
		defer func() { lf.scope = saved }()
		for _, clause := range n.Body {
			lf.scope = newCoverScope(saved)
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
		if rc.Def && rc.Lhs != nil {
			lf.bindLhsNames(rc.Lhs)
		}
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
		lf.walkTypeDefaults(n.Type)
		saved := lf.scope
		lf.scope = newCoverScope(saved)
		lf.bindFuncTypeScope(n.Type)
		lf.walkFuncLitOrBlockLambda(n.Pos(), n.Body)
		lf.scope = saved
	case *syntax.LambdaExpr:
		saved := lf.scope
		lf.scope = newCoverScope(saved)
		for _, p := range n.Params {
			if p != nil && p.Value != "_" {
				lf.scope.bind(p.Value, coverBinding{kind: coverBindOther})
			}
		}
		if body, ok := n.Body.(*syntax.BlockStmt); ok {
			lf.walkFuncLitOrBlockLambda(n.Pos(), body)
		} else if expr, ok := n.Body.(syntax.Expr); ok {
			lf.walkExpr(expr)
		}
		lf.scope = saved
	case *syntax.CompositeLit:
		lf.walkTypeDefaults(n.Type)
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
		lf.walkTypeDefaults(n.Type)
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
		saved := lf.scope
		lf.scope = newCoverScope(saved)
		defer func() { lf.scope = saved }()
		if n.Init != nil {
			lf.walkStmt(n.Init)
		}
		if n.Tag != nil {
			lf.walkSwitchTag(n.Tag)
		}
		switchScope := lf.scope
		for _, arm := range n.Arms {
			if arm.Cases != nil {
				lf.walkExpr(arm.Cases)
			}
			lf.scope = newCoverScope(switchScope)
			if tsg, ok := n.Tag.(*syntax.TypeSwitchGuard); ok && tsg.Lhs != nil && tsg.Lhs.Value != "_" {
				lf.scope.bind(tsg.Lhs.Value, coverBinding{kind: coverBindOther})
			}
			lf.walkExpr(arm.Body)
			lf.scope = switchScope
		}
	case *syntax.ArrayType:
		if n.Len != nil {
			lf.walkExpr(n.Len)
		}
		lf.walkTypeDefaults(n.Elem)
	case *syntax.StructType, *syntax.SliceType, *syntax.DotsType, *syntax.MapType,
		*syntax.ChanType, *syntax.FuncType, *syntax.InterfaceType, *syntax.OptionType,
		*syntax.ConstType, *syntax.TupleType, *syntax.PropertyType, *syntax.AssertedStruct,
		*syntax.FieldDefault:
		lf.walkTypeDefaults(n)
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
	switch s.(type) {
	case *syntax.CallStmt, *syntax.ErrdeferStmt, *syntax.ScopeDeferStmt:
		return false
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
	if hasImmediateTryNode(call.Fun) {
		return true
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

func (lf *coverWalker) constBool(e syntax.Expr) (bool, bool) {
	v, ok := lf.constValueInScope(e, lf.scope, -1)
	if !ok || v.val == nil || v.val.Kind() != constant.Bool {
		return false, false
	}
	return constant.BoolVal(v.val), true
}

func (lf *coverWalker) resolveConstBinding(b coverBinding) (coverConstVal, bool) {
	if b.hasVal {
		return b.val, true
	}
	spec := b.constSpec
	if spec == nil {
		return coverConstVal{}, false
	}
	if spec.done {
		return spec.val, spec.ok
	}
	if lf.resolving[spec] {
		return coverConstVal{}, false
	}
	if lf.resolving == nil {
		lf.resolving = make(map[*coverConstSpec]bool)
	}
	lf.resolving[spec] = true
	val, ok := lf.constValueInScope(spec.expr, spec.scope, spec.iota)
	if ok && spec.typExpr != nil {
		r := &coverTypeResolver{lf: lf}
		declTyp, tok := r.resolve(spec.typExpr, spec.scope)
		if !tok || declTyp == nil {
			ok = false
		} else {
			val, ok = coerceConstToType(val, declTyp, false, lf.wordBytes())
		}
	}
	delete(lf.resolving, spec)
	spec.done = true
	if ok {
		spec.ok = true
		spec.val = val
	}
	return spec.val, spec.ok
}

func isCoverNumericBasic(b string) bool {
	switch b {
	case "int", "int8", "int16", "int32", "int64",
		"uint", "uint8", "uint16", "uint32", "uint64", "uintptr",
		"float32", "float64", "complex64", "complex128":
		return true
	}
	return false
}

func coerceConstToType(c coverConstVal, target *coverType, explicit bool, wordBytes int) (coverConstVal, bool) {
	if c.val == nil || c.val.Kind() == constant.Unknown || target == nil {
		return coverConstVal{}, false
	}
	u := target.underlying()
	if u == nil || u.kind != coverTypeBasic {
		return coverConstVal{}, false
	}
	if c.typ != nil {
		if !explicit {
			if eq, k := coverTypesIdentical(c.typ, target); !eq || !k {
				return coverConstVal{}, false
			}
		} else {
			cb := c.basic()
			if cb == "" {
				return coverConstVal{}, false
			}
			switch {
			case cb == u.basic:
			case isCoverNumericBasic(cb) && isCoverNumericBasic(u.basic):
			default:
				return coverConstVal{}, false
			}
		}
	}
	val := c.val
	switch u.basic {
	case "bool":
		if val.Kind() != constant.Bool {
			return coverConstVal{}, false
		}
		return coverConstVal{val: val, typ: target}, true
	case "string":
		if val.Kind() != constant.String {
			return coverConstVal{}, false
		}
		return coverConstVal{val: val, typ: target}, true
	case "int8", "int16", "int32", "int64", "int":
		iv := constant.ToInt(val)
		if iv.Kind() != constant.Int {
			return coverConstVal{}, false
		}
		v, exact := constant.Int64Val(iv)
		if !exact {
			return coverConstVal{}, false
		}
		var minV, maxV int64
		switch u.basic {
		case "int8":
			minV, maxV = -1<<7, 1<<7-1
		case "int16":
			minV, maxV = -1<<15, 1<<15-1
		case "int32":
			minV, maxV = math.MinInt32, math.MaxInt32
		case "int":
			if wordBytes == 8 {
				minV, maxV = math.MinInt64, math.MaxInt64
			} else {
				minV, maxV = math.MinInt32, math.MaxInt32
			}
		case "int64":
			minV, maxV = math.MinInt64, math.MaxInt64
		}
		if v < minV || v > maxV {
			return coverConstVal{}, false
		}
		return coverConstVal{val: iv, typ: target}, true
	case "uint8", "uint16", "uint32", "uint64", "uint", "uintptr":
		iv := constant.ToInt(val)
		if iv.Kind() != constant.Int {
			return coverConstVal{}, false
		}
		v, exact := constant.Uint64Val(iv)
		if !exact {
			return coverConstVal{}, false
		}
		var maxV uint64
		switch u.basic {
		case "uint8":
			maxV = 1<<8 - 1
		case "uint16":
			maxV = 1<<16 - 1
		case "uint32":
			maxV = math.MaxUint32
		case "uint", "uintptr":
			if wordBytes == 8 {
				maxV = math.MaxUint64
			} else {
				maxV = math.MaxUint32
			}
		case "uint64":
			maxV = math.MaxUint64
		}
		if v > maxV {
			return coverConstVal{}, false
		}
		return coverConstVal{val: iv, typ: target}, true
	case "float32":
		fv := constant.ToFloat(val)
		if fv.Kind() != constant.Float {
			return coverConstVal{}, false
		}
		f32, _ := constant.Float32Val(fv)
		f64 := float64(f32)
		if math.IsInf(f64, 0) || math.IsNaN(f64) {
			return coverConstVal{}, false
		}
		return coverConstVal{val: constant.MakeFloat64(f64), typ: target}, true
	case "float64":
		fv := constant.ToFloat(val)
		if fv.Kind() != constant.Float {
			return coverConstVal{}, false
		}
		f64, _ := constant.Float64Val(fv)
		if math.IsInf(f64, 0) || math.IsNaN(f64) {
			return coverConstVal{}, false
		}
		return coverConstVal{val: constant.MakeFloat64(f64), typ: target}, true
	case "complex64", "complex128":
		cv := constant.ToComplex(val)
		if cv.Kind() != constant.Complex {
			return coverConstVal{}, false
		}
		reVal := constant.Real(cv)
		imVal := constant.Imag(cv)
		var rf, imf float64
		if u.basic == "complex64" {
			r32, _ := constant.Float32Val(reVal)
			i32, _ := constant.Float32Val(imVal)
			rf, imf = float64(r32), float64(i32)
		} else {
			rf, _ = constant.Float64Val(reVal)
			imf, _ = constant.Float64Val(imVal)
		}
		if math.IsInf(rf, 0) || math.IsNaN(rf) || math.IsInf(imf, 0) || math.IsNaN(imf) {
			return coverConstVal{}, false
		}
		out := constant.BinaryOp(constant.MakeFloat64(rf), token.ADD, constant.MakeImag(constant.MakeFloat64(imf)))
		return coverConstVal{val: out, typ: target}, true
	}
	return coverConstVal{}, false
}

func unifyConstOperands(x, y coverConstVal, wordBytes int) (ux, uy constant.Value, resTyp *coverType, ok bool) {
	if x.typ != nil && y.typ != nil {
		eq, k := coverTypesIdentical(x.typ, y.typ)
		if !eq || !k {
			return nil, nil, nil, false
		}
		return x.val, y.val, x.typ, true
	}
	if x.typ != nil {
		cy, cok := coerceConstToType(y, x.typ, false, wordBytes)
		if !cok {
			return nil, nil, nil, false
		}
		return x.val, cy.val, x.typ, true
	}
	if y.typ != nil {
		cx, cok := coerceConstToType(x, y.typ, false, wordBytes)
		if !cok {
			return nil, nil, nil, false
		}
		return cx.val, y.val, y.typ, true
	}
	return x.val, y.val, nil, true
}

func (lf *coverWalker) constValueInScope(e syntax.Expr, scope *coverScope, iotaVal int) (value coverConstVal, ok bool) {
	defer func() {
		if recover() != nil {
			value = coverConstVal{}
			ok = false
		}
	}()
	wb := lf.wordBytes()
	switch n := e.(type) {
	case *syntax.Name:
		if scope != nil {
			if b, found := scope.lookup(n.Value); found {
				if b.kind == coverBindConst {
					return lf.resolveConstBinding(b)
				}
				return coverConstVal{}, false
			}
		}
		if lf.unresolvedUniverse(scope) {
			return coverConstVal{}, false
		}
		switch n.Value {
		case "true":
			return coverConstVal{val: constant.MakeBool(true)}, true
		case "false":
			return coverConstVal{val: constant.MakeBool(false)}, true
		case "iota":
			if iotaVal >= 0 {
				return coverConstVal{val: constant.MakeInt64(int64(iotaVal))}, true
			}
		}
	case *syntax.BasicLit:
		if n.Bad {
			return coverConstVal{}, false
		}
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
			return coverConstVal{}, false
		}
		v := constant.MakeFromLiteral(n.Value, kind, 0)
		if v == nil || v.Kind() == constant.Unknown {
			return coverConstVal{}, false
		}
		return coverConstVal{val: v}, true
	case *syntax.ParenExpr:
		return lf.constValueInScope(n.X, scope, iotaVal)
	case *syntax.CallExpr:
		if len(n.ArgList) == 1 && !n.HasDots {
			r := &coverTypeResolver{lf: lf}
			if targetTyp, tok := r.resolve(n.Fun, scope); tok && targetTyp != nil {
				arg, aok := lf.constValueInScope(n.ArgList[0], scope, iotaVal)
				if !aok {
					return coverConstVal{}, false
				}
				return coerceConstToType(arg, targetTyp, true, wb)
			}
		}
	case *syntax.Operation:
		op, ok := coverConstToken(n.Op)
		if !ok {
			return coverConstVal{}, false
		}
		x, ok := lf.constValueInScope(n.X, scope, iotaVal)
		if !ok || x.val == nil {
			return coverConstVal{}, false
		}
		if n.Y == nil {
			var prec uint
			switch n.Op {
			case syntax.Xor:
				if x.val.Kind() != constant.Int {
					return coverConstVal{}, false
				}
				switch x.basic() {
				case "", "int", "int8", "int16", "int32", "int64":
					prec = 0
				case "uint8":
					prec = 8
				case "uint16":
					prec = 16
				case "uint32":
					prec = 32
				case "uint64":
					prec = 64
				case "uint", "uintptr":
					if wb == 0 {
						return coverConstVal{}, false
					}
					prec = uint(wb * 8)
				default:
					return coverConstVal{}, false
				}
			case syntax.Not:
				if x.val.Kind() != constant.Bool {
					return coverConstVal{}, false
				}
			case syntax.Add, syntax.Sub:
				switch x.val.Kind() {
				case constant.Int, constant.Float, constant.Complex:
				default:
					return coverConstVal{}, false
				}
			default:
				return coverConstVal{}, false
			}
			res := constant.UnaryOp(op, x.val, prec)
			if res == nil || res.Kind() == constant.Unknown {
				return coverConstVal{}, false
			}
			if x.typ != nil {
				return coerceConstToType(coverConstVal{val: res}, x.typ, false, wb)
			}
			return coverConstVal{val: res}, true
		}
		if n.Op == syntax.AndAnd || n.Op == syntax.OrOr {
			if x.val.Kind() != constant.Bool {
				return coverConstVal{}, false
			}
			xbool := constant.BoolVal(x.val)
			y, yok := lf.constValueInScope(n.Y, scope, iotaVal)
			if yok && y.val != nil {
				ux, uy, resTyp, uok := unifyConstOperands(x, y, wb)
				if !uok || ux.Kind() != constant.Bool || uy.Kind() != constant.Bool {
					return coverConstVal{}, false
				}
				var out bool
				if n.Op == syntax.AndAnd {
					out = constant.BoolVal(ux) && constant.BoolVal(uy)
				} else {
					out = constant.BoolVal(ux) || constant.BoolVal(uy)
				}
				return coverConstVal{val: constant.MakeBool(out), typ: resTyp}, true
			}
			if n.Op == syntax.AndAnd && !xbool {
				return coverConstVal{val: constant.MakeBool(false), typ: x.typ}, true
			}
			if n.Op == syntax.OrOr && xbool {
				return coverConstVal{val: constant.MakeBool(true), typ: x.typ}, true
			}
			return coverConstVal{}, false
		}
		y, ok := lf.constValueInScope(n.Y, scope, iotaVal)
		if !ok || y.val == nil {
			return coverConstVal{}, false
		}
		if n.Op == syntax.Shl || n.Op == syntax.Shr {
			yv := constant.ToInt(y.val)
			if yv.Kind() != constant.Int {
				return coverConstVal{}, false
			}
			shift, sok := constant.Uint64Val(yv)
			if !sok || shift > 512 || uint64(uint(shift)) != shift {
				return coverConstVal{}, false
			}
			xv := constant.ToInt(x.val)
			if xv.Kind() != constant.Int {
				return coverConstVal{}, false
			}
			res := constant.Shift(xv, op, uint(shift))
			if res == nil || res.Kind() == constant.Unknown {
				return coverConstVal{}, false
			}
			if x.typ != nil {
				return coerceConstToType(coverConstVal{val: res}, x.typ, false, wb)
			}
			return coverConstVal{val: res}, true
		}
		ux, uy, resTyp, ok := unifyConstOperands(x, y, wb)
		if !ok {
			return coverConstVal{}, false
		}
		switch n.Op {
		case syntax.Eql, syntax.Neq, syntax.Lss, syntax.Leq, syntax.Gtr, syntax.Geq:
			return coverConstVal{val: constant.MakeBool(constant.Compare(ux, op, uy))}, true
		}
		if (n.Op == syntax.Div || n.Op == syntax.Rem) && constant.Sign(uy) == 0 {
			return coverConstVal{}, false
		}
		switch n.Op {
		case syntax.Rem, syntax.Or, syntax.Xor, syntax.And, syntax.AndNot:
			if ux.Kind() != constant.Int || uy.Kind() != constant.Int {
				return coverConstVal{}, false
			}
		case syntax.Div:
			if ux.Kind() == constant.Int && uy.Kind() == constant.Int {
				op = token.QUO_ASSIGN
			}
		}
		res := constant.BinaryOp(ux, op, uy)
		if res == nil || res.Kind() == constant.Unknown {
			return coverConstVal{}, false
		}
		if resTyp != nil {
			return coerceConstToType(coverConstVal{val: res}, resTyp, false, wb)
		}
		return coverConstVal{val: res}, true
	}
	return coverConstVal{}, false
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

type coverTypeKind uint8

const (
	coverTypeBasic coverTypeKind = iota
	coverTypeNamed
	coverTypePtr
	coverTypeSlice
	coverTypeArray
	coverTypeMap
	coverTypeChan
	coverTypeFunc
	coverTypeStruct
	coverTypeEmptyIface
	coverTypeUnionIface
	coverTypeMethodIface
	coverTypeComparable
	coverTypeOption
	coverTypeConst
)

type coverStructField struct {
	name     string
	typ      *coverType
	tag      string
	embedded bool
}

type coverUnionTerm struct {
	typ   *coverType
	tilde bool
}

type coverType struct {
	kind     coverTypeKind
	basic    string
	decl     *syntax.TypeDecl
	args     []*coverType
	under    *coverType
	elem     *coverType
	key      *coverType
	arrayLen int64
	chanDir  syntax.ChanDir
	params   []*coverType
	results  []*coverType
	variadic bool
	fields   []coverStructField
	terms    []coverUnionTerm
	isError  bool
}

func (t *coverType) underlying() *coverType {
	if t != nil && t.kind == coverTypeNamed {
		return t.under
	}
	return t
}

func (t *coverType) isInterface() bool {
	u := t.underlying()
	if u == nil {
		return false
	}
	switch u.kind {
	case coverTypeEmptyIface, coverTypeUnionIface, coverTypeMethodIface, coverTypeComparable:
		return true
	}
	return false
}

func (t *coverType) cannotHaveMethods() bool {
	if t == nil {
		return false
	}
	switch t.kind {
	case coverTypeBasic, coverTypeSlice, coverTypeArray,
		coverTypeMap, coverTypeChan, coverTypeFunc, coverTypeOption:
		return true
	case coverTypePtr:
		return t.elem != nil && (t.elem.kind == coverTypePtr || t.elem.cannotHaveMethods())
	case coverTypeStruct:
		for _, f := range t.fields {
			if f.embedded {
				return false
			}
		}
		return true
	}
	return false
}

func universeCoverType(name string) (*coverType, bool) {
	switch name {
	case "byte":
		return &coverType{kind: coverTypeBasic, basic: "uint8"}, true
	case "rune":
		return &coverType{kind: coverTypeBasic, basic: "int32"}, true
	case "bool", "int", "int8", "int16", "int32", "int64",
		"uint", "uint8", "uint16", "uint32", "uint64", "uintptr",
		"float32", "float64", "complex64", "complex128", "string":
		return &coverType{kind: coverTypeBasic, basic: name}, true
	case "any":
		return &coverType{kind: coverTypeEmptyIface}, true
	case "comparable":
		return &coverType{kind: coverTypeComparable}, true
	case "error":
		return &coverType{kind: coverTypeMethodIface, isError: true}, true
	}
	return nil, false
}

type coverNamedEntry struct {
	decl     *syntax.TypeDecl
	args     []*coverType
	instance *coverType
	done     bool
	valid    bool
}

type coverTypeResolver struct {
	lf           *coverWalker
	named        []coverNamedEntry
	visitingDecl map[*syntax.TypeDecl]int
	activeDecl   map[*syntax.TypeDecl]int
}

func (lf *coverWalker) liveConstSwitchCases(s *syntax.ConstSwitchStmt) []*syntax.ConstSwitchCase {
	r := &coverTypeResolver{lf: lf}
	tag, ok := r.resolve(s.Targ, lf.scope)
	if !ok || tag == nil {
		return s.Cases
	}
	keep := make([]bool, len(s.Cases))
	matchedDefinite := false
	for i, c := range s.Cases {
		if c.Default {
			continue
		}
		anyMatch := false
		anyUnknown := false
		for _, elem := range c.Elems {
			match, known := r.elemMatches(tag, elem, lf.scope)
			if !known {
				anyUnknown = true
				continue
			}
			if match {
				anyMatch = true
				break
			}
		}
		if anyMatch {
			keep[i] = true
			matchedDefinite = true
			break
		}
		if anyUnknown {
			keep[i] = true
		}
	}
	var live []*syntax.ConstSwitchCase
	for i, c := range s.Cases {
		if c.Default {
			if !matchedDefinite {
				live = append(live, c)
			}
			continue
		}
		if keep[i] {
			live = append(live, c)
		}
	}
	return live
}

func (r *coverTypeResolver) elemMatches(tag *coverType, elem syntax.ConstSwitchCaseElem, scope *coverScope) (match, known bool) {
	typ, ok := r.resolve(elem.Type, scope)
	if !ok || typ == nil {
		return false, false
	}
	if elem.Tilde {
		u := typ.underlying()
		if u == nil {
			return false, false
		}
		switch u.kind {
		case coverTypeBasic, coverTypeSlice, coverTypeMap:
			return coverTypesIdentical(tag.underlying(), u)
		default:
			return false, false
		}
	}
	u := typ.underlying()
	if u == nil {
		return false, false
	}
	switch u.kind {
	case coverTypeEmptyIface:
		return true, true
	case coverTypeUnionIface:
		for _, term := range u.terms {
			if !term.tilde && term.typ != nil && term.typ.underlying() != nil && term.typ.underlying().kind == coverTypeEmptyIface {
				return true, true
			}
		}
		if tag.isInterface() {
			return false, false
		}
		anyUnknown := false
		for _, term := range u.terms {
			var eq, k bool
			if term.tilde {
				eq, k = coverTypesIdentical(tag.underlying(), term.typ.underlying())
			} else {
				eq, k = coverTypesIdentical(tag, term.typ)
			}
			if !k {
				anyUnknown = true
				continue
			}
			if eq {
				return true, true
			}
		}
		if anyUnknown {
			return false, false
		}
		return false, true
	case coverTypeMethodIface:
		tagU := tag.underlying()
		if tagU != nil && tagU.kind == coverTypeMethodIface && tagU.isError && u.isError {
			return true, true
		}
		if tag.cannotHaveMethods() {
			return false, true
		}
		return false, false
	case coverTypeComparable:
		if tag.kind == coverTypeComparable && typ.kind == coverTypeComparable {
			return true, true
		}
		return false, false
	default:
		return coverTypesIdentical(typ, tag)
	}
}

func (r *coverTypeResolver) resolve(e syntax.Expr, scope *coverScope) (*coverType, bool) {
	if e == nil {
		return nil, false
	}
	switch n := e.(type) {
	case *syntax.ParenExpr:
		return r.resolve(n.X, scope)
	case *syntax.Name:
		if scope != nil {
			if b, found := scope.lookup(n.Value); found {
				if b.kind != coverBindType || b.typ == nil || b.typ.param {
					return nil, false
				}
				if b.typ.resolved != nil {
					return b.typ.resolved, true
				}
				return r.resolveTypeDecl(b.typ, nil)
			}
		}
		if r.lf != nil && r.lf.unresolvedUniverse(scope) {
			return nil, false
		}
		return universeCoverType(n.Value)
	case *syntax.IndexExpr:
		id, ok := syntax.Unparen(n.X).(*syntax.Name)
		if !ok || scope == nil {
			return nil, false
		}
		b, found := scope.lookup(id.Value)
		if !found || b.kind != coverBindType || b.typ == nil || b.typ.param || b.typ.resolved != nil {
			return nil, false
		}
		rawArgs := coverUnpackListExpr(n.Index)
		if len(rawArgs) == 0 {
			return nil, false
		}
		args := make([]*coverType, len(rawArgs))
		for i, raw := range rawArgs {
			arg, ok := r.resolve(raw, scope)
			if !ok {
				return nil, false
			}
			args[i] = arg
		}
		return r.resolveTypeDecl(b.typ, args)
	case *syntax.Operation:
		if n.Op == syntax.Mul && n.Y == nil {
			elem, ok := r.resolve(n.X, scope)
			if !ok {
				return nil, false
			}
			return &coverType{kind: coverTypePtr, elem: elem}, true
		}
		return nil, false
	case *syntax.SliceType:
		elem, ok := r.resolve(n.Elem, scope)
		if !ok {
			return nil, false
		}
		return &coverType{kind: coverTypeSlice, elem: elem}, true
	case *syntax.ArrayType:
		if n.Len == nil {
			return nil, false
		}
		lv, ok := r.lf.constValueInScope(n.Len, scope, -1)
		if !ok || lv.val == nil {
			return nil, false
		}
		iv := constant.ToInt(lv.val)
		if iv.Kind() != constant.Int {
			return nil, false
		}
		nlen, ok := constant.Int64Val(iv)
		if !ok || nlen < 0 {
			return nil, false
		}
		elem, ok := r.resolve(n.Elem, scope)
		if !ok {
			return nil, false
		}
		return &coverType{kind: coverTypeArray, arrayLen: nlen, elem: elem}, true
	case *syntax.MapType:
		k, ok := r.resolve(n.Key, scope)
		if !ok {
			return nil, false
		}
		v, ok := r.resolve(n.Value, scope)
		if !ok {
			return nil, false
		}
		return &coverType{kind: coverTypeMap, key: k, elem: v}, true
	case *syntax.ChanType:
		elem, ok := r.resolve(n.Elem, scope)
		if !ok {
			return nil, false
		}
		return &coverType{kind: coverTypeChan, chanDir: n.Dir, elem: elem}, true
	case *syntax.OptionType:
		elem, ok := r.resolve(n.Elem, scope)
		if !ok {
			return nil, false
		}
		return &coverType{kind: coverTypeOption, elem: elem}, true
	case *syntax.ConstType:
		elem, ok := r.resolve(n.Elem, scope)
		if !ok {
			return nil, false
		}
		if elem.kind == coverTypeConst {
			return elem, true
		}
		return &coverType{kind: coverTypeConst, elem: elem}, true
	case *syntax.TupleType:
		if len(n.Fields) < 2 {
			return nil, false
		}
		fields := make([]coverStructField, len(n.Fields))
		for i, f := range n.Fields {
			ft, ok := r.resolve(f.Type, scope)
			if !ok {
				return nil, false
			}
			fname := "T_" + strconv.Itoa(i)
			if f.Name != nil && f.Name.Value != "" {
				fname = "T_" + f.Name.Value
			}
			fields[i] = coverStructField{name: fname, typ: ft}
		}
		return &coverType{kind: coverTypeStruct, fields: fields}, true
	case *syntax.FuncType:
		params := make([]*coverType, len(n.ParamList))
		variadic := false
		for i, p := range n.ParamList {
			if dots, ok := p.Type.(*syntax.DotsType); ok {
				if i != len(n.ParamList)-1 {
					return nil, false
				}
				elem, ok := r.resolve(dots.Elem, scope)
				if !ok {
					return nil, false
				}
				params[i] = &coverType{kind: coverTypeSlice, elem: elem}
				variadic = true
				continue
			}
			pt, ok := r.resolve(p.Type, scope)
			if !ok {
				return nil, false
			}
			params[i] = pt
		}
		results := make([]*coverType, len(n.ResultList))
		for i, res := range n.ResultList {
			rt, ok := r.resolve(res.Type, scope)
			if !ok {
				return nil, false
			}
			results[i] = rt
		}
		return &coverType{kind: coverTypeFunc, params: params, results: results, variadic: variadic}, true
	case *syntax.StructType:
		fields := make([]coverStructField, len(n.FieldList))
		for i, f := range n.FieldList {
			ftExpr := f.Type
			if fd, ok := ftExpr.(*syntax.FieldDefault); ok {
				ftExpr = fd.Type
			}
			ft, ok := r.resolve(ftExpr, scope)
			if !ok {
				return nil, false
			}
			var fname string
			embedded := false
			if f.Name != nil {
				fname = f.Name.Value
			} else {
				embedded = true
				fname, ok = coverEmbeddedFieldName(ftExpr)
				if !ok {
					return nil, false
				}
			}
			var tag string
			if i < len(n.TagList) && n.TagList[i] != nil {
				if n.TagList[i].Bad {
					return nil, false
				}
				tv := constant.MakeFromLiteral(n.TagList[i].Value, token.STRING, 0)
				if tv == nil || tv.Kind() != constant.String {
					return nil, false
				}
				tag = constant.StringVal(tv)
			}
			fields[i] = coverStructField{name: fname, typ: ft, tag: tag, embedded: embedded}
		}
		return &coverType{kind: coverTypeStruct, fields: fields}, true
	case *syntax.AssertedStruct:
		return r.resolve(n.Struct, scope)
	case *syntax.InterfaceType:
		if len(n.MethodList) == 0 {
			return &coverType{kind: coverTypeEmptyIface}, true
		}
		hasMethod := false
		hasEmbed := false
		for _, m := range n.MethodList {
			if m.Name != nil {
				hasMethod = true
			} else {
				hasEmbed = true
			}
		}
		if hasMethod && !hasEmbed {
			return &coverType{kind: coverTypeMethodIface}, true
		}
		if !hasMethod && len(n.MethodList) == 1 {
			terms, ok := r.resolveUnionTerms(n.MethodList[0].Type, scope)
			if !ok || len(terms) == 0 {
				return nil, false
			}
			for _, term := range terms {
				if !term.tilde && term.typ != nil && term.typ.underlying() != nil && term.typ.underlying().kind == coverTypeEmptyIface {
					return &coverType{kind: coverTypeEmptyIface}, true
				}
			}
			return &coverType{kind: coverTypeUnionIface, terms: terms}, true
		}
		return nil, false
	}
	return nil, false
}

func (r *coverTypeResolver) resolveUnionTerms(e syntax.Expr, scope *coverScope) ([]coverUnionTerm, bool) {
	e = syntax.Unparen(e)
	if op, ok := e.(*syntax.Operation); ok {
		if op.Op == syntax.Or && op.Y != nil {
			left, ok := r.resolveUnionTerms(op.X, scope)
			if !ok {
				return nil, false
			}
			right, ok := r.resolveUnionTerms(op.Y, scope)
			if !ok {
				return nil, false
			}
			return append(left, right...), true
		}
		if op.Op == syntax.Tilde && op.Y == nil {
			t, ok := r.resolve(op.X, scope)
			if !ok || t == nil {
				return nil, false
			}
			switch t.kind {
			case coverTypeNamed, coverTypeEmptyIface, coverTypeUnionIface, coverTypeMethodIface, coverTypeComparable:
				return nil, false
			}
			return []coverUnionTerm{{typ: t, tilde: true}}, true
		}
	}
	t, ok := r.resolve(e, scope)
	if !ok || t == nil {
		return nil, false
	}
	u := t.underlying()
	if u == nil {
		return nil, false
	}
	switch u.kind {
	case coverTypeUnionIface:
		return append([]coverUnionTerm(nil), u.terms...), true
	case coverTypeMethodIface, coverTypeComparable:
		return nil, false
	}
	return []coverUnionTerm{{typ: t, tilde: false}}, true
}

func (r *coverTypeResolver) resolveTypeDecl(tb *coverTypeBinding, args []*coverType) (*coverType, bool) {
	if tb == nil || tb.param || tb.decl == nil {
		return nil, false
	}
	decl := tb.decl
	if len(args) != len(decl.TParamList) {
		return nil, false
	}
	rhsScope := tb.scope
	if len(decl.TParamList) > 0 {
		rhsScope = newCoverScope(tb.scope)
		for i, tp := range decl.TParamList {
			if tp.Name != nil && tp.Name.Value != "_" {
				rhsScope.bind(tp.Name.Value, coverBinding{
					kind: coverBindType,
					typ:  &coverTypeBinding{resolved: args[i]},
				})
			}
		}
	}
	if decl.Alias {
		if r.visitingDecl == nil {
			r.visitingDecl = make(map[*syntax.TypeDecl]int)
		}
		if r.visitingDecl[decl] > 16 {
			return nil, false
		}
		r.visitingDecl[decl]++
		t, ok := r.resolve(decl.Type, rhsScope)
		r.visitingDecl[decl]--
		return t, ok
	}
	for i := range r.named {
		entry := &r.named[i]
		if entry.decl == decl {
			eq, k := coverTypeSlicesIdentical(entry.args, args, nil)
			if eq && k {
				if entry.done && !entry.valid {
					return nil, false
				}
				return entry.instance, true
			}
			if !entry.done && !k {
				return nil, false
			}
		}
	}
	if r.activeDecl[decl] >= 8 {
		return nil, false
	}
	if r.activeDecl == nil {
		r.activeDecl = make(map[*syntax.TypeDecl]int)
	}
	r.activeDecl[decl]++
	inst := &coverType{kind: coverTypeNamed, decl: decl, args: args}
	idx := len(r.named)
	r.named = append(r.named, coverNamedEntry{decl: decl, args: args, instance: inst})
	under, ok := r.resolve(decl.Type, rhsScope)
	r.activeDecl[decl]--
	if !ok || under == nil || under == inst || under.underlying() == nil {
		r.named[idx].done = true
		r.named[idx].valid = false
		return nil, false
	}
	inst.under = under.underlying()
	r.named[idx].done = true
	r.named[idx].valid = true
	return inst, true
}

func coverEmbeddedFieldName(e syntax.Expr) (string, bool) {
	for {
		switch x := syntax.Unparen(e).(type) {
		case *syntax.Operation:
			if x.Op == syntax.Mul && x.Y == nil {
				e = x.X
				continue
			}
			return "", false
		case *syntax.IndexExpr:
			e = x.X
		case *syntax.SelectorExpr:
			if x.Sel != nil && x.Sel.Value != "" {
				return x.Sel.Value, true
			}
			return "", false
		case *syntax.Name:
			if x.Value != "" {
				return x.Value, true
			}
			return "", false
		default:
			return "", false
		}
	}
}

func coverIdenticalAnd(eq1, k1, eq2, k2 bool) (bool, bool) {
	if (!eq1 && k1) || (!eq2 && k2) {
		return false, true
	}
	if eq1 && k1 && eq2 && k2 {
		return true, true
	}
	return false, false
}

func coverTypesIdentical(a, b *coverType) (equal, known bool) {
	return coverTypesIdenticalSeen(a, b, nil)
}

func coverTypeSlicesIdentical(a, b []*coverType, seen map[[2]*coverType]bool) (equal, known bool) {
	if len(a) != len(b) {
		return false, true
	}
	allKnown := true
	for i := range a {
		eq, k := coverTypesIdenticalSeen(a[i], b[i], seen)
		if !k {
			allKnown = false
			continue
		}
		if !eq {
			return false, true
		}
	}
	if !allKnown {
		return false, false
	}
	return true, true
}

func coverTypesIdenticalSeen(a, b *coverType, seen map[[2]*coverType]bool) (equal, known bool) {
	if a == nil || b == nil {
		return false, false
	}
	if a == b {
		return true, true
	}
	if a.kind != b.kind {
		return false, true
	}
	pair := [2]*coverType{a, b}
	if seen[pair] {
		return true, true
	}
	mark := func() {
		if seen == nil {
			seen = make(map[[2]*coverType]bool)
		}
		seen[pair] = true
	}
	switch a.kind {
	case coverTypeBasic:
		return a.basic == b.basic, true
	case coverTypeNamed:
		if a.decl != b.decl {
			return false, true
		}
		mark()
		return coverTypeSlicesIdentical(a.args, b.args, seen)
	case coverTypeEmptyIface:
		return true, true
	case coverTypeComparable:
		return true, true
	case coverTypeMethodIface:
		if a.isError && b.isError {
			return true, true
		}
		return false, false
	case coverTypeUnionIface:
		if len(a.terms) != len(b.terms) {
			return false, false
		}
		mark()
		for i := range a.terms {
			if a.terms[i].tilde != b.terms[i].tilde {
				return false, false
			}
			if eq, k := coverTypesIdenticalSeen(a.terms[i].typ, b.terms[i].typ, seen); !eq || !k {
				return false, false
			}
		}
		return true, true
	case coverTypePtr, coverTypeSlice, coverTypeOption, coverTypeConst:
		mark()
		return coverTypesIdenticalSeen(a.elem, b.elem, seen)
	case coverTypeArray:
		if a.arrayLen != b.arrayLen {
			return false, true
		}
		mark()
		return coverTypesIdenticalSeen(a.elem, b.elem, seen)
	case coverTypeMap:
		mark()
		eqK, kK := coverTypesIdenticalSeen(a.key, b.key, seen)
		eqV, kV := coverTypesIdenticalSeen(a.elem, b.elem, seen)
		return coverIdenticalAnd(eqK, kK, eqV, kV)
	case coverTypeChan:
		if a.chanDir != b.chanDir {
			return false, true
		}
		mark()
		return coverTypesIdenticalSeen(a.elem, b.elem, seen)
	case coverTypeFunc:
		if a.variadic != b.variadic {
			return false, true
		}
		mark()
		eqP, kP := coverTypeSlicesIdentical(a.params, b.params, seen)
		eqR, kR := coverTypeSlicesIdentical(a.results, b.results, seen)
		return coverIdenticalAnd(eqP, kP, eqR, kR)
	case coverTypeStruct:
		if len(a.fields) != len(b.fields) {
			return false, true
		}
		for i := range a.fields {
			af, bf := a.fields[i], b.fields[i]
			if af.name != bf.name || af.embedded != bf.embedded || af.tag != bf.tag {
				return false, true
			}
		}
		mark()
		allKnown := true
		for i := range a.fields {
			eq, k := coverTypesIdenticalSeen(a.fields[i].typ, b.fields[i].typ, seen)
			if !k {
				allKnown = false
				continue
			}
			if !eq {
				return false, true
			}
		}
		if !allKnown {
			return false, false
		}
		return true, true
	}
	return false, false
}
