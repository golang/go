// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package midway

import (
	"cmd/compile/internal/syntax"
	"cmd/compile/internal/types2"
	"fmt"
	"strings"
	"testing"
)

// checkPackageWithBranches parses and typechecks src like checkPackage in
// analysis_test.go, except it passes syntax.CheckBranches so the parser
// populates BranchStmt.Target and initializes info.Selections for DeepCopier.
func checkPackageWithBranches(t *testing.T, path, src string, imports mapImporter) (*types2.Package, *types2.Info, []*syntax.File) {
	t.Helper()
	var parseErr error
	errh := func(err error) {
		if parseErr == nil {
			parseErr = err
		}
	}
	f, err := syntax.Parse(syntax.NewFileBase(path+".go"), strings.NewReader(src), errh, nil, syntax.CheckBranches)
	if err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}
	if parseErr != nil {
		t.Fatalf("checkBranches %s: %v", path, parseErr)
	}
	info := &types2.Info{
		Defs:       make(map[*syntax.Name]types2.Object),
		Uses:       make(map[*syntax.Name]types2.Object),
		Selections: make(map[*syntax.SelectorExpr]*types2.Selection),
	}
	conf := types2.Config{Importer: imports}
	pkg, err := conf.Check(path, []*syntax.File{f}, info)
	if err != nil {
		t.Fatalf("typecheck %s: %v", path, err)
	}
	return pkg, info, []*syntax.File{f}
}

// collectStmts returns the set of all syntax.Stmt pointers under root.
func collectStmts(root syntax.Node) map[syntax.Stmt]bool {
	set := make(map[syntax.Stmt]bool)
	syntax.Inspect(root, func(n syntax.Node) bool {
		if s, ok := n.(syntax.Stmt); ok {
			set[s] = true
		}
		return true
	})
	return set
}

// collectOwnBodyStmts returns the set of syntax.Stmt pointers directly inside
// body, without descending into nested FuncLit bodies.
func collectOwnBodyStmts(body *syntax.BlockStmt) map[syntax.Stmt]bool {
	set := make(map[syntax.Stmt]bool)
	syntax.Inspect(body, func(n syntax.Node) bool {
		if _, isLit := n.(*syntax.FuncLit); isLit {
			return false
		}
		if s, ok := n.(syntax.Stmt); ok {
			set[s] = true
		}
		return true
	})
	return set
}

// verifyBodyBranchTargets checks that every non-fallthrough BranchStmt directly
// inside body has a non-nil Target inside that exact same function body (not in
// origStmts and not in another FuncLit), and recursively checks nested FuncLits.
func verifyBodyBranchTargets(t *testing.T, label string, body *syntax.BlockStmt, origStmts map[syntax.Stmt]bool) int {
	t.Helper()
	if body == nil {
		return 0
	}
	ownStmts := collectOwnBodyStmts(body)
	count := 0
	nested := 0
	syntax.Inspect(body, func(n syntax.Node) bool {
		if fl, ok := n.(*syntax.FuncLit); ok {
			nested++
			count += verifyBranchTargets(t, fmt.Sprintf("%s.FuncType#%d", label, nested), fl.Type, origStmts)
			count += verifyBodyBranchTargets(t, fmt.Sprintf("%s.FuncLit#%d", label, nested), fl.Body, origStmts)
			return false
		}
		bs, ok := n.(*syntax.BranchStmt)
		if !ok || bs.Tok == syntax.Fallthrough {
			return true
		}
		count++
		if bs.Target == nil {
			t.Errorf("%s: branch %v (label=%v) at %s has nil Target", label, bs.Tok, bs.Label, bs.Pos())
			return true
		}
		if origStmts[bs.Target] {
			t.Errorf("%s: branch %v (label=%v) at %s still points to original AST node %T", label, bs.Tok, bs.Label, bs.Pos(), bs.Target)
		}
		if !ownStmts[bs.Target] {
			t.Errorf("%s: branch %v (label=%v) at %s points outside its own function body to %T", label, bs.Tok, bs.Label, bs.Pos(), bs.Target)
		}
		if bs.Tok == syntax.Goto {
			ls, ok := bs.Target.(*syntax.LabeledStmt)
			if !ok {
				t.Errorf("%s: goto %s Target is %T, want *syntax.LabeledStmt", label, bs.Label.Value, bs.Target)
			} else if ls.Label.Value != bs.Label.Value {
				t.Errorf("%s: goto %s Target label is %s", label, bs.Label.Value, ls.Label.Value)
			}
		}
		return true
	})
	return count
}

// verifyBranchTargets checks every FuncDecl and FuncLit under root (including
// FuncLits inside type expressions such as shared Field.Type array lengths).
func verifyBranchTargets(t *testing.T, label string, root syntax.Node, origStmts map[syntax.Stmt]bool) int {
	t.Helper()
	if root == nil {
		return 0
	}
	if b, ok := root.(*syntax.BlockStmt); ok {
		return verifyBodyBranchTargets(t, label, b, origStmts)
	}
	count := 0
	nlit := 0
	syntax.Inspect(root, func(n syntax.Node) bool {
		switch n := n.(type) {
		case *syntax.FuncDecl:
			count += verifyBranchTargets(t, label+".Type", n.Type, origStmts)
			count += verifyBodyBranchTargets(t, label+".Body", n.Body, origStmts)
			return false
		case *syntax.FuncLit:
			nlit++
			count += verifyBranchTargets(t, fmt.Sprintf("%s.FuncLit#%d.Type", label, nlit), n.Type, origStmts)
			count += verifyBodyBranchTargets(t, fmt.Sprintf("%s.FuncLit#%d", label, nlit), n.Body, origStmts)
			return false
		}
		return true
	})
	return count
}

// TestDeepCopierBranchTargets verifies that DeepCopier and cloneExpr remap
// every non-fallthrough BranchStmt.Target onto the cloned AST without leaving
// unresolved fixups. It covers cases that break naive name-based tracking:
// duplicate label names across functions sharing a DeepCopier, nested FuncLits
// reusing outer labels, multiple blank "_" labels, stacked labels, labels with
// the same name as package-level SIMD declarations, and cloneExpr's nil stmts
// map.
func TestDeepCopierBranchTargets(t *testing.T) {
	simdSrc := `package simd
type _simd struct{}
type Int32s struct {
	_ _simd
	v [4]int32
}
`
	simdPkg, _, _ := checkPackageWithBranches(t, "simd", simdSrc, nil)

	userSrc := `package user

import "simd"

var pkgVec simd.Int32s

func pkgFn(v simd.Int32s) simd.Int32s { return v }

func seq(yield func(int) bool) {
	_ = yield(1)
}

var initBoundary = func() int {
	var v simd.Int32s
	_ = v
L0:
	switch {
	default:
		for x := range seq {
			if x == 1 {
				break L0
			}
		}
	}
	return 1
}()

func first() int {
	var v simd.Int32s
	_ = pkgFn(v)
	var ch chan int
_:
_:
G0:
L0:
	for x := range seq {
		if x == 0 {
			goto fwd
		}
	pkgVec:
		switch any(v).(type) {
		case simd.Int32s:
			for i := 0; i < 2; i++ {
				if i == 0 {
					continue L0
				}
				break pkgVec
			}
		default:
			select {
			case <-ch:
				break
			default:
				break L0
			}
		}
		_ = func() {
			// Reuse outer label names inside nested FuncLit.
		L0:
			for y := range seq {
				if y == 1 {
					break L0
				}
				continue
			}
		}
		if false {
			goto G0
		}
	}
fwd:
	switch 1 {
	case 1:
		fallthrough
	default:
	}
	return 0
}

// Reuse identical label names in a second function processed by the same DeepCopier.
func second() int {
	v := pkgVec
	_ = v
L0:
	for x := range seq {
		if x == 1 {
			break
		}
		continue L0
	}
	return 0
}
`
	pkg, info, files := checkPackageWithBranches(t, "user", userSrc, mapImporter{"simd": simdPkg, "unsafe": types2.Unsafe})
	origStmts := collectStmts(files[0])

	// Exercise cloneExpr directly (nil stmts map) on a FuncLit containing branches.
	for _, decl := range files[0].DeclList {
		vd, ok := decl.(*syntax.VarDecl)
		if !ok || len(vd.NameList) != 1 || vd.NameList[0].Value != "initBoundary" {
			continue
		}
		cloned := cloneExpr(vd.Values)
		if n := verifyBranchTargets(t, "cloneExpr(initBoundary)", cloned, origStmts); n == 0 {
			t.Fatal("cloneExpr(initBoundary) had 0 branches, want > 0")
		}
	}

	analyzer := NewAnalyzer(pkg, info)
	if !analyzer.Analyze(files) {
		t.Fatal("Analyze returned false, want true")
	}

	sizes := []int{0, 128}
	rewriter := NewRewriter(pkg, info, analyzer, sizes)

	// Verify DeepCopier leaves no pending unresolved branch fixups.
	for _, k := range sizes {
		copier := rewriter.newCopier(k)
		for _, decl := range files[0].DeclList {
			if _, isVar := decl.(*syntax.VarDecl); isVar {
				continue
			}
			if !rewriter.shouldIncludeDecl(decl) {
				continue
			}
			cloned := copier.CopyDecl(decl)
			fn, ok := cloned.(*syntax.FuncDecl)
			if !ok || (fn.Name.Value != fmt.Sprintf("first@simd%d", k) && fn.Name.Value != fmt.Sprintf("second@simd%d", k)) {
				continue
			}
			if n := verifyBranchTargets(t, fn.Name.Value, fn.Body, origStmts); n == 0 {
				t.Errorf("%s had 0 branches, want > 0", fn.Name.Value)
			}
		}
		if len(copier.branches) != 0 {
			t.Errorf("size %d: %d unresolved branch fixups remain", k, len(copier.branches))
		}
	}
}

// TestDeepCopierSharedFieldTypeBranches verifies that BranchStmt.Target
// remapping stays scoped per function body even when syntax/parser shares a
// Field.Type expression pointer across multi-name struct fields or parameter
// lists (e.g., "a, b [unsafe.Sizeof(func() { ... })]int").
func TestDeepCopierSharedFieldTypeBranches(t *testing.T) {
	simdSrc := `package simd
type _simd struct{}
type Int32s struct {
	_ _simd
	v [4]int32
}
`
	simdPkg, _, _ := checkPackageWithBranches(t, "simd", simdSrc, nil)

	userSrc := `package user

import (
	"simd"
	"unsafe"
)

func seq(yield func(int) bool) {
	_ = yield(1)
}

type sharedTopStruct struct {
	a, b [len([1]func(){func() {
		for x := range seq {
			if x == 1 {
				break
			}
		}
	}})]int
	v simd.Int32s
}

func sharedStructFields() int {
	var v simd.Int32s
	_ = v
	var s struct {
		a, b [unsafe.Sizeof(func() {
		L:
			for range seq {
				break L
			}
		})]int
		c, d [unsafe.Sizeof(func() {
			for range seq {
				break
			}
		})]int
	}
	return len(s.a) + len(s.b) + len(s.c) + len(s.d)
}

func sharedParamTypes(v simd.Int32s, a, b [unsafe.Sizeof(func() {
	for range seq {
		break
	}
})]int) int {
	_ = v
	return len(a) + len(b)
}
`
	pkg, info, files := checkPackageWithBranches(t, "user", userSrc, mapImporter{"simd": simdPkg, "unsafe": types2.Unsafe})
	origStmts := collectStmts(files[0])

	analyzer := NewAnalyzer(pkg, info)
	if !analyzer.Analyze(files) {
		t.Fatal("Analyze returned false, want true")
	}

	sizes := []int{0, 128}
	rewriter := NewRewriter(pkg, info, analyzer, sizes)

	for _, k := range sizes {
		copier := rewriter.newCopier(k)
		checked := 0
		for _, decl := range files[0].DeclList {
			if !rewriter.shouldIncludeDecl(decl) {
				continue
			}
			cloned := copier.CopyDecl(decl)
			var name string
			switch d := cloned.(type) {
			case *syntax.FuncDecl:
				name = d.Name.Value
			case *syntax.TypeDecl:
				name = d.Name.Value
			default:
				continue
			}
			checked++
			if n := verifyBranchTargets(t, name, cloned, origStmts); n == 0 {
				t.Errorf("%s had 0 branches, want > 0", name)
			}
		}
		if checked != 3 {
			t.Errorf("size %d: checked %d declarations, want 3", k, checked)
		}
		if len(copier.branches) != 0 {
			t.Errorf("size %d: %d unresolved branch fixups remain", k, len(copier.branches))
		}
	}
}
