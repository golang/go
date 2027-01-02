// Copyright 2024 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package modernize

import (
	_ "embed"
	"go/ast"
	"go/constant"
	"go/format"
	"go/token"
	"go/types"
	"iter"
	"regexp"
	"strings"

	"golang.org/x/tools/go/analysis"
	"golang.org/x/tools/go/analysis/passes/inspect"
	"golang.org/x/tools/go/ast/inspector"
	"golang.org/x/tools/internal/analysis/analyzerutil"
	"golang.org/x/tools/internal/moreiters"
	"golang.org/x/tools/internal/packagepath"
	"golang.org/x/tools/internal/refactor"
	"golang.org/x/tools/internal/stdlib"
	"golang.org/x/tools/internal/typesinternal"
	"golang.org/x/tools/internal/typesinternal/typeindex"
)

//go:embed doc.go
var doc string

// Suite lists all modernize analyzers.
var Suite = []*analysis.Analyzer{
	AnyAnalyzer,
	AtomicTypesAnalyzer,
	EmbedLitAnalyzer,
	ErrorsAsTypeAnalyzer,
	ForVarAnalyzer,
	importCommentAnalyzer, // awaiting public symbol
	MapsLoopAnalyzer,
	MinMaxAnalyzer,
	NewExprAnalyzer,
	PlusBuildAnalyzer,
	RangeIntAnalyzer,
	reflectTypeAssertAnalyzer, // awaiting public symbol
	ReflectTypeForAnalyzer,
	slicesBackwardAnalyzer, // awaiting public symbol
	slicesClipAnalyzer,     // awaiting public symbol
	SlicesContainsAnalyzer,
	SlicesSortAnalyzer,
	StdIteratorsAnalyzer,
	StringsCutAnalyzer,
	StringsCutPrefixAnalyzer,
	StringsSeqAnalyzer,
	StringsBuilderAnalyzer,
	TestingContextAnalyzer,
	unsafeFuncsAnalyzer, // awaiting public symbol
	WaitGroupGoAnalyzer,

	// Not included:
	//
	// AppendClippedAnalyzer, 	// not nil-preserving
	// BLoopAnalyzer, 		// may skew benchmark results, see golang/go#74967
	// FmtAppendfAnalyzer, 		// makes code less clear, see golang/go#77581
	// OmitZeroAnalyzer, 		// other packages may read the omitempty tag, see golang/go#83236
	// SlicesDeleteAnalyzer, 	// not nil-preserving
}

// -- helpers --

// formatExprs formats a comma-separated list of expressions.
func formatExprs(fset *token.FileSet, exprs []ast.Expr) string {
	var buf strings.Builder
	for i, e := range exprs {
		if i > 0 {
			buf.WriteString(",  ")
		}
		format.Node(&buf, fset, e) // ignore errors
	}
	return buf.String()
}

// isZeroIntConst reports whether e is an integer whose value is 0.
func isZeroIntConst(info *types.Info, e ast.Expr) bool {
	return isIntLiteral(info, e, 0)
}

// isIntLiteral reports whether e is an integer with given value.
func isIntLiteral(info *types.Info, e ast.Expr, n int64) bool {
	return info.Types[e].Value == constant.MakeInt64(n)
}

// isInteger reports whether t is an integer type.
func isInteger(t types.Type) bool {
	basic, ok := t.Underlying().(*types.Basic)
	return ok && basic.Info()&types.IsInteger != 0
}

// filesUsingGoVersion returns a cursor for each *ast.File in the inspector
// that uses at least the specified version of Go (e.g. "go1.24").
//
// The pass's analyzer must require [inspect.Analyzer].
//
// TODO(adonovan): opt: eliminate this function, instead following the
// approach of [fmtappendf], which uses typeindex and
// [analyzerutil.FileUsesGoVersion]; see "Tip" documented at the
// latter function for motivation.
func filesUsingGoVersion(pass *analysis.Pass, version string) iter.Seq[inspector.Cursor] {
	inspect := pass.ResultOf[inspect.Analyzer].(*inspector.Inspector)

	return func(yield func(inspector.Cursor) bool) {
		for curFile := range inspect.Root().Children() {
			file := curFile.Node().(*ast.File)
			if analyzerutil.FileUsesGoVersion(pass, file, version) && !yield(curFile) {
				break
			}
		}
	}
}

// within reports whether the current pass is analyzing one of the
// specified standard packages or their dependencies.
func within(pass *analysis.Pass, pkgs ...string) bool {
	path := pass.Pkg.Path()
	return packagepath.MaybeStdPackage(path) &&
		moreiters.Contains(stdlib.Dependencies(pkgs...), path)
}

var (
	builtinAny     = types.Universe.Lookup("any")
	builtinAppend  = types.Universe.Lookup("append")
	builtinBool    = types.Universe.Lookup("bool")
	builtinInt     = types.Universe.Lookup("int")
	builtinFalse   = types.Universe.Lookup("false")
	builtinLen     = types.Universe.Lookup("len")
	builtinMake    = types.Universe.Lookup("make")
	builtinNew     = types.Universe.Lookup("new")
	builtinNil     = types.Universe.Lookup("nil")
	builtinRecover = types.Universe.Lookup("recover")
	builtinString  = types.Universe.Lookup("string")
	builtinTrue    = types.Universe.Lookup("true")
	byteSliceType  = types.NewSlice(types.Typ[types.Byte])
	omitemptyRegex = regexp.MustCompile(`(?:^json| json):"[^"]*(,omitempty)(?:"|,[^"]*")\s?`)
	errorType      = types.Universe.Lookup("error").Type()
)

// lookup returns the symbol denoted by name at the position of the cursor.
func lookup(info *types.Info, cur inspector.Cursor, name string) types.Object {
	scope := typesinternal.EnclosingScope(info, cur)
	_, obj := scope.LookupParent(name, cur.Node().Pos())
	return obj
}

// uses reports whether the subtree cur contains a use of obj.
func uses(index *typeindex.Index, cur inspector.Cursor, obj types.Object) bool {
	for use := range index.Uses(obj) {
		if cur.Contains(use) {
			return true
		}
	}
	return false
}

func first[T any](x T, _ any) T { return x }

// freshName returns a fresh name at the given pos and scope based on preferredName.
// It generates a new name using refactor.FreshName only if:
// (a) the preferred name is already defined at definedCur, and
// (b) there are references to it from within usedCur.
// If useAfterPos.IsValid(), the references must be after
// useAfterPos within usedCur in order to warrant a fresh name.
// Otherwise, it returns preferredName, since shadowing is valid in this case.
// (declaredCur and usedCur may be identical in some use cases).
func freshName(info *types.Info, index *typeindex.Index, scope *types.Scope, pos token.Pos, defCur inspector.Cursor, useCur inspector.Cursor, useAfterPos token.Pos, preferredName string) string {
	obj := lookup(info, defCur, preferredName)
	if obj == nil {
		// preferredName has not been declared here.
		return preferredName
	}
	for use := range index.Uses(obj) {
		if useCur.Contains(use) && use.Node().Pos() >= useAfterPos {
			return refactor.FreshName(scope, pos, preferredName)
		}
	}
	// Name is taken but not used in the given block; shadowing is acceptable.
	return preferredName
}

// isLocal reports whether obj is local to some function.
// Precondition: not a struct field or interface method.
func isLocal(obj types.Object) bool {
	// [... 5=stmt 4=func 3=file 2=pkg 1=universe]
	var depth int
	for scope := obj.Parent(); scope != nil; scope = scope.Parent() {
		depth++
	}
	return depth >= 4
}

func is[T any](x any) bool {
	_, ok := x.(T)
	return ok
}

func cond[T any](cond bool, t, f T) T {
	if cond {
		return t
	} else {
		return f
	}
}

// hasCgoType reports whether formatting t with [types.TypeString] could emit a
// Cgo-generated _Ctype_* or _Cfunc_* identifier.
func hasCgoType(t types.Type) bool {
	switch t := t.(type) {
	case typesinternal.NamedOrAlias:
		name := t.Obj().Name()
		if strings.HasPrefix(name, "_Ctype_") || strings.HasPrefix(name, "_Cfunc_") {
			return true
		}
		// Do not recurse into Underlying/Rhs: TypeString formats a named or
		// alias type by its own name and type arguments.
		return moreiters.Any(t.TypeArgs().Types(), hasCgoType)
	case *types.Pointer:
		return hasCgoType(t.Elem())
	case *types.Slice:
		return hasCgoType(t.Elem())
	case *types.Array:
		return hasCgoType(t.Elem())
	case *types.Chan:
		return hasCgoType(t.Elem())
	case *types.Map:
		return hasCgoType(t.Key()) || hasCgoType(t.Elem())
	case *types.Struct:
		return moreiters.Any(t.Fields(), func(f *types.Var) bool {
			return hasCgoType(f.Type())
		})
	case *types.Interface:
		return moreiters.Any(t.ExplicitMethods(), func(m *types.Func) bool {
			return hasCgoType(m.Type())
		}) || moreiters.Any(t.EmbeddedTypes(), hasCgoType)
	case *types.Signature:
		// Ignore Recv (method signatures are reached from Interface) and
		// TypeParams (value types cannot be generic signatures).
		return hasCgoType(t.Params()) || hasCgoType(t.Results())
	case *types.Tuple:
		return moreiters.Any(t.Variables(), func(v *types.Var) bool {
			return hasCgoType(v.Type())
		})
	case *types.Union:
		return moreiters.Any(t.Terms(), func(term *types.Term) bool {
			return hasCgoType(term.Type())
		})
	case *types.Basic, *types.TypeParam:
		// TypeString formats Basic and TypeParam by their own Go name,
		// not their constraints.
		return false
	default:
		panic(t)
	}
}
