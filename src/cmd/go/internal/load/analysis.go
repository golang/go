// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package load

// This file supports analysis in go test: the configuration of the
// analyzers that apply to each root package (one for which go test
// reports diagnostics, as opposed to a dependency) as references to
// analyzer and suite variables, and the synthesis of the analysis
// tool that contains them. Planning and running the analysis is in
// cmd/go/internal/work/analysis.go.
//
// Resolution of the configuration has two stages. The static stage,
// here, determines which variables the tool links, from references
// to them, before the tool exists, and applies negations of whole
// variables textually. The dynamic stage (see
// work.Builder.planAnalysis) uses the tool's metadata to expand
// suites into their members, apply the remaining negations, and
// select the analyzers that apply to each package.
//
// The configuration of go test's analysis comes from its built-in
// configuration (which the -vet flag can override) and from the
// declarations of go.vet files (see vetfile.go), which in the standard
// library select members of the vet suite
// (internal/analysis/suite/vet).

import (
	"bytes"
	"context"
	"fmt"
	"iter"
	"maps"
	"slices"
	"strings"

	"cmd/go/internal/build"
	"cmd/go/internal/modload"
	"cmd/go/internal/search"
	"cmd/go/internal/vetfile"
)

// AnalysisToolDriver is the import path of the driver package linked
// into the synthesized analysis tool.
const AnalysisToolDriver = "internal/analysis/gotestchecker"

// analysisVetPackage is the package whose Suite variable holds the
// vet suite, from which go test's analyzers are selected.
const analysisVetPackage = "internal/analysis/suite/vet"

// A VetRef is a reference to an analyzer variable (pkg.Var) or to
// members of a suite variable (pkg.Var[*] or pkg.Var[A,B]), or (if
// !Decl.Enable) a negation of one, or of analyzers of a given Name.
//
// A reference is the declaration of a go.vet file, or (for go test's
// built-in configuration, as with an explicit -vet flag) a synthesized
// declaration, whose Scope and Pos are zero.
type VetRef struct {
	Decl    *vetfile.Decl // syntactic declaration in go.vet file (or 'go test -vet' flag)
	Std     bool          // declaration is in the standard library
	matched bool          // whether this ref negated a positive ref for some root package

	// Problems records problems with the reference encountered
	// before analysis (e.g. unresolvable package, nonexistent
	// suite member). They are reported once and cause nonzero
	// exit but do not prevent progress of other references.
	Problems []string
}

// InVetSuite reports whether the reference denotes the vet suite,
// internal/analysis/suite/vet.Suite.
func (ref *VetRef) InVetSuite() bool {
	return ref.Decl.Var == vetfile.Var{PkgPath: analysisVetPackage, Name: "Suite"} // (a disable by name has no Var)
}

// ByName reports whether the reference is a negation that names
// analyzers by Analyzer.Name rather than by reference. Such a negation
// is applied only in the dynamic stage, to every analyzer of that name;
// it is not linked into the tool.
func (ref *VetRef) ByName() bool { return ref.Decl.Name != "" }

// IsSuite reports whether the reference is to a suite (pkg.Var[x,y] or pkg.Var[*]).
func (ref *VetRef) IsSuite() bool { return ref.Decl.Members != nil }

// AllMembers reports whether the reference selects all members of a
// suite (pkg.Var[*]).
func (ref *VetRef) AllMembers() bool {
	return len(ref.Decl.Members) == 1 && ref.Decl.Members[0] == "*"
}

// wholeVar reports whether the reference denotes the whole variable:
// an analyzer, or all members of a suite. A negation of a whole
// variable is applied textually (statically).
func (ref *VetRef) wholeVar() bool {
	return !ref.ByName() && (!ref.IsSuite() || ref.AllMembers())
}

// HasPos reports whether the reference was declared in a file.
func (ref *VetRef) HasPos() bool { return ref.Decl.File != nil }

// VisibleFrom reports whether the referent of an (enabling) reference
// is visible from package p.
func (ref *VetRef) VisibleFrom(p *Package) bool {
	return vetfile.Visible(dirImportPath(p), inStd(p), ref.Decl.Var.PkgPath)
}

// Position returns the position of the reference as "file:line:col",
// using the file name for display (see readVetFile), or "-vet flag"
// for a reference of the configuration of an explicit -vet flag.
func (ref *VetRef) Position() string {
	if !ref.HasPos() {
		return "-vet flag"
	}
	return ref.Decl.Position()
}

// Matched reports whether a negation textually matched (and removed)
// a positive reference for some root package. A negation that
// does not resolve is accepted if it matched.
func (ref *VetRef) Matched() bool { return ref.matched }

// VetSuiteRef returns the reference denoted by an explicit -vet
// flag of go test: the members of the vet suite with the specified
// names, or all of them if names is nil. (Without the flag, go test's
// default checks are declared by GOROOT/src/go.vet, and other go.vet
// files of the standard library.)
func VetSuiteRef(names []string) *VetRef {
	var members []string
	if names == nil {
		members = []string{"*"}
	}
	for _, name := range names {
		// cmd/vet accepts some legacy names (see analysisflags).
		if legacy, ok := vetLegacyNames[name]; ok {
			name = legacy
		}
		if !slices.Contains(members, name) {
			members = append(members, name)
		}
	}
	return &VetRef{
		// fake "enable global vet.Suite[...]" decl
		Decl: &vetfile.Decl{
			Enable:  true,
			Scope:   "global",
			Var:     vetfile.Var{PkgPath: analysisVetPackage, Name: "Suite"},
			Members: members,
		},
	}
}

// vetLegacyNames maps the legacy names of vet analyzers, which the
// -vet flag of go test accepts for compatibility with cmd/vet, to
// their names.
//
// TODO(adonovan): it may be time to retire these old names.
var vetLegacyNames = map[string]string{
	"bool":       "bools",
	"buildtags":  "buildtag",
	"methods":    "stdmethods",
	"rangeloops": "loopclosure",
}

// AnalysisToolPackage returns a synthesized main package for an
// analysis tool and the source of its sole file. The tool contains
// the variables referenced by the specified references, positive
// (those that enable analyzers for some root package, after textual
// negation) and negative, subject to the checks below.
//
// The package of each positive reference must load. A reference
// whose package does not load is reported at each declaration that
// uses it, and dropped. (Whether the package declares the variable
// is discovered only if the tool fails to compile.)
//
// A negated variable is linked only if its package is already in the
// import closure of the packages of the positive references, since
// otherwise there is nothing for the negation to match. The package
// of a negation that is not linked must still resolve against the
// build list, unless the negation textually matched a positive
// reference.
//
// A disable by name is not linked, and needs no checks.
//
// It records the problems of the offending references (see
// VetRef.Problems).
//
// The package's imports are loaded without regard to the rule for
// internal packages, like the generated testmain: the tool must
// import analyzers (and negated variables) from internal packages of
// the main module and its dependencies, and the driver itself is an
// internal package of the standard library.
func AnalysisToolPackage(ld *modload.Loader, ctx context.Context, opts PackageOpts, refs []*VetRef) (pmain *Package, src []byte) {
	pmain = &Package{
		// Avoid de-nesting this literal until bootstrap has go1.27.
		PackagePublic: PackagePublic{
			Name:       "main",
			GoFiles:    []string{"analysistool.go"},
			ImportPath: "analysistool",
		},
		Internal: PackageInternal{
			Build:     &build.Package{Name: "main"},
			OmitDebug: true,
		},
	}
	pmain.Internal.ExeName = "analysistool"
	setToolFlags(ld, pmain)

	var stk ImportStack
	stk.Push(ImportInfo{Pkg: "analysistool"})
	defer stk.Pop()

	// Load the driver and the packages of positive references.
	// Standard packages are loaded directly. Others are loaded as
	// if named on the command line, so that they are added to the
	// module loader's package graph. Either way, they are exempt
	// from the rule for internal packages.
	//
	// TODO(adonovan): loading non-standard packages calls
	// modload.LoadPackages again, which mutates state shared with
	// the rest of the command, with observable consequences:
	//
	//  - It exits if errors have already been reported
	//    (base.ExitIfErrors). So if any package under test failed
	//    setup, or any go.vet file has an error, go test exits
	//    here, having built and run no tests, and reports nothing
	//    but those errors.
	//
	//  - It replaces the loader's package graph and requirements
	//    with those of these packages, so a later lookup of a
	//    package under test (or of its imports) would fail. For now,
	//    nothing in go test loads packages after this point.
	//
	//  - It marks these packages as named on the command line, so
	//    pattern-less -gcflags and -asmflags apply to them. As
	//    Packages are shared, that changes the build of the tests
	//    that import them, too.
	//
	// (So packages are loaded in batches, not one at a time.)
	// The fix is for the module loader to load the analyzer
	// packages along with the packages under test, or to extend its
	// package graph without replacing it.
	pkgs := make(map[string]*Package)
	load := func(paths []string) {
		var missing []string
		for _, path := range paths {
			if _, ok := pkgs[path]; ok {
				continue
			}
			if search.IsStandardImportPath(path) {
				pkgs[path], _ = loadImport(ld, ctx, opts, nil, path, "", nil, &stk, nil, 0)
			} else {
				missing = append(missing, path)
			}
		}
		if len(missing) > 0 {
			for _, p1 := range PackagesAndErrors(ld, ctx, opts, missing) {
				pkgs[p1.ImportPath] = p1
			}
		}
	}
	var positive, negative []*VetRef
	for _, ref := range refs {
		if ref.Decl.Enable {
			positive = append(positive, ref)
		} else {
			negative = append(negative, ref)
		}
	}
	load(append([]string{AnalysisToolDriver}, refPkgPaths(positive)...))

	// checkRef reports whether the package of the reference loaded
	// without error and is importable, recording a problem if not.
	// It does not check that the package declares the variable,
	// which would require parsing the whole package: a missing
	// variable makes the analysis tool fail to compile. Nor does it
	// check the variable's type, which is checked by the analysis
	// tool.
	checkRef := func(ref *VetRef) bool {
		path := ref.Decl.Var.PkgPath
		var msg string
		switch p := pkgs[path]; {
		case p == nil:
			msg = fmt.Sprintf("cannot find package %s", path)
		case p.Error != nil:
			msg = fmt.Sprintf("cannot load package %s: %v", path, p.Error)
		case p.Name == "main":
			msg = fmt.Sprintf("package %s is a program, not an importable package", path)
		default:
			return true
		}
		ref.Problems = append(ref.Problems, msg)
		return false
	}

	// importClosure is the import closure of the packages of the
	// linked positive references.
	importClosure := make(map[string]bool)
	var visit func(p *Package)
	visit = func(p *Package) {
		if !importClosure[p.ImportPath] {
			importClosure[p.ImportPath] = true
			for _, imp := range p.Internal.Imports {
				visit(imp)
			}
		}
	}

	// Pass 1: enable
	//
	// Check the positive references, and link the variables of the
	// valid ones. (checkRef depends only on the package, so all
	// references to one variable succeed or fail together.)
	linked := make(map[vetfile.Var]bool) // set of variables to link
	for _, ref := range positive {
		if !checkRef(ref) {
			continue
		}
		linked[ref.Decl.Var] = true
		visit(pkgs[ref.Decl.Var.PkgPath])
	}

	// Pass 2: disable
	//
	// Link the negative references in the (now complete) import closure.
	// The package of each other negation must resolve (against the build list),
	// unless the negation textually matched a positive reference.
	// (Those packages are loaded in a single batch; see load.)
	var unlinked []*VetRef
	for _, ref := range negative {
		switch {
		case ref.ByName():
			// applied by name in the dynamic stage
		case importClosure[ref.Decl.Var.PkgPath]:
			linked[ref.Decl.Var] = true
		case !ref.Matched():
			unlinked = append(unlinked, ref)
		}
	}
	load(refPkgPaths(unlinked))
	for _, ref := range unlinked {
		checkRef(ref)
	}

	// The main package imports the driver and the packages of the
	// linked variables, plus the packages needed by the linker.
	deps := []string{AnalysisToolDriver}
	for v := range linked {
		deps = append(deps, v.PkgPath)
	}
	slices.Sort(deps[1:])
	deps = slices.Compact(deps)
	ldDeps, err := LinkerDeps(ld, pmain)
	if err != nil && pmain.Error == nil {
		pmain.Error = &PackageError{Err: err}
	}
	deps = append(deps, ldDeps...)
	for _, dep := range deps {
		p1 := pkgs[dep]
		if p1 == nil {
			var err *PackageError
			p1, err = loadImport(ld, ctx, opts, nil, dep, "", nil, &stk, nil, 0)
			if err != nil && pmain.Error == nil {
				pmain.Error = err
				pmain.Incomplete = true
			}
			pkgs[dep] = p1
		}
		if p1.Error != nil && pmain.Error == nil {
			pmain.Error = p1.Error
			pmain.Incomplete = true
		}
		if !slices.Contains(pmain.Imports, dep) {
			pmain.Imports = append(pmain.Imports, dep)
			pmain.Internal.Imports = append(pmain.Internal.Imports, p1)
		}
	}

	return pmain, AnalysisToolSource(maps.Keys(linked))
}

// refPkgPaths returns the sorted package paths of the variables of
// the specified references, without duplicates.
func refPkgPaths(refs []*VetRef) []string {
	var paths []string
	for _, ref := range refs {
		paths = append(paths, ref.Decl.Var.PkgPath)
	}
	slices.Sort(paths)
	return slices.Compact(paths)
}

// AnalysisToolSource returns the source of the main package of an
// analysis tool that links the specified variables.
func AnalysisToolSource(vars iter.Seq[vetfile.Var]) []byte {
	var imps, entries bytes.Buffer
	pkgname := make(map[string]string) // pkgpath -> import name
	// The variables are in order of qualified name (see
	// gotestchecker.Main).
	byName := func(x, y vetfile.Var) int {
		return strings.Compare(x.String(), y.String())
	}
	for _, v := range slices.SortedFunc(vars, byName) {
		name, ok := pkgname[v.PkgPath]
		if !ok {
			name = fmt.Sprintf("a%d", len(pkgname))
			pkgname[v.PkgPath] = name
			fmt.Fprintf(&imps, "\t%s %q\n", name, v.PkgPath)
		}
		fmt.Fprintf(&entries, "\t\t{%q, %s.%s},\n", v.String(), name, v.Name)
	}
	return fmt.Appendf(nil, `// Code generated by go test. DO NOT EDIT.

package main

import (
	%q
%s)

func main() {
	gotestchecker.Main({
%s	})
}
`, AnalysisToolDriver, imps.Bytes(), entries.Bytes())
}
