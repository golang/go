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
// The configuration of go test's analysis comes from the declarations
// of go.vet files (see vetfile.go). An explicit -vet=names flag runs
// only the enabled analyzers of those names (see
// work.analysisState.only).

import (
	"bytes"
	"context"
	"fmt"
	"maps"
	"path/filepath"
	"slices"
	"strings"

	"cmd/go/internal/base"
	"cmd/go/internal/build"
	"cmd/go/internal/modload"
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
// A reference is a declaration of a go.vet file.
type VetRef struct {
	Decl    *vetfile.Decl // syntactic declaration in go.vet file
	Std     bool          // declaration is in the standard library
	DirPath string        // import path of the directory of the declaring file, if any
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

// VisibleFrom reports whether the referent of an (enabling) reference
// is visible from package p.
func (ref *VetRef) VisibleFrom(p *Package) bool {
	return vetfile.Visible(dirImportPath(p), inStd(p), ref.Decl.Var.PkgPath)
}

// Position returns the position of the reference as "file:line:col",
// using the file name for display (see readVetFile).
func (ref *VetRef) Position() string {
	return ref.Decl.Position()
}

// Matched reports whether a negation textually matched (and removed)
// a positive reference for some root package. A negation that
// does not resolve is accepted if it matched.
func (ref *VetRef) Matched() bool { return ref.matched }

// AnalysisToolPackage returns a synthesized main package for an
// analysis tool and the source of its sole file. The tool contains
// the variables referenced by the specified references, positive
// (those that enable analyzers for some root package, after textual
// negation) and negative, subject to the checks below.
//
// The package of each positive reference must load. A reference
// whose package does not load is reported at each declaration that
// uses it, and dropped. (Whether the package declares the variable
// is discovered only when the tool is compiled; see
// AnalysisToolSource.)
//
// A negated variable is linked only if its package is already in the
// import closure of the packages of the positive references, since
// otherwise there is nothing for the negation to match. A negation
// that is not linked has no effect: its package is neither loaded nor
// checked, so a misspelled one goes unreported.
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
	// Load the package of each positive reference, exempt from the
	// rule for internal packages. go test loads the packages under
	// test following the module-loading edges of go.vet files (see
	// PackageOpts.ModVetFileEdges), so the packages of the
	// references are already in the module loader's package graph.
	//
	// Check that the package loaded without error and is
	// importable, recording a problem if not, and link the
	// variables of the valid references. (The check depends only
	// on the package, so all references to one variable succeed or
	// fail together.)
	//
	// The check does not include whether the package declares the
	// variable, which would require parsing the whole package: a
	// missing variable makes the analysis tool fail to compile,
	// with an error at the declaration (see AnalysisToolSource).
	// Nor does it check the variable's type, which is checked by
	// the analysis tool.
	var (
		pkgs   = make(map[string]*Package)     // loaded packages, by path
		linked = make(map[vetfile.Var]*VetRef) // linked variable -> its first reference
	)
	link := func(ref *VetRef) {
		if linked[ref.Decl.Var] == nil {
			linked[ref.Decl.Var] = ref
		}
	}
	for _, ref := range refs {
		if !ref.Decl.Enable {
			continue
		}
		path := ref.Decl.Var.PkgPath
		p, ok := pkgs[path]
		if !ok {
			p, _ = loadImport(ld, ctx, opts, nil, path, "", nil, &stk, nil, 0)
			pkgs[path] = p
		}
		var msg string
		switch {
		case p.Error != nil:
			msg = fmt.Sprintf("cannot load package %s: %v", path, p.Error)
		case p.Name == "main":
			msg = fmt.Sprintf("package %s is a program, not an importable package", path)
		}
		if msg != "" {
			ref.Problems = append(ref.Problems, msg)
			continue
		}
		link(ref)
		visit(p)
	}

	// Pass 2: disable
	//
	// Link the negative references in the (now complete) import
	// closure. Any other negation has nothing to match, so has no
	// effect. (A disable by name is applied in the dynamic stage.)
	for _, ref := range refs {
		if !ref.Decl.Enable && !ref.ByName() && importClosure[ref.Decl.Var.PkgPath] {
			link(ref)
		}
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

	return pmain, AnalysisToolSource(linked)
}

// AnalysisToolSource returns the source of the main package of an
// analysis tool that links the specified variables. The source must
// be saved as analysistool.go.
//
// The entry of each variable is preceded by a //line directive giving
// the position of the specified reference to it (in practice, its
// first, so an enable if there is one), so that the compiler reports
// a problem with the reference, such as a missing variable, at its
// declaration in a go.vet file. (Other references to the variable go
// unreported until the first is fixed.)
//
// If the package of a reference fails to compile, the compiler reports
// its errors, but nothing reports the reference.
func AnalysisToolSource(vars map[vetfile.Var]*VetRef) []byte {
	// The variables are in order of qualified name (see
	// gotestchecker.Main).
	byName := func(x, y vetfile.Var) int {
		return strings.Compare(x.String(), y.String())
	}
	sorted := slices.SortedFunc(maps.Keys(vars), byName)

	var buf bytes.Buffer
	fmt.Fprintf(&buf, "// Code generated by go test. DO NOT EDIT.\n\npackage main\n\nimport (\n\t%q\n", AnalysisToolDriver)
	pkgname := make(map[string]string) // pkgpath -> import name
	for _, v := range sorted {
		if _, ok := pkgname[v.PkgPath]; !ok {
			name := fmt.Sprintf("a%d", len(pkgname))
			pkgname[v.PkgPath] = name
			fmt.Fprintf(&buf, "\t%s %q\n", name, v.PkgPath)
		}
	}
	buf.WriteString(")\n\nfunc main() {\n\tgotestchecker.Main({\n")

	// directive writes a //line directive for the next line.
	directive := func(file string, line int) {
		fmt.Fprintf(&buf, "//line %s:%d\n", file, line)
	}
	for _, v := range sorted {
		// A relative file name is relative to the
		// directory of analysistool.go, so the
		// directive needs an absolute one.
		ref := vars[v]
		file := ref.Decl.Filename()
		if !filepath.IsAbs(file) {
			file = filepath.Join(base.Cwd(), file)
		}
		directive(file, ref.Decl.Pos.Line)
		fmt.Fprintf(&buf, "\t\t{%q, %s.%s},\n", v.String(), pkgname[v.PkgPath], v.Name)
	}
	if len(sorted) > 0 {
		// Position the rest at its lines of analysistool.go.
		directive("analysistool.go", bytes.Count(buf.Bytes(), []byte("\n"))+2)
	}
	buf.WriteString("\t})\n}\n")
	return buf.Bytes()
}
