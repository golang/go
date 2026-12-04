// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package load

// This file implements workspace-specified analyzers in go test:
// directories enable analyzers with directives (enable and disable
// declarations) in a file named go.vet, whose syntax follows that of
// go.mod, and go test runs them over the relevant packages (with
// GOEXPERIMENT=vetfiles; see cfg.Experiment.VetFiles). For now, only
// the go.vet files of the standard library (GOROOT/src) are read;
// they declare go test's vet checks.
//
// This file implements the static stage of resolution for the
// declarations: parsing them, and computing which apply to each
// root package (with textual negation).
//
// See go.dev/issue/82464.

import (
	"errors"
	"io/fs"
	"path/filepath"
	"slices"

	"cmd/go/internal/base"
	"cmd/go/internal/cfg"
	"cmd/go/internal/vetfile"
	"cmd/internal/par"

	"golang.org/x/mod/modfile"
)

// readVetFile returns the references declared by the
// declarations of the go.vet file in dir, whose import path is
// dirPath, and which belongs to the standard library if std (see
// [vetfile.InStd] and [vetfile.Read]), if any. A missing,
// unreadable, or invalid file yields no references.
//
// The results are cached, so each declaration yields a single
// VetRef, whose identity matters: references are keys of sets,
// and record whether a negation matched. Likewise, the problems
// with the file (a failure to read it, other than its absence, or
// errors in it) are reported once, when it is first read,
// and cause go test to fail. A file with any error is ignored
// entirely: none of its declarations take effect.
//
// Declarations that are invalid in dir (see [vetfile.Read]),
// such as a reference to a package that is not visible from dir, are
// likewise errors. (The cache is keyed by dir alone, so all callers
// must agree on dirPath and std, which are properties of the tree of
// the package whose directory or ancestor dir is; see
// [vetfile.EnclosingDirs].)
func readVetFile(dir, dirPath string, std bool) []*VetRef {
	return vetFileCache.Do(dir, func() []*VetRef {
		if !std {
			// TODO(adonovan): relax this restriction (see CL 857003).
			return nil // only the go.vet files of std are read
		}
		f, err := vetfile.Read(dir, dirPath, std)
		if err != nil {
			if list, ok := errors.AsType[modfile.ErrorList](err); ok {
				for i := range list {
					base.Errorf("go: %v", &list[i]) // (modfile.Error has a pointer receiver)
				}
			} else if !errors.Is(err, fs.ErrNotExist) {
				base.Errorf("go: %v", err)
			}
			return nil
		}
		var refs []*VetRef
		for _, decl := range f.Decls {
			refs = append(refs, &VetRef{Decl: decl, Std: std})
		}
		return refs
	})
}

var vetFileCache par.Cache[string, []*VetRef] // see readVetFile; keyed by directory

// dirImportPath returns the import path of the directory of package
// p. A test variant (P [P.test]) or external test package (P_test) is
// in the directory of P.
func dirImportPath(p *Package) string {
	path := p.ImportPath
	if p.ForTest != "" && (path == p.ForTest || path == p.ForTest+"_test") {
		path = p.ForTest
	}
	return path
}

// inStd reports whether package p belongs to the standard library
// (see [vetfile.InStd]). A test variant or external test package
// belongs where its package does.
func inStd(p *Package) bool {
	return vetfile.InStd(p.Dir, dirImportPath(p))
}

// inModule reports whether the go.vet declarations of package p may
// apply: it belongs to a module (perhaps vendored) or GOROOT.
//
// It may returns false for non-std packages in GOPATH mode
// (GO111MODULE=off), for a command-line-arguments package.
func inModule(p *Package) bool {
	// (Every package should have a p.Dir; but let's
	// be defensive before calling readVetFile(p.Dir, path).)
	return p.Dir != "" && !p.Internal.CmdlineFiles && (p.Goroot || p.Module != nil)
}

// importersCache memoizes importersRefs.
var importersCache par.Cache[*Package, []*VetRef]

// importersRefs returns the "importers" references declared by the
// go.vet files of the (non-reflexive) transitive imports of p,
// in a deterministic order.
func importersRefs(p *Package) []*VetRef {
	// Results are memoized bottom-up, so the total cost is linear
	// in the size of the import graph. The graph is acyclic (a
	// package in an import cycle has an error, so go test does not
	// analyze it), so the recursion never re-enters Do for the same
	// package, which would deadlock.
	//
	// TODO(adonovan): opt: use a bit-vector fixed-point iteration
	// to compute reachability more scalably.
	return importersCache.Do(p, func() []*VetRef {
		var refs []*VetRef
		seen := make(map[*VetRef]bool)
		add := func(ref *VetRef) {
			if !seen[ref] {
				seen[ref] = true
				refs = append(refs, ref)
			}
		}
		for _, imp := range p.Internal.Imports {
			if inModule(imp) {
				for _, ref := range readVetFile(imp.Dir, imp.ImportPath, inStd(imp)) {
					if ref.Decl.Scope == "importers" {
						add(ref)
					}
				}
			}
			for _, ref := range importersRefs(imp) {
				add(ref)
			}
		}
		return refs
	})
}

// AnalyzersFor returns the references that apply to root package p,
// after textual negation.
//
// A root package is a test variant "P [P.test]", an external test
// package "P_test", or a package without tests.
//
// References with errors are discarded; problems are reported as a
// side effect as they are discovered (see [readVetFile]).
//
// The result contains a mix of positive (enable) and negative
// (disable) references. Positive references are ordered by decreasing
// specificity. Order is immaterial for negations since a negation
// prevails over every positive reference, however specific.
//
// Negations of whole variables have already been applied textually,
// removing the positive references they match. All negations must be
// applied again, after positive references by Analyzer index have
// been resolved and the analyzers names and aliasing are known.
//
// The "." and "./..." declarations of p's directory and its ancestors
// (up to the root of its module) apply if p belongs to a module (main
// or not) or the standard library. The "importers" declarations of
// p's transitive imports apply if p belongs to a module or the
// standard library; otherwise only those of the standard library
// apply.
//
// If vetFlag is non-nil, it is the reference of an explicit -vet flag
// (see [VetSuiteRef]), which overrides the standard library's
// configuration of the vet checks (see [vetFlagOverrides]), and
// applies to every root package, least specifically.
//
// All calls must precede [AnalysisToolPackage], which consults the
// negations they matched (see [VetRef.Matched]).
//
// Not safe for concurrent use.
func AnalyzersFor(p *Package, vetFlag *VetRef) []*VetRef {
	var (
		// refs, in order of specificity
		ancestors []*VetRef // "." and "./..."
		importers []*VetRef // "importers" and "global"

		wholeVarNegations = make(map[vetfile.Var][]*VetRef) // whole-var negations (among ancestors), by var
	)

	// Scan ancestor directories for "." and "./..." decls.
	//
	// The declarations of GOROOT/src/go.vet and
	// GOROOT/src/cmd/go.vet apply to the external test packages
	// of std and cmd (which are not Standard), but not to their
	// vendored packages.
	if inModule(p) {
		var modPath string
		if p.Module != nil {
			modPath = p.Module.Path
		}
		pkgPath := dirImportPath(p) // remove "_test"
		std := inStd(p)             // (and so of each enclosing directory)
		for dir, dirPath := range vetfile.EnclosingDirs(p.Dir, pkgPath, modPath) {
			for _, ref := range readVetFile(dir, dirPath, std) {
				// (Only p's own directory has p's import path.)
				if ref.Decl.Scope == "./..." || ref.Decl.Scope == "." && dirPath == pkgPath {
					ancestors = append(ancestors, ref)
					if !ref.Decl.Enable && ref.wholeVar() {
						wholeVarNegations[ref.Decl.Var] = append(wholeVarNegations[ref.Decl.Var], ref)
					}
				}
			}
		}
	}

	// Gather the "importers" declarations of p's transitive imports.
	for _, ref := range importersRefs(p) {
		// An "importers" declaration applies to every
		// importer, even one from which its analyzer is
		// not visible (because it is internal to the
		// declaring package's tree); such an importer can
		// disable it by name (`disable . "name"`).
		if inModule(p) || ref.Std {
			importers = append(importers, ref)
		}
	}

	// The "global" declarations of GOROOT/src/go.vet (go test's
	// default checks) apply to every package, least specifically.
	for _, a := range readVetFile(filepath.Clean(cfg.GOROOTsrc), "", true) {
		if a.Decl.Scope == "global" {
			importers = append(importers, a)
		}
	}

	// Apply negations of whole variables textually.
	var result []*VetRef
	for _, ref := range slices.Concat(ancestors, importers) {
		if ref.Decl.Enable {
			if negs := wholeVarNegations[ref.Decl.Var]; negs != nil {
				// All these negative refs matched this positive ref.
				for _, neg := range negs {
					neg.matched = true
				}
				continue // discard this positive ref as its var was wholly negated
			}
		}
		result = append(result, ref)
	}

	// The -vet=... flag disables the standard library's
	// configuration of the vet checks and enables only the
	// named ones.
	if vetFlag != nil {
		result = slices.DeleteFunc(result, vetFlagOverrides)
		result = append(result, vetFlag)
	}

	return result
}

// vetFlagOverrides reports whether an explicit -vet flag of go test
// overrides the reference: whether it belongs to the standard library's
// configuration of the vet checks, that is, it is a declaration of the
// standard library that refers to the vet suite, or that disables
// analyzers by name (such as unsafeptr in GOROOT/src/go.vet). Other
// declarations of the standard library, which enable analyzers outside
// the vet suite, are unaffected by the flag.
func vetFlagOverrides(ref *VetRef) bool {
	return ref.Std && (ref.InVetSuite() || ref.ByName())
}
