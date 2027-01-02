// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package modload

// This file processes the module-loading dependencies created by
// references in go.vet files (GOEXPERIMENT=vetfiles).

import (
	"path/filepath"
	"slices"

	"cmd/go/internal/vetfile"
)

// appendVetFileEdges appends to the (imports, test imports) of pkg
// the applicable module-loading edges of any applicable 'enable'
// declarations from go.vet files.
//
// Declarations with "importers" scope are treated just like imports.
//
// Local declarations ("." and "./..." scopes) are treated like test
// imports in a main module (or std), whose tests are in "all", but
// like imports in a dependency module, whose tests are not.
//
// The "importers" and "." declarations are those of pkg's own
// directory; the "./..." declarations are those of it and its
// ancestors up to the root of its module, with the same stopping
// rules as go test (see [vetfile.EnclosingDirs]). So the edges of an
// ancestor's go.vet file, which need not belong to a package, are
// charged to each package beneath it.
//
// "go test B" applies B's local declarations whatever the main
// module, so the analyzer packages must be in "all" in order for tidy
// to record their modules in go.mod (needed for -mod=readonly with a
// pruned module graph) and for 'go mod vendor' to copy them.
//
// The edges are followed when loading for all build tags (go mod
// tidy, vendor, why, and go get), and by go test when it will analyze
// the packages (PackageOpts.VetFileEdges), so that the analyzer
// packages are in the package graph from which it builds its analysis
// tool. They never affect what a build links.
//
// Whenever they are followed, the edges propagate pkgInAll just like
// the imports they resemble, so the analyzer packages are in "all"
// (and go test all tests them), and go test checks the graph-pruning
// import invariant for their modules just as tidy maintains it.
//
// TODO(adonovan): go test follows the edges of every loaded package,
// including dependencies it will not analyze. So, with an untidy
// go.mod, "go test ./..." may report "updates to go.mod needed" for
// the module of an analyzer that is enabled only by a go.vet file of
// a dependency and is not used by this run. An alternative would be
// to propagate pkgInAll along these edges under go test only when the
// importer belongs to a main module, at the cost of tidy and go test
// disagreeing about whether such analyzer packages are in "all". A
// third would be to follow the edges only for packages that go test
// will analyze. Decide which is preferable.
func appendVetFileEdges(ld *Loader, pkg *loadPkg, importPaths, testImportPaths []string) (_, _ []string) {
	// TODO(adonovan): opt: record go.vet files in the module index.
	// TODO(adonovan): factor the common ideas with [load.AnalyzersFor].

	var (
		pkgdir     = filepath.Clean(pkg.dir)
		std        = vetfile.InStd(pkgdir, pkg.path) // consistent with [loadPkg.inStd]
		localPaths *[]string
	)

	if pkg.inStd || ld.MainModules.Contains(pkg.mod.Path) {
		localPaths = &testImportPaths // main module or std: its tests are in "all"
	} else {
		localPaths = &importPaths // dependency module: its tests are not in "all"
	}

	vetFileDecls := func(dir, dirPath string) []*vetfile.Decl {
		f, err := vetfile.Read(dir, dirPath, std)
		if err != nil {
			return nil // missing, unreadable, or invalid: skip; go test will report it
		}
		return f.Decls
	}

	addEdge := func(list *[]string, decl *vetfile.Decl) {
		if !slices.Contains(*list, decl.Var.PkgPath) {
			*list = append(*list, decl.Var.PkgPath)
			if pkg.vetEnableDecls == nil {
				pkg.vetEnableDecls = make(map[string]*vetfile.Decl)
			}
			pkg.vetEnableDecls[decl.Var.PkgPath] = decl
		}
	}

	// Current directory: "importers" and "." scopes
	for _, decl := range vetFileDecls(pkgdir, pkg.path) {
		if decl.Enable {
			switch decl.Scope {
			case "importers":
				addEdge(&importPaths, decl)
			case ".":
				addEdge(localPaths, decl)
			}
		}
	}

	// Ancestor directories: "./..." scope
	for dir, from := range vetfile.EnclosingDirs(pkgdir, pkg.path, pkg.mod.Path) {
		for _, decl := range vetFileDecls(dir, from) {
			if decl.Enable && decl.Scope == "./..." {
				addEdge(localPaths, decl)
			}
		}
	}

	return importPaths, testImportPaths
}

// vetEnableDeclOf returns the 'enable' declaration of a go.vet file
// by which the package importer refers to the package at path, or nil
// if importer imports path normally (or not at all).
func vetEnableDeclOf(importer *loadPkg, path string) *vetfile.Decl {
	if importer.testOf != nil {
		importer = importer.testOf
	}
	return importer.vetEnableDecls[path]
}
