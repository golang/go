// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package work

// This file defines the output of the (undocumented) go test flag
// -debug-vetconfig, which prints the tree of analyzers enabled for
// each root package. It builds only the analysis tool and queries its
// metadata; it does not build, analyze, or run the tests.

import (
	"cmp"
	"fmt"
	"io"
	"maps"
	"slices"
	"strings"

	"cmd/go/internal/load"
)

// PrintVetConfig prints the tree of analyzers enabled for any
// root package (go test -debug-vetconfig). It must be called after
// the analysismeta action has run.
func (b *Builder) PrintVetConfig(w io.Writer) {
	st := &b.analysis
	if len(st.roots) == 0 {
		fmt.Fprintf(w, "vet config: no packages are vetted\n")
		return
	}
	if st.plan == nil {
		fmt.Fprintf(w, "vet config: no analyzer metadata\n")
		return
	}
	b.printAnalyzerTree(w, b.analyzerLabels())
}

// analyzerLabels returns the display label of each analyzer linked
// into the tool, by index: its Name, followed, if the name is shared
// by several linked analyzers, by a number ("inspect#2") that is
// deterministic for a given set of analyzers (the order of indexes).
// Labels are unique. The table of analyzer names (or the analyzer
// tree) defines each number.
func (b *Builder) analyzerLabels() []string {
	st := &b.analysis
	byName := make(map[string][]int)
	for i, an := range st.plan.analyzers {
		byName[an.Name] = append(byName[an.Name], i)
	}
	labels := make([]string, len(st.plan.analyzers))
	for name, indexes := range byName {
		if len(indexes) == 1 {
			labels[indexes[0]] = name
			continue
		}
		for i, h := range indexes { // (in increasing order)
			labels[h] = fmt.Sprintf("%s#%d", name, i+1)
		}
	}
	return labels
}

// printAnalyzerTree prints the analyzers enabled for any root
// package, grouped by the declaration that enabled them (the most
// specific one, for each package), each with the analyzers it
// requires nested recursively beneath it. An analyzer that has
// already been shown is not expanded again: its requirements are
// listed inline, as in "ctrlflow -> inspect".
//
// The first occurrence of an analyzer whose name is ambiguous (see
// analyzerLabels) also shows its Run function, which defines its
// number.
func (b *Builder) printAnalyzerTree(w io.Writer, labels []string) {
	st := &b.analysis // (st.plan: see PrintVetConfig)

	// Group the enabled analyzers by the declaration that enabled them.
	groups := make(map[*load.VetRef]map[int]bool) // enabling reference -> indexes
	analyzers := make(map[int]bool)
	for _, a := range st.roots {
		for h, ref := range st.plan.reported[a] {
			if groups[ref] == nil {
				groups[ref] = make(map[int]bool)
			}
			groups[ref][h] = true
			analyzers[h] = true
		}
	}
	if len(groups) == 0 {
		fmt.Fprintf(w, "vet config: no analyzers enabled\n")
		return
	}
	// Sort the declarations by position.
	decls := slices.SortedFunc(maps.Keys(groups), func(x, y *load.VetRef) int {
		return cmp.Compare(x.Position(), y.Position())
	})
	// describe describes a declaration, with its scope described by
	// the declaring package, e.g. "p", "p/...", or "importers(p)".
	describe := func(ref *load.VetRef) string {
		scope := ref.DirPath
		if scope == "" {
			scope = "std" // GOROOT/src
		}
		switch ref.Decl.Scope {
		case "./...":
			scope += "/..."
		case "importers":
			scope = "importers(" + scope + ")"
		case "global":
			scope = "all packages"
		}
		return ref.Decl.Ref() + " for " + scope
	}

	plural := func(n int, noun string) string {
		if n == 1 {
			return "1 " + noun
		}
		return fmt.Sprintf("%d %ss", n, noun)
	}
	fmt.Fprintf(w, "vet config: %s enabled by %s:\n", plural(len(analyzers), "analyzer"), plural(len(decls), "declaration"))
	shown := make(map[int]bool)
	names := func(indexes []int) string {
		var res []string
		for _, h := range indexes {
			res = append(res, labels[h])
		}
		return strings.Join(res, ", ")
	}
	var visit func(h int, indent string)
	visit = func(h int, indent string) {
		line := indent + labels[h]
		if !shown[h] && labels[h] != st.plan.analyzers[h].Name {
			// Show the package for each ambiguous label.
			line += " (" + st.plan.analyzers[h].RunFunc + ")"
		}
		shown[h] = true
		// List the already-shown requirements inline,
		// and expand the others beneath. (Once an analyzer
		// has been expanded, all its requirements are shown.)
		var inline, expand []int
		for _, req := range st.plan.analyzers[h].Requires {
			if shown[req] {
				inline = append(inline, req)
			} else {
				expand = append(expand, req)
			}
		}
		if len(inline) > 0 {
			line += " -> " + names(inline)
		}
		fmt.Fprintln(w, line)
		for _, req := range expand {
			visit(req, indent+"  ")
		}
	}
	for _, decl := range decls {
		fmt.Fprintf(w, "  %s: %s\n", decl.Position(), describe(decl))
		for _, h := range slices.SortedFunc(maps.Keys(groups[decl]), func(x, y int) int {
			return strings.Compare(labels[x], labels[y])
		}) {
			visit(h, "    ")
		}
	}
}
