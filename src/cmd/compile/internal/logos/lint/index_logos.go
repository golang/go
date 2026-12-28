// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package lint

import (
	"bytes"
	"sync"

	"cmd/compile/internal/logos/facts"
	"cmd/compile/internal/syntax"
	"cmd/compile/internal/types2"
)

var linknameMarker = []byte("//go:linkname ")

type inputCache struct {
	dirsOnce  sync.Once
	pkgDirs   *packageDirectives
	idxOnce   sync.Once
	idx       *packageIndex
	locksOnce sync.Once
	locks     *lockAudit
}

func (in *Input) ensureCache() *inputCache {
	if in == nil {
		return nil
	}
	if c := in.cache.Load(); c != nil {
		return c
	}
	fresh := &inputCache{}
	if in.cache.CompareAndSwap(nil, fresh) {
		return fresh
	}
	return in.cache.Load()
}

type packageIndex struct {
	syntaxImports        map[string]bool
	directImports        map[string]bool
	graphPkgs            map[string]*types2.Package
	filesWithLinkname    []*syntax.File
	hasImportedLockFacts bool
	unknownGraph         bool
}

func buildPackageIndex(in *Input) *packageIndex {
	idx := &packageIndex{}
	if in == nil {
		idx.unknownGraph = true
		idx.hasImportedLockFacts = true
		return idx
	}
	for _, f := range in.Files {
		for _, d := range f.DeclList {
			imp, ok := d.(*syntax.ImportDecl)
			if !ok || imp.Path == nil || imp.Path.Kind != syntax.StringLit {
				continue
			}
			if p, ok := literalString(imp.Path); ok {
				if idx.syntaxImports == nil {
					idx.syntaxImports = make(map[string]bool, 4)
					idx.directImports = make(map[string]bool, 8)
				}
				idx.syntaxImports[p] = true
				idx.directImports[p] = true
			}
		}
		if src, ok := in.Sources[f]; ok && bytes.Contains(src, linknameMarker) {
			idx.filesWithLinkname = append(idx.filesWithLinkname, f)
		}
	}
	if in.Pkg == nil {
		idx.unknownGraph = true
		idx.hasImportedLockFacts = true
		return idx
	}
	imports := in.Pkg.Imports()
	if self := in.Pkg.Path(); self != "" {
		if idx.directImports == nil {
			idx.directImports = make(map[string]bool, len(imports)+1)
		}
		idx.directImports[self] = true
		idx.graphPkgs = make(map[string]*types2.Package, len(imports)*4+1)
		idx.graphPkgs[self] = in.Pkg
	}
	if len(imports) == 0 {
		return idx
	}
	if idx.directImports == nil {
		idx.directImports = make(map[string]bool, len(imports))
	}
	if idx.graphPkgs == nil {
		idx.graphPkgs = make(map[string]*types2.Package, len(imports)*4)
	}
	queue := make([]*types2.Package, 0, len(imports)*2)
	for _, imp := range imports {
		if imp == nil {
			continue
		}
		p := imp.Path()
		idx.directImports[p] = true
		if _, seen := idx.graphPkgs[p]; !seen {
			idx.graphPkgs[p] = imp
			queue = append(queue, imp)
		}
	}
	for len(queue) > 0 {
		imp := queue[0]
		queue = queue[1:]
		if !idx.hasImportedLockFacts {
			if f, ok := facts.Lookup(imp.Path()); ok && f != nil && len(f.Locks) > 0 {
				idx.hasImportedLockFacts = true
			}
		}
		for _, sub := range imp.Imports() {
			if sub == nil {
				continue
			}
			sp := sub.Path()
			if _, seen := idx.graphPkgs[sp]; !seen {
				idx.graphPkgs[sp] = sub
				queue = append(queue, sub)
			}
		}
	}
	return idx
}

func (idx *packageIndex) hasSyntaxImport(path string) bool {
	return idx.syntaxImports[path]
}

func (idx *packageIndex) hasDirectImport(path string) bool {
	if idx.unknownGraph {
		return true
	}
	return idx.directImports[path]
}

func (idx *packageIndex) hasImportInGraph(path string) bool {
	if idx.unknownGraph {
		return true
	}
	if idx.syntaxImports[path] {
		return true
	}
	_, ok := idx.graphPkgs[path]
	return ok
}

func (idx *packageIndex) packageByPath(path string) *types2.Package {
	return idx.graphPkgs[path]
}

func (idx *packageIndex) mayMatch(ruleID string) bool {
	switch ruleID {
	case "portability::atomic_plain_int64":
		return idx.hasDirectImport(atomicPath)
	case "perf::time_after_in_loop":
		return idx.hasImportInGraph("time")
	case "perf::static_reflect":
		return idx.hasDirectImport("reflect")
	case "pedantic::unsafe_outside_unsafe_file":
		return idx.hasSyntaxImport("unsafe")
	case "correctness::arena_pointer_escape":
		return idx.hasImportInGraph("unsafe") || idx.hasImportInGraph("reflect")
	case "correctness::linkname_mismatch":
		return len(idx.filesWithLinkname) > 0
	case "slop::printf_format":
		return idx.hasImportInGraph("fmt") || idx.hasImportInGraph("log")
	case "concurrency::reentrant_withlock_deadlock", "correctness::withlock_leak":
		return idx.hasImportInGraph(logosSyncPath)
	}
	return true
}

func cachedLocks(pass *Pass) *lockAudit {
	if pass == nil {
		return &lockAudit{}
	}
	if pass.locks != nil {
		return pass.locks
	}
	if c := pass.in.ensureCache(); c != nil {
		c.locksOnce.Do(func() {
			c.locks = computeLocks(pass.in)
		})
		pass.locks = c.locks
		return c.locks
	}
	c := computeLocks(pass.in)
	pass.locks = c
	return c
}

func computeLocks(in *Input) *lockAudit {
	dirs := scanDirectives(in)
	if in == nil {
		return &lockAudit{dirs: dirs}
	}
	if len(dirs.Guards) == 0 && len(dirs.Atomics) == 0 && len(dirs.Contracts) == 0 && !in.index().hasImportedLockFacts {
		c := &lockAudit{in: in, dirs: dirs}
		for _, r := range dirs.Misplaced {
			switch r.Rule {
			case guardedByRule:
				c.unguarded = append(c.unguarded, diagOf(r))
			case atomicRule:
				c.nonatomic = append(c.nonatomic, diagOf(r))
			case lockRequireRule:
				c.unmet = append(c.unmet, diagOf(r))
			}
		}
		return c
	}
	scratch := &Pass{
		Pkg:    in.Pkg,
		Info:   in.Info,
		Files:  in.Files,
		Kind:   in.Kind,
		Policy: in.Policy,
		in:     in,
	}
	return analyzeLocks(scratch)
}

func (in *Input) resetCache() {
	if in == nil {
		return
	}
	in.cache.Store(&inputCache{})
}

func (in *Input) index() *packageIndex {
	if c := in.ensureCache(); c != nil {
		c.idxOnce.Do(func() {
			c.idx = buildPackageIndex(in)
		})
		return c.idx
	}
	return &packageIndex{unknownGraph: true, hasImportedLockFacts: true}
}

func (p *Pass) index() *packageIndex {
	if p == nil {
		return &packageIndex{unknownGraph: true, hasImportedLockFacts: true}
	}
	return p.in.index()
}
