// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gotestchecker

// This file declares back doors for tests.

import (
	"go/analysis"
	"go/types"
)

// Analyzers returns the valid analyzers reachable from vars, in the
// canonical order that identifies them in the protocol.
func Analyzers(vars []Var) []*analysis.Analyzer {
	return newGraph(vars).analyzers
}

// A FactSet is the set of facts visible to the analysis of a package.
type FactSet = factSet

// DecodeFacts returns the set of facts for package pkg, decoding the
// encoded facts (of the specified types) of its direct imports, keyed
// by package path. See newFactSet.
func DecodeFacts(pkg *types.Package, imports map[string]*types.Package, factTypes []analysis.Fact, encodings map[string][]byte) (*FactSet, error) {
	return newFactSet(pkg, factTypes, imports, encodings)
}
