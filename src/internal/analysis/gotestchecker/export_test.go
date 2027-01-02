// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gotestchecker

// This file declares back doors for tests.

import (
	"go/analysis"
	"go/types"
	"reflect"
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

// Decoded reports whether the set holds a fact about obj of the same
// type as fact, and whether that fact has been decoded.
func (s *FactSet) Decoded(obj types.Object, fact analysis.Fact) (present, decoded bool) {
	v := s.m[factKey{pkg: obj.Pkg(), obj: obj, t: reflect.TypeOf(fact)}]
	return v != nil, v != nil && v.fact != nil
}
