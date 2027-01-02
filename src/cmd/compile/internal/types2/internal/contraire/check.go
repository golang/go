// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build darwin || linux

package contraire

import (
	"cmd/compile/internal/syntax"
	"cmd/compile/internal/types2"
	"cmd/compile/internal/types2/internal/validate"
	"strings"
)

// check parses, type-checks, and validates src.
func check(src string) (out tcOutcome, invIDs []string) {
	defer func() {
		if r := recover(); r != nil {
			// If we panic, invIDs is always empty.
			out = panik
		}
	}()

	f, err := syntax.Parse(syntax.NewFileBase("p.go"), strings.NewReader(src), nil, nil, 0)
	if err != nil {
		return parseErr, nil
	}
	info := types2.Info{
		Types:     make(map[syntax.Expr]types2.TypeAndValue),
		Defs:      make(map[*syntax.Name]types2.Object),
		Uses:      make(map[*syntax.Name]types2.Object),
		Implicits: make(map[syntax.Node]types2.Object),
		Scopes:    make(map[syntax.Node]*types2.Scope),
	}
	conf := types2.Config{
		Error:    func(error) {},
		Importer: importerSingleton,
	}
	pkg, err := conf.Check("p", []*syntax.File{f}, &info)
	for _, v := range validate.CheckInvariants(pkg, &info, err != nil) {
		invIDs = append(invIDs, v.ID)
	}
	if err != nil {
		return typeErr, invIDs
	}
	return success, invIDs
}

var importerSingleton = &importer{}

type importer struct{}

func (importer) Import(path string) (*types2.Package, error) {
	return types2.Unsafe, nil
}
