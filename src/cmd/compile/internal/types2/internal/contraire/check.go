// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build darwin

package contraire

import (
	"cmd/compile/internal/syntax"
	"cmd/compile/internal/types2"
	"strings"
)

// check parses and type-checks src.
func check(src string) (out tcOutcome) {
	defer func() {
		if r := recover(); r != nil {
			out = panik
		}
	}()

	f, err := syntax.Parse(syntax.NewFileBase("p.go"), strings.NewReader(src), nil, nil, 0)
	if err != nil {
		return parseErr
	}
	conf := types2.Config{Error: func(error) {}}
	if _, err := conf.Check("p", []*syntax.File{f}, nil); err != nil {
		return typeErr
	}
	return success
}
