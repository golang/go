// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"internal/logosfile"

	"cmd/compile/logosparse"
)

func findLogosFuncs(name string) ([]*FuncExtent, bool, error) {
	if !logosfile.Is(name) {
		return nil, false, nil
	}
	raw, err := logosparse.FindCoverFuncs(name)
	if err != nil {
		return nil, true, err
	}
	funcs := make([]*FuncExtent, len(raw))
	for i, fn := range raw {
		funcs[i] = &FuncExtent{
			name:      fn.Name,
			startLine: fn.StartLine,
			startCol:  fn.StartCol,
			endLine:   fn.EndLine,
			endCol:    fn.EndCol,
		}
	}
	return funcs, true, nil
}
