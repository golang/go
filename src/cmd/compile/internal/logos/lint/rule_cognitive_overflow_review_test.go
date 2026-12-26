// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package lint

import (
	"bytes"
	"testing"

	"cmd/compile/internal/syntax"
)

func TestMeasureWithSharedLineStartsAcrossFunctions(t *testing.T) {
	src := []byte("package p\nfunc a(x bool) int {\n\tif x && !x || x {\n\t\treturn 1\n\t}\n\treturn 0\n}\nfunc b(y bool) int {\n\tif (y && !y) || y {\n\t\treturn 2\n\t}\n\treturn 0\n}\n")
	f, err := syntax.Parse(syntax.NewFileBase("p.lgo"), bytes.NewReader(src), nil, nil, syntax.LogosMode)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	starts := cogLineStarts(src)
	var scores []int
	syntax.Inspect(f, func(n syntax.Node) bool {
		fn, ok := cogFunctionOf(n)
		if !ok {
			return true
		}
		g1 := fn.measure(src)
		g2 := fn.measureWithLineStarts(src, starts)
		if g1 != g2 {
			t.Fatalf("%s: measure=%+v, measureWithLineStarts=%+v", fn.name, g1, g2)
		}
		scores = append(scores, g2.score)
		return true
	})
	if len(scores) != 2 || scores[0] != 2 || scores[1] != 1 {
		t.Fatalf("unexpected scores: %v", scores)
	}
}
