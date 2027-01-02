// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package syntax

import (
	"strings"
	"testing"
)

func TestEndPosSliceExpr(t *testing.T) {
	// In each test, EndPos of the slice expression is expected
	// to be the position immediately after the last non-nil
	// index, or after the base expression if there is none.
	for _, test := range []struct {
		src  string
		want string // source text up to the expected end position
	}{
		{"a[:]", "a"},
		{"a[i:]", "a[i"},
		{"a[:j]", "a[:j"},
		{"a[i:j]", "a[i:j"},
		{"a[:j:k]", "a[:j:k"},
		{"a[i:j:k]", "a[i:j:k"},
		{"a[i+1:j+k]", "a[i+1:j+k"},
	} {
		src := "package p; var _ = " + test.src
		f, err := Parse(nil, strings.NewReader(src), nil, nil, 0)
		if err != nil {
			t.Errorf("%s: %v", test.src, err)
			continue
		}
		x := f.DeclList[0].(*VarDecl).Values
		s, ok := x.(*SliceExpr)
		if !ok {
			t.Errorf("%s: got %T, want *SliceExpr", test.src, x)
			continue
		}
		want := uint(len("package p; var _ = ") + len(test.want) + 1)
		if got := EndPos(s).Col(); got != want {
			t.Errorf("%s: EndPos column = %d, want %d", test.src, got, want)
		}
	}
}
