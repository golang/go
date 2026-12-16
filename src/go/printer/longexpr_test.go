// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// This file implements a benchmark for long expression printing:
// go test -bench BenchmarkLongExprs

package printer

import (
	"bytes"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"strings"
	"testing"
)

func BenchmarkLongExprs(b *testing.B) {
	for _, n := range []int{1, 5, 10, 100, 1000} {
		src := exprSource(n)
		fset, f := mustParse(src)

		// self-test before benchmarking
		if got := string(mustPrint(fset, f)); got != src {
			b.Fatalf("n = %d:\n\tgot : %s\n\twant: %s", n, got, src)
		}

		b.Run(fmt.Sprintf("%d", n), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				mustPrint(fset, f)
			}
		})
	}
}

var segments = [...]string{
	".b",
	".b()",
	".\n\tb(c)",
	"[0]",
	"[i, j]",
	"[1:2]",
	".(T)",
	".b( /* c */ x).\n\t// d\n\te[0]",
}

func exprSource(n int) string {
	var buf strings.Builder
	buf.WriteString("package p\n\nvar _ = x")
	for i := range n {
		buf.WriteString(segments[i%len(segments)])
	}
	buf.WriteByte('\n')
	return buf.String()
}

func mustParse(src string) (*token.FileSet, *ast.File) {
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "", src, parser.ParseComments|parser.AllErrors|parser.SkipObjectResolution)
	if err != nil {
		panic(err)
	}
	return fset, f
}

func mustPrint(fset *token.FileSet, f *ast.File) []byte {
	var buf bytes.Buffer
	if err := Fprint(&buf, fset, f); err != nil {
		panic(err)
	}
	return buf.Bytes()
}
