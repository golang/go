// runoutput

//go:build wasm

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Generate and run a program with deeply nested control flow: a long
// else-if chain and a long conditionless switch with fallthrough. Under
// GOWASM=stackswitch, the "wasm structure" pass nests one level per
// else-if arm and two per fallthrough case, so this checks that the
// Wasm engines accept the depth.

package main

import (
	"fmt"
	"strings"
)

// n is the number of arms. It is far deeper than anything in the standard
// library, while keeping the dispatch-loop build (one PC per block) under
// the Go Wasm port's limit of 65536 PCs per function.
const n = 10000

func main() {
	var b strings.Builder
	b.WriteString("package main\n\n")

	b.WriteString("//go:noinline\nfunc elseIf(x int) int {\n\tr := -1\n\t")
	for i := range n {
		fmt.Fprintf(&b, "if x == %d {\n\t\tr = %d\n\t} else ", i, 3*i+1)
	}
	b.WriteString("{\n\t\tr = -2\n\t}\n\treturn r\n}\n\n")

	b.WriteString("//go:noinline\nfunc fallthroughSwitch(x int) int {\n\tr := 0\n\tswitch {\n")
	for i := range n {
		fmt.Fprintf(&b, "\tcase x < %d:\n\t\tr = r*3 + %d\n\t\tfallthrough\n", i, i)
	}
	b.WriteString("\tdefault:\n\t\tr++\n\t}\n\treturn r\n}\n\n")

	b.WriteString("func main() {\n")
	for _, x := range []int{0, 1, n / 2, n - 1, n, -1} {
		fmt.Fprintf(&b, "\tif got, want := elseIf(%d), %d; got != want {\n", x, wantElseIf(x))
		fmt.Fprintf(&b, "\t\tpanic(\"elseIf(%d) = \" + itoa(got) + \", want \" + itoa(want))\n\t}\n", x)
		fmt.Fprintf(&b, "\tif got, want := fallthroughSwitch(%d), %d; got != want {\n", x, wantSwitch(x))
		fmt.Fprintf(&b, "\t\tpanic(\"fallthroughSwitch(%d) = \" + itoa(got) + \", want \" + itoa(want))\n\t}\n", x)
	}
	b.WriteString("}\n\n")
	b.WriteString(`func itoa(v int) string {
	if v < 0 {
		return "-" + itoa(-v)
	}
	if v < 10 {
		return string(rune('0' + v))
	}
	return itoa(v/10) + itoa(v%10)
}
`)
	fmt.Print(b.String())
}

func wantElseIf(x int) int {
	if x >= 0 && x < n {
		return 3*x + 1
	}
	return -2
}

func wantSwitch(x int) int {
	r := 0
	for i := range n {
		if x < i {
			// The first true case falls through every later case.
			for j := i; j < n; j++ {
				r = r*3 + j
			}
			break
		}
	}
	return r + 1
}
