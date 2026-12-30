// runoutput

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Check that runtime.Caller reports the position of a package-level
// initializer even if there are so many of them that the compiler splits
// the package's init function.

package main

import "fmt"

const prologue = `
package main

import (
	"fmt"
	"path/filepath"
	"runtime"
)

type pos struct {
	file string
	line int
}

func here() pos {
	_, file, line, _ := runtime.Caller(1)
	return pos{filepath.Base(file), line}
}

func check(name string, got pos, line int) {
	if want := (pos{"x.go", line}); got != want {
		fmt.Printf("%s: got %v, want %v\n", name, got, want)
	}
}
`

func main() {
	const n = 1001 // more than maxInitStatements in cmd/compile/internal/noder

	fmt.Print(prologue)
	for i := range n {
		fmt.Printf("\n//line x.go:%d\nvar v%d = here()\n", i+1, i)
	}
	fmt.Printf("\nfunc main() {\n")
	for _, i := range []int{0, 1, n - 2, n - 1} {
		fmt.Printf("\tcheck(\"v%d\", v%d, %d)\n", i, i, i+1)
	}
	fmt.Printf("}\n")
}
