// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"fmt"

	"example.com/at15dep"
)

func main() {
	fmt.Println("dep", dep.DerefNil(nil))
}
