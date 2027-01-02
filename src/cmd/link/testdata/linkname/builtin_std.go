// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Using linknamestd to reference a builtin symbol (such as
// runtime.printstring) from outside std is not allowed.

package main

import _ "unsafe"

func main() {
	printstring("")
}

//go:linknamestd printstring runtime.printstring
func printstring(string)
