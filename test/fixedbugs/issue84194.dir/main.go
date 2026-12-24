// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import "./a"

func main() {
	// Hashing an interface holding a defined channel type from
	// another package must not panic with "hash of unhashable type".
	m := map[any]int{}
	m[make(a.C)] = 1
	if len(m) != 1 {
		panic("wrong map length")
	}
}
