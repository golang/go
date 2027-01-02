// Copyright 2027 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package c

var x = 1

func set() int {
	for x = range 3 {
	}
	return 0
}

var _ = set()
var Y = x
