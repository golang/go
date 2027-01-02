// Copyright 2027 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package b

var x = [2]int{1, 1}

func set(p *[2]int) int {
	p[1] = 2
	return 0
}

var _ = set(&x)
var Y = x
