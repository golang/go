// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

//go:noinline
func faultAt(p *[1 << 28]byte) byte {
	return p[0xdeadbee] + p[0]
}

func main() {
	defer func() { recover() }()
	_ = faultAt(nil)
}
