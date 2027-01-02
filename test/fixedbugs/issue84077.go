// run

//go:build goexperiment.simdstable

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// The SIMD dispatchers for distinct init functions must call their own clones.

package main

import "simd"

var order int32

func init() {
	order = simd.BroadcastInt32s(1).ReduceMax()
}

func init() {
	order = order*10 + simd.BroadcastInt32s(2).ReduceMax()
}

func main() {
	if order != 12 {
		panic(order)
	}
}
