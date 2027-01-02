// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Issue 84065: store-to-load forwarding from FMOVDstore into ADDload/SUBload on s390x
// must give the LGDR result an integer type, not the pointer result type.

package main

import (
	"math"
	"unsafe"
)

//go:noinline
func growStack(n int) int {
	var pad [256]byte
	if n == 0 {
		return int(pad[0])
	}
	return growStack(n-1) + int(pad[n&255])
}

//go:noinline
func growAndKeep(p unsafe.Pointer) unsafe.Pointer {
	growStack(64)
	return p
}

//go:noinline
func addPtrFloatBits(p unsafe.Pointer, x float64) (unsafe.Pointer, unsafe.Pointer) {
	r1 := unsafe.Add(p, math.Float64bits(x))
	q := growAndKeep(p)
	r2 := unsafe.Add(q, math.Float64bits(x))
	return r1, r2
}

//go:noinline
func subPtrFloatBits(p unsafe.Pointer, x float64) (unsafe.Pointer, unsafe.Pointer) {
	r1 := unsafe.Add(p, -int(math.Float64bits(x)))
	q := growAndKeep(p)
	r2 := unsafe.Add(q, -int(math.Float64bits(x)))
	return r1, r2
}

var sink1, sink2 unsafe.Pointer

func main() {
	done := make(chan struct{})
	go func() {
		var buf [16]byte
		sink1, sink2 = addPtrFloatBits(unsafe.Pointer(&buf[0]), math.Float64frombits(8))
		if *(*byte)(sink1) != 0 || *(*byte)(sink2) != 0 {
			panic("unexpected nonzero byte")
		}
		sink1, sink2 = subPtrFloatBits(unsafe.Pointer(&buf[8]), math.Float64frombits(8))
		if *(*byte)(sink1) != 0 || *(*byte)(sink2) != 0 {
			panic("unexpected nonzero byte")
		}
		close(done)
	}()
	<-done
}
