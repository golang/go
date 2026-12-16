// asmcheck

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package codegen

import "runtime/cgo"

type nih struct {
	_ cgo.Incomplete
}

// The data pointer of a slice of a not-in-heap type is not a GC pointer,
// so converting one to an interface must not use convTslice.
func ConvNotInHeapSlice(s []nih) any {
	// amd64:-`CALL runtime\.convTslice` `CALL runtime\.convTnoptr`
	return s
}

func ConvSlice(s []byte) any {
	// amd64:`CALL runtime\.convTslice`
	return s
}
