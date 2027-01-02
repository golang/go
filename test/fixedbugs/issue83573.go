// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"fmt"
	"io"
	"reflect"
	"unsafe"
)

type T struct{ x int }

func (*T) Read(p []byte) (int, error) { return 0, nil }

func main() {
	var rw io.ReadWriter // nil, of a different interface type
	nilRW := reflect.ValueOf(&rw).Elem()

	var r io.Reader = &T{}
	reflect.ValueOf(&r).Elem().Set(nilRW)
	got := *(*[2]uintptr)(unsafe.Pointer(&r))
	if got != ([2]uintptr{0, 0}) {
		fmt.Println("not zeroed", got)
	}
}
