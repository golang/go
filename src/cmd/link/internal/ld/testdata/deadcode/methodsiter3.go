// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// This test uses reflect.Type.Methods from generic code.

package main

import (
	"iter"
	"reflect"
)

type T int

func (T) M() {}

type methodser interface {
	Methods() iter.Seq[reflect.Method]
}

func call[X methodser](x X) {
	for m := range x.Methods() {
		m.Func.Call([]reflect.Value{reflect.ValueOf(T(1))})
	}
}

func main() {
	call(reflect.TypeOf(T(1)))
}
