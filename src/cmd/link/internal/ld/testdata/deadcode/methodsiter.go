// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// This test uses reflect.Type.Methods, whose methods can be called.

package main

import "reflect"

type T int

func (T) M() {}

func main() {
	for m := range reflect.TypeOf(T(1)).Methods() {
		m.Func.Call([]reflect.Value{reflect.ValueOf(T(1))})
	}
}
