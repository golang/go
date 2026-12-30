// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// This test uses MethodByName with the constant name "Methods". That
// keeps every method named Methods, those of reflect.Type and
// reflect.Value among them, but as nothing calls those, other methods
// must be eliminated.

package main

import "reflect"

type S struct{}

func (S) Methods() { println("S.Methods") }

type T int

func (T) M() {}

func main() {
	reflect.ValueOf(S{}).MethodByName("Methods").Call(nil)
	println(reflect.TypeOf(T(1)).String())
}
