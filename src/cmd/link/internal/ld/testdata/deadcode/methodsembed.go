// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// As methodsbyname, with a type that embeds reflect.Value: the wrapper
// of its Methods method calls nothing reflectively itself.

package main

import "reflect"

type S struct{}

func (S) Methods() { println("S.Methods") }

type T int

func (T) M() {}

type V struct{ reflect.Value }

var sink any

func main() {
	reflect.ValueOf(S{}).MethodByName("Methods").Call(nil)
	sink = V{reflect.ValueOf(T(1))}
}
