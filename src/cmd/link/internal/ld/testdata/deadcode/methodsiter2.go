// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// This test uses reflect.Value.Methods, whose methods can be called.

package main

import "reflect"

type T int

func (T) M() {}

func main() {
	for _, f := range reflect.ValueOf(T(1)).Methods() {
		f.Call(nil)
	}
}
