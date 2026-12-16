// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package p

import "unsafe"

type A /* ERROR "invalid recursive type A" */ = T
type T /* ERROR "invalid recursive type" */ [1]A

var _ = unsafe.Sizeof(T{})
var _ = unsafe.Sizeof(A{})

// same as above, but through a chain of aliases
type A2 /* ERROR "invalid recursive type A2" */ = U
type A1 = A2
type U /* ERROR "invalid recursive type" */ [1]A1

var _ = unsafe.Sizeof(U{})
var _ = unsafe.Sizeof(A1{})
