// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package p

import "unsafe"

type _ A // force type-checking of A first; order is relevant
type A /* ERROR "invalid recursive type A" */ = [unsafe /* ERROR "must be constant" */ .Sizeof(T{})]int
type T [1]A

// same as above, but through a chain of aliases
type _ A2
type A1 /* ERROR "invalid recursive type A1" */ = A2
type A2 = [unsafe /* ERROR "must be constant" */ .Sizeof(U{})]int
type U [1]A1
