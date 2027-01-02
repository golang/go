// compile

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// The shift-composition rules used to give the combined count the type
// of the shifted value, so prove saw an 8-bit constant 128 and crashed
// computing its limits.

package p

func f(p *int8) *int8 {
	return new((*p) >> 64 >> 64)
}
