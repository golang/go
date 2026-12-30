// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package scan

// FilterNilARM64 packs the non-nil values of bufp[0:n] at the front of bufp,
// returning the packed length. It is implemented in assembly.
//
//go:noescape
func FilterNilARM64(bufp *uintptr, n int32) int32
