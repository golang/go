// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package p

// The return statement must be on the same line as the call in b.go.
func String(s string) *string {
	return new(s)
}
