// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !arm64

package subtle

import (
	_ "unsafe"
)

//go:linkname withDataIndependentTiming WithDataIndependentTiming
func withDataIndependentTiming(f func()) {
	f()
}
