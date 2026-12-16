// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package p

const maxInt = int(^uint(0) >> 1)

var (
	_ = [...]int{maxInt - 2: 0, 1}
	_ = [...]int{maxInt - 1: 0}
	_ = [...]int{maxInt - 1: 0, 1 /* ERROR "array or slice too large" */}
	_ = [...]int{maxInt /* ERROR "array or slice too large" */ + 0: 0, 1, 2, 3} // only one size-related error

	_ = []int{maxInt - 2: 0, 1}
	_ = []int{maxInt - 1: 0}
	_ = []int{maxInt - 1: 0, 1 /* ERROR "array or slice too large" */}
	_ = []int{maxInt /* ERROR "array or slice too large" */ + 0: 0, 1, 2, 3}

	_ = []int{maxInt - 1: 0, 1 /* ERROR "array or slice too large" */, maxInt - 1: 0, 1} // only one size-related error
)
