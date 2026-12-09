// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package p

const maxInt = int(^uint(0) >> 1)

var (
	_ = []int{maxInt - 1: 0}
	_ = []int{maxInt /* ERROR "out of bounds" */ : 0}
	_ = []int{maxInt - 1: 0, 1 /* ERROR "out of bounds" */}
	_ = [...]int{maxInt /* ERROR "out of bounds" */ : 0}
	_ = [...]int{maxInt - 1: 0, 1 /* ERROR "out of bounds" */}
)
