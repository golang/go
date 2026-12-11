// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package fuzz

import "testing"

func TestHasNewCoverageBits(t *testing.T) {
	check := func(base, snapshot []byte) {
		t.Helper()
		want := countNewCoverageBits(base, snapshot) != 0
		if got := hasNewCoverageBits(base, snapshot); got != want {
			t.Fatalf("base=%x snapshot=%x: got %t, want %t", base, snapshot, got, want)
		}
	}

	check(nil, nil)
	for mask := 0; mask < 256; mask++ {
		for hit := 0; hit < 256; hit++ {
			check([]byte{byte(mask)}, []byte{byte(hit)})
		}
	}

	for _, size := range []int{7, 8, 9, 63, 64, 65, 1025} {
		base := make([]byte, size)
		snapshot := make([]byte, size)
		for i := range snapshot {
			snapshot[i] = 1 << (i % 8)
			base[i] = snapshot[i] | 1
		}
		check(base, snapshot)
		for i := range snapshot {
			before := base[i]
			base[i] &^= snapshot[i]
			check(base, snapshot)
			base[i] = before
		}
	}
}
