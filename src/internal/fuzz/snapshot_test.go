// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package fuzz

import (
	"bytes"
	"math/bits"
	"testing"
)

func TestSnapshotCoverageBytes(t *testing.T) {
	for _, length := range []int{0, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 257} {
		src := make([]byte, length)
		dst := make([]byte, length+2)
		dst[0], dst[len(dst)-1] = 0x23, 0x42
		for offset := range 256 {
			for i := range src {
				src[i] = byte(offset + 7*i)
			}
			snapshotCoverageBytes(dst[1:len(dst)-1], src)
			for i, b := range src {
				want := byte(0)
				if b != 0 {
					want = 1 << (bits.Len8(b) - 1)
				}
				if got := dst[i+1]; got != want {
					t.Fatalf("length %d, index %d, input %d: got %d, want %d", length, i, b, got, want)
				}
			}
			if dst[0] != 0x23 || dst[len(dst)-1] != 0x42 {
				t.Fatalf("length %d: snapshot write outside destination", length)
			}
			clear(src)
			snapshotCoverageBytes(dst[1:len(dst)-1], src)
			if !bytes.Equal(dst[1:len(dst)-1], src) {
				t.Fatalf("length %d: stale data after snapshot of zero counters", length)
			}
		}
	}
}
