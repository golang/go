// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ppc64latelower

import (
	"testing"

	"cmd/compile/internal/ssa"
)

func TestMergePPC64RLDICLandSRDconst(t *testing.T) {
	for _, test := range []struct {
		mask       uint64
		shift      int64
		wantRotate int64
		wantMask   uint64
	}{
		// (x >> 4) & 0x0000FFFFFFFFFFFF
		{0x0000FFFFFFFFFFFF, 4, 60, 0x0000FFFFFFFFFFFF},
		// (x >> 28) & 0x00000007FFFFFFFF
		{0x00000007FFFFFFFF, 28, 36, 0x00000007FFFFFFFF},
		// (x >> 40) & 0xFFFFFFFFFF: the shift narrows the mask.
		{0xFFFFFFFFFF, 40, 24, 0xFFFFFF},
		// (x >> 0) & 0xFFFFFFFFFF: no rotate (issue 84141).
		{0xFFFFFFFFFF, 0, 0, 0xFFFFFFFFFF},
	} {
		encoded := ssa.EncodePPC64RotateMask(0, int64(test.mask), 64)
		got := mergePPC64RLDICLandSRDconst(encoded, test.shift)
		r, _, _, mask := ssa.DecodePPC64RotateMask(got)
		if r != test.wantRotate || mask != test.wantMask {
			t.Errorf("mergePPC64RLDICLandSRDconst(mask %#x, shift %d) = rotate %d, mask %#x; want rotate %d, mask %#x",
				test.mask, test.shift, r, mask, test.wantRotate, test.wantMask)
		}
	}
}
