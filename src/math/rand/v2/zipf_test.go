// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package rand_test

import (
	"math"
	. "math/rand/v2"
	"testing"
)

func TestNewZipf(t *testing.T) {
	// invalid arguments
	for _, test := range []struct{ s, v float64 }{
		{math.NaN(), 1},
		{math.Inf(1), 1},
		{math.Inf(-1), 1},
		{2, math.NaN()},
		{2, math.Inf(1)},
		{2, math.Inf(-1)},
		{math.NaN(), math.NaN()},
		{math.Inf(1), math.Inf(1)},
		{1, 1},
		{0, 1},
		{2, math.Nextafter(1, 0)},
		{2, 0},
	} {
		r := New(NewPCG(1, 2))
		if z := NewZipf(r, test.s, test.v, 10); z != nil {
			t.Errorf("NewZipf(r, %v, %v, 10) != nil", test.s, test.v)
		}
	}

	// valid arguments
	for _, test := range []struct{ s, v float64 }{
		{math.Nextafter(1, 2), 1},
		{2, 1},
		{2, 2},
	} {
		r := New(NewPCG(1, 2))
		if z := NewZipf(r, test.s, test.v, 10); z == nil {
			t.Errorf("NewZipf(r, %v, %v, 10) == nil", test.s, test.v)
		}
	}
}
