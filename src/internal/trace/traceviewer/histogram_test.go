// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package traceviewer

import (
	"slices"
	"testing"
	"time"
)

func TestTimeHistogramMinBucket(t *testing.T) {
	for _, samples := range [][]time.Duration{
		{time.Nanosecond, time.Microsecond},
		{time.Microsecond, time.Nanosecond},
		{time.Microsecond, time.Millisecond},
	} {
		var h TimeHistogram
		for _, d := range samples {
			h.Add(d)
		}
		want := slices.IndexFunc(h.Buckets, func(n int) bool { return n > 0 })
		if h.MinBucket != want {
			t.Errorf("after adding %v: MinBucket = %d, want %d", samples, h.MinBucket, want)
		}
	}
}
