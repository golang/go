// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package clean

import (
	"internal/logosfile"
	"testing"
)

func TestLogosMarkCleanTargets(t *testing.T) {
	for _, ext := range logosfile.Exts() {
		toRemove := map[string]bool{}
		logosMarkCleanTargets("helper"+ext, toRemove)
		logosMarkCleanTargets("widget_test"+ext, toRemove)
		logosMarkCleanTargets("plain.txt", toRemove)

		for _, want := range []string{
			"helper",
			"helper.exe",
			"widget.test",
			"widget.test.exe",
			"widget_test",
			"widget_test.exe",
		} {
			if !toRemove[want] {
				t.Errorf("ext %q: expected %q in toRemove, got %v", ext, want, toRemove)
			}
		}
		if toRemove["plain"] || toRemove["plain.txt"] {
			t.Errorf("ext %q: unexpected plain file target in %v", ext, toRemove)
		}
	}
}
