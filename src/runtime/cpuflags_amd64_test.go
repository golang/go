// Copyright 2025 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package runtime_test

import (
	"strings"
	"testing"
)

func TestHasAVX(t *testing.T) {
	t.Parallel()
	// CheckAVX reports both the detected AVX feature and whether AVX
	// instructions actually work. Use the subprocess's feature flag rather
	// than this process's because GODEBUG (e.g., cpu.avx=off) may have
	// disabled AVX in this process, while runTestProg clears GODEBUG for
	// the subprocess.
	output := runTestProg(t, "testprog", "CheckAVX")
	var hasAVX bool
	switch {
	case strings.HasPrefix(output, "HasAVX: true\n"):
		hasAVX = true
	case strings.HasPrefix(output, "HasAVX: false\n"):
		hasAVX = false
	default:
		t.Fatalf("unexpected CheckAVX output:\n%s", output)
	}
	ok := strings.HasSuffix(output, "\nOK\n")
	if hasAVX != ok {
		t.Fatalf("X86.HasAVX: %v, CheckAVX got:\n%s", hasAVX, output)
	}
}
