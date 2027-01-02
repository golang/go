// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package testwasm

import (
	"flag"
	"internal/buildcfg"
	"testing"
)

// target is set by cmd/dist when it runs this package on the host for a
// js or wasip1 builder. targetGOOSes uses it to limit tests to that GOOS
// and skip targets other than js/wasm and wasip1/wasm.
var target = flag.String("target", "", "if set, the GOOS/GOARCH of the builder these tests run for")

// targetGOOSes returns the GOOSes to link test modules for, or skips t
// if -target is unsupported.
func targetGOOSes(t *testing.T) []string {
	switch *target {
	case "":
		if testing.Short() {
			return []string{"wasip1"}
		}
		return []string{"js", "wasip1"}
	case "js/wasm":
		return []string{"js"}
	case "wasip1/wasm":
		return []string{"wasip1"}
	}
	t.Skipf("no Wasm module tests for -target=%s", *target)
	return nil
}

// requireGOWASMStackSwitch skips t unless GOWASM=stackswitch is set.
func requireGOWASMStackSwitch(t *testing.T) {
	t.Helper()
	if !buildcfg.GOWASM.StackSwitch {
		t.Skip("GOWASM=stackswitch not set")
	}
}
