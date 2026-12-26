// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package testlogos

import (
	"internal/goexperiment"
	"internal/testenv"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestCgoOptLogosCombined exercises M20-S2..M20-S5 together in a mixed .lgo
// package (a Go-syntax cgo bridge file + a late contract file + a native .lgo
// caller passing a direct typed field address on a pointer-bearing struct for
// S5 and a saved unsafe.Pointer to a pointer-bearing heap struct for S4) under
// both GOEXPERIMENT=nologoscgoopt and GOEXPERIMENT=logoscgoopt while preserving
// parent experiments (such as cgocheck2) and instrumentation (-race/-asan/-msan).
func TestCgoOptLogosCombined(t *testing.T) {
	testenv.MustHaveGoBuild(t)
	testenv.MustHaveCGO(t)
	testenv.MustHaveExec(t)

	if !goexperiment.LogosCgoOpt {
		// Verify default-off contract in standard builds unless explicitly enabled.
		t.Log("GOEXPERIMENT=logoscgoopt is disabled in parent test binary (default-off preserved)")
	}

	dir := t.TempDir()
	mustWrite := func(rel, content string) {
		t.Helper()
		full := filepath.Join(dir, rel)
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	mustWrite("go.mod", "module example.com/m20combined\n\ngo 1.27\n")
	mustWrite("logos.toml", "[build]\ncgo = \"restricted\"\ncgo_allowlist = [\"example.com/m20combined\"]\n")
	mustWrite("a_bridge.lgo", `package main

/*
#include <stdint.h>

typedef struct {
	int64_t a;
	int64_t b;
	const void *note;
} pair_t;

static int64_t sum_pair(const void *field_ptr, const void *obj_ptr) {
	const int64_t *fp = (const int64_t *)field_ptr;
	const pair_t *op = (const pair_t *)obj_ptr;
	return *fp + op->a + op->b;
}
*/
import "C"
import "unsafe"

type Pair struct {
	A    int64
	B    int64
	Note *byte
}

func bridgeSum(h *Holder, rawPair unsafe.Pointer) int64 {
	// Direct unsafe.Pointer(&h.Scalar) at C call site exercises M20-S5 while h.Note
	// holds an unpinned Go heap pointer; saved rawPair exercises M20-S4 unknown-pointer
	// span lookup on a pointer-bearing heap struct; non-void return exercises M20-S2.
	return int64(C.sum_pair(unsafe.Pointer(&h.Scalar), rawPair))
}
`)
	// Late contract input (M20-S3): supplies nocallback for sum_pair after a_bridge.lgo.
	mustWrite("z_contracts.lgo", `package main

/*
#cgo nocallback sum_pair
*/
import "C"
`)
	mustWrite("main.lgo", `package main

import (
	"fmt"
	"runtime"
	"strings"
	"unsafe"
)

type Holder struct {
	Scalar int64 = 12
	Note   *byte
}

func mustRejectUnpinned(h *Holder, rawPair unsafe.Pointer) {
	defer func() {
		r := recover()
		if r == nil || !strings.Contains(fmt.Sprint(r), "unpinned Go") {
			panic(fmt.Sprintf("expected unpinned Go pointer rejection, got %v", r))
		}
	}()
	_ = bridgeSum(h, rawPair)
}

func compute(extra int64?) int64 {
	h := &Holder{Note: new(byte)}
	p := &Pair{A: 10, B: 20, Note: new(byte)}
	rawPair := unsafe.Pointer(p)
	mustRejectUnpinned(h, rawPair)

	var pin runtime.Pinner
	pin.Pin(p.Note)
	defer pin.Unpin()
	sum := bridgeSum(h, rawPair) + (extra ?? 0)
	runtime.KeepAlive(h)
	runtime.KeepAlive(p)
	return sum
}

func main() {
	var bonus int64? = 5
	fmt.Println(compute(bonus))
}
`)

	logosTool := filepath.Join(testenv.GOROOT(t), "bin", "logos")
	for _, exp := range []string{"nologoscgoopt", "logoscgoopt"} {
		t.Run(exp, func(t *testing.T) {
			flags := cgoTestToolFlags(t, false)
			baseExp := os.Getenv("GOEXPERIMENT")
			combinedExp := exp
			if baseExp != "" {
				combinedExp = baseExp + "," + exp
			}
			t.Setenv("GOEXPERIMENT", combinedExp)
			t.Setenv("GODEBUG", os.Getenv("GODEBUG")+",cgocheck=1")

			args := append([]string{"run", "-p=1", "-buildvcs=false"}, flags...)
			args = append(args, ".")
			cmd := testenv.Command(t, logosTool, args...)
			cmd.Dir = dir
			cmd.Env = append(os.Environ(), "GOPROXY=off", "GOSUMDB=off", "GOTOOLCHAIN=local", "CGO_ENABLED=1")
			out, err := cmd.CombinedOutput()
			if err != nil {
				t.Fatalf("logos run (%s) failed: %v\n%s", combinedExp, err, out)
			}
			if got := strings.TrimSpace(string(out)); got != "47" {
				t.Fatalf("logos run (%s) = %q, want 47", combinedExp, got)
			}
		})
	}
}
