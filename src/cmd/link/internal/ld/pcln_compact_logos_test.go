// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ld

import (
	"bytes"
	"compress/gzip"
	"internal/testenv"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestLogosCompactFuncAndFileName(t *testing.T) {
	funcCases := []struct {
		name, mode, want string
	}{
		{"runtime.gopanic", "strip", "runtime.gopanic"},
		{"runtime.goexit.abi0", "strip", "runtime.goexit.abi0"},
		{"internal/runtime/atomic.Load64", "strip", "internal/runtime/atomic.Load64"},
		{"reflect.makeFuncStub", "strip", "reflect.makeFuncStub"},
		{"reflect.methodValueCall", "strip", "reflect.methodValueCall"},
		{"reflect.ValueOf", "strip", "reflect.ValueOf"},
		{"reflect.TypeFor[int]", "strip", "reflect.TypeFor[int]"},
		{"github.com/org/repo/internal/sub.Handle", "strip", "_._"},
		{"_rt0_amd64_linux", "strip", ""},
		{"github.com/org/repo/internal/sub.Handle", "short", "sub.Handle"},
		{"github.com/org/repo/internal/sub.(*Server).Serve", "short", "sub.(*Server).Serve"},
		{"github.com/org/repo/internal/sub.Map[github.com/org/repo/a.K]", "short", "sub.Map[github.com/org/repo/a.K]"},
		{"reflect.ValueOf", "short", "reflect.ValueOf"},
		{"runtime.gopanic", "short", "runtime.gopanic"},
		{"example.com/runtime.Bounds", "short", "example.com/runtime.Bounds"},
		{"example.com/runtime.(*Box).At", "short", "example.com/runtime.(*Box).At"},
		{"example.com/runtime.Gen[int]", "short", "example.com/runtime.Gen[int]"},
		{"example.com/reflect.Helper", "short", "example.com/reflect.Helper"},
		{"example.com/reflect.makeFuncStub", "short", "example.com/reflect.makeFuncStub"},
		{"example.com/runtime.Bounds", "strip", "_._"},
		{"github.com/org/repo/internal/sub.Handle", "full", "github.com/org/repo/internal/sub.Handle"},
	}
	for _, tc := range funcCases {
		if got := logosCompactFuncName(tc.name, tc.mode); got != tc.want {
			t.Errorf("logosCompactFuncName(%q, %q) = %q, want %q", tc.name, tc.mode, got, tc.want)
		}
	}

	fileCases := []struct {
		file, mode, want string
	}{
		{"/workspace/github.com/org/repo/internal/sub/handler.go", "full", "/workspace/github.com/org/repo/internal/sub/handler.go"},
		{"/workspace/github.com/org/repo/internal/sub/handler.go", "short", "handler.go"},
		{`C:\repo\internal\sub\handler.go`, "short", "handler.go"},
		{"/workspace/github.com/org/repo/internal/sub/handler.go", "strip", "?"},
	}
	for _, tc := range fileCases {
		if got := logosCompactFileName(tc.file, tc.mode); got != tc.want {
			t.Errorf("logosCompactFileName(%q, %q) = %q, want %q", tc.file, tc.mode, got, tc.want)
		}
	}
}

func TestLogosPclntabModesEndToEndAndCapabilitiesGrouping(t *testing.T) {
	testenv.MustHaveGoBuild(t)
	logosBin := filepath.Join(filepath.Dir(testenv.GoToolPath(t)), "logos")
	if _, err := os.Stat(logosBin); err != nil {
		t.Skipf("logos binary not present: %v", err)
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

	mustWrite("dep/go.mod", "module example.com/noisydep\n\ngo 1.27\n")
	mustWrite("dep/dep.go", `package noisydep

import (
	"encoding/json"
	"fmt"
	"reflect"
)

type Payload struct {
	ID   int    `+"`json:\"id\"`"+`
	Name string `+"`json:\"name\"`"+`
}

//go:noinline
func FormatAndReflect(v any) string {
	rv := reflect.ValueOf(v)
	rt := reflect.TypeOf(v)
	b, _ := json.Marshal(v)
	return fmt.Sprintf("%s:%v:%d:%s", rt.String(), rv.Kind(), rv.NumField(), string(b))
}
`)

	mustWrite("app/go.mod", "module example.com/app\n\ngo 1.27\n\nrequire example.com/noisydep v0.0.0\n\nreplace example.com/noisydep => ../dep\n")
	mustWrite("app/logos.toml", `[capabilities]
transitive_reflect = "warn"
`)
	mustWrite("dep/runtime/guard.go", `package runtime

//go:noinline
func RecoverBounds(xs []int, idx int) (recovered bool) {
	defer func() {
		if recover() != nil {
			recovered = true
		}
	}()
	_ = xs[idx]
	return false
}
`)
	mustWrite("app/main.lgo", `package main

import (
	"reflect"
	stdruntime "runtime"

	userRT "example.com/noisydep/runtime"
	"example.com/noisydep"
)

//go:noinline
func callerDepthCheck() int {
	var pcs [8]uintptr
	n := stdruntime.Callers(1, pcs[:])
	frames := stdruntime.CallersFrames(pcs[:n])
	fr, _ := frames.Next()
	println("user-frame:", fr.Function)
	return n
}

//go:noinline
func recoverCheck() (out string) {
	defer func() {
		if r := recover(); r != nil {
			out = r.(string)
		}
	}()
	fn := reflect.MakeFunc(reflect.TypeOf(func(int) int { return 0 }), func(args []reflect.Value) []reflect.Value {
		if args[0].Int() == 7 {
			panic("recovered-ok")
		}
		return args
	}).Interface().(func(int) int)
	_ = fn(7)
	return "missed"
}

func main() {
	s := noisydep.FormatAndReflect(noisydep.Payload{ID: 42, Name: "ok"})
	r := recoverCheck()
	depth := callerDepthCheck()
	if !userRT.RecoverBounds([]int{1}, 5) {
		panic("expected user runtime pkg bounds panic to recover")
	}
	if r != "recovered-ok" || len(s) == 0 || depth < 2 {
		panic("bad result: " + r)
	}
	println(r, len(s), depth)
}
`)

	appDir := filepath.Join(dir, "app")
	buildOne := func(goos, goarch, outName, ldflags string) (int, int, string) {
		t.Helper()
		outPath := filepath.Join(dir, outName)
		args := []string{"build", "-O=s", "-o", outPath}
		if ldflags != "" {
			args = append(args, "-ldflags="+ldflags)
		}
		args = append(args, ".")
		cmd := exec.Command(logosBin, args...)
		cmd.Dir = appDir
		cmd.Env = append(os.Environ(), "GOOS="+goos, "GOARCH="+goarch)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("logos build (%s/%s %s) failed: %v\n%s", goos, goarch, ldflags, err, out)
		}
		raw, err := os.ReadFile(outPath)
		if err != nil {
			t.Fatal(err)
		}
		var gzBuf bytes.Buffer
		zw, _ := gzip.NewWriterLevel(&gzBuf, gzip.BestCompression)
		_, _ = zw.Write(raw)
		_ = zw.Close()
		return len(raw), gzBuf.Len(), string(out)
	}

	fullRaw, fullGz, groupedStderr := buildOne("", "", "app_full", "-s -w")
	shortRaw, shortGz, _ := buildOne("", "", "app_short", "-s -w -logos.pclntab=short")
	stripRaw, stripGz, verboseStderr := buildOne("", "", "app_strip", "-s -w -logos.pclntab=strip -logos.cap-verbose")

	t.Logf("native stripped sizes: full=%d (gz=%d), short=%d (gz=%d), strip=%d (gz=%d)",
		fullRaw, fullGz, shortRaw, shortGz, stripRaw, stripGz)
	t.Logf("capability warning stderr bytes: grouped=%d vs verbose=%d", len(groupedStderr), len(verboseStderr))

	if !(stripRaw < shortRaw && shortRaw < fullRaw) {
		t.Fatalf("expected strip (%d) < short (%d) < full (%d)", stripRaw, shortRaw, fullRaw)
	}
	if strings.Count(groupedStderr, "WARNING [capabilities::unauthorized_reflect]") != 1 {
		t.Fatalf("expected grouped stderr to emit 1 primary WARNING for noisydep, got:\n%s", groupedStderr)
	}
	if !strings.Contains(groupedStderr, "additional unauthorized_reflect sink(s)") {
		t.Fatalf("expected grouped stderr to summarize extra sinks, got:\n%s", groupedStderr)
	}
	if strings.Count(verboseStderr, "WARNING [capabilities::unauthorized_reflect]") <= 1 {
		t.Fatalf("expected -logos.cap-verbose to emit multiple sink warnings, got:\n%s", verboseStderr)
	}

	// Execute both short and strip binaries to verify panic/recover, runtime.Callers, and reflect.MakeFunc stack scanning.
	for _, bin := range []string{"app_short", "app_strip"} {
		out, err := exec.Command(filepath.Join(dir, bin)).CombinedOutput()
		if err != nil || !strings.Contains(string(out), "recovered-ok") {
			t.Fatalf("%s execution failed: %v\n%s", bin, err, out)
		}
		if bin == "app_strip" && !bytes.Contains(out, []byte("user-frame: _._\n")) {
			t.Fatalf("stripped user frame missing:\n%s", out)
		}
		if bin == "app_short" && !bytes.Contains(out, []byte("user-frame: main.callerDepthCheck\n")) {
			t.Fatalf("short user frame missing:\n%s", out)
		}
	}

	// Verify js/wasm pclntab compaction and configurable segment overhead / packing flags.
	wasmFullRaw, wasmFullGz, _ := buildOne("js", "wasm", "app_full.wasm", "-s -w")
	wasmStripRaw, wasmStripGz, _ := buildOne("js", "wasm", "app_strip.wasm", "-s -w -logos.pclntab=strip")
	wasmSeg32Raw, wasmSeg32Gz, _ := buildOne("js", "wasm", "app_seg32.wasm", "-s -w -logos.pclntab=strip -logos.wasm-seg-overhead=32")
	wasmUnpackedRaw, wasmUnpackedGz, _ := buildOne("js", "wasm", "app_unpacked.wasm", "-s -w -logos.pclntab=strip -logos.wasm-seg-overhead=32 -logos.wasm-pack-data=false")
	t.Logf("js/wasm sizes: full=%d (gz=%d), strip=%d (gz=%d), strip+seg32=%d (gz=%d), strip+seg32+nopack=%d (gz=%d)",
		wasmFullRaw, wasmFullGz, wasmStripRaw, wasmStripGz, wasmSeg32Raw, wasmSeg32Gz, wasmUnpackedRaw, wasmUnpackedGz)
	if wasmStripRaw >= wasmFullRaw {
		t.Fatalf("expected wasm strip (%d) < wasm full (%d)", wasmStripRaw, wasmFullRaw)
	}
}
