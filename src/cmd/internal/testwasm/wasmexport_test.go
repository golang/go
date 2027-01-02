// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package testwasm

import (
	"bytes"
	"internal/testenv"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

const wasmExportSrc = `package main

import "runtime"

func main() {}

//go:noinline
func grow(n int) int {
	var buf [256]byte
	if n == 0 {
		return int(buf[0])
	}
	return grow(n-1) + int(buf[1])
}

//go:wasmexport add
func add(a int32, b int64) int64 {
	ch := make(chan int64)
	go func() { ch <- b }()
	runtime.GC()
	grow(1000)
	return int64(a) + <-ch
}

//go:wasmexport recov
func recov() (r int32) {
	defer func() {
		if recover() != nil {
			r = 42
		}
	}()
	panicky()
	return 7
}

//go:noinline
func panicky() { panic("panicky") }
`

// TestWasmExportStackSwitchWasmtime builds a wasip1 library with
// GOWASM=stackswitch and calls //go:wasmexport functions from wasmtime, if
// GOWASM=stackswitch is set and a version supporting stack switching is in
// $PATH. add switches goroutines, runs the GC, and grows its stack, which
// it can do only in a continuation (wasm_export_call). recov recovers a
// panic before returning to the export wrapper.
func TestWasmExportStackSwitchWasmtime(t *testing.T) {
	requireGOWASMStackSwitch(t)
	testenv.MustHaveGoBuild(t)
	if !slices.Contains(targetGOOSes(t), "wasip1") {
		t.Skip("wasip1 not among the targets")
	}
	wasmtime, err := exec.LookPath("wasmtime")
	if err != nil {
		t.Skip("wasmtime not found in $PATH")
	}
	help, _ := testenv.Command(t, wasmtime, "run", "-W", "help").CombinedOutput()
	for _, p := range []string{"stack-switching", "function-references", "gc"} {
		if !bytes.Contains(help, []byte(" "+p+"[=y|n]")) {
			t.Skipf("%s does not support -W %s", wasmtime, p)
		}
	}
	dir := t.TempDir()
	src := filepath.Join(dir, "main.go")
	if err := os.WriteFile(src, []byte(wasmExportSrc), 0o666); err != nil {
		t.Fatal(err)
	}
	lib := filepath.Join(dir, "lib.wasm")
	cmd := testenv.Command(t, testenv.GoToolPath(t), "build", "-buildmode=c-shared", "-o", lib, src)
	cmd.Env = append(os.Environ(), "GOOS=wasip1", "GOARCH=wasm", "GOWASM=stackswitch")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("go build: %v\n%s", err, out)
	}
	for _, tc := range []struct {
		args []string
		want string
	}{
		{[]string{"add", "1", "2"}, "3"},
		{[]string{"recov"}, "42"},
	} {
		args := []string{"run",
			"-W", "max-wasm-stack=8388608",
			"-W", "stack-switching=y,function-references=y,gc=y",
			"--invoke", tc.args[0], lib}
		cmd = testenv.Command(t, wasmtime, append(args, tc.args[1:]...)...)
		var stderr bytes.Buffer
		cmd.Stderr = &stderr
		out, err := cmd.Output()
		if err != nil {
			t.Fatalf("wasmtime: %v\nstdout: %s\nstderr: %s", err, out, stderr.Bytes())
		}
		if got := strings.TrimSpace(string(out)); got != tc.want {
			t.Errorf("%v = %q, want %s\nstderr: %s", tc.args, got, tc.want, stderr.Bytes())
		}
	}
}

// wasmExportOrderSrc makes two //go:wasmexport calls that return out of
// order. Goroutines g1 and g2 both start in worker, so they call the host
// import, and the host calls testExport, at the same offset below their
// g.stack.hi. g1's call (#1) blocks until g2's call (#2), nested on the
// host's stack, releases it and blocks forever, so g1 returns from #1 while
// #2 is active, which is fatal. _gotest.callExport is provided by
// wasm_exec.js: it calls testExport0, then testExport.
const wasmExportOrderSrc = `package main

//go:wasmimport _gotest callExport
func callExport(a int32, b int64) int64

//go:wasmexport testExport0
func testExport0() {}

var started, release = make(chan bool), make(chan bool)

//go:wasmexport testExport
func testExport(a int32, b int64) int64 {
	if a == 1 {
		started <- true
		<-release
	} else {
		release <- true
		select {}
	}
	return b
}

//go:noinline
func worker(a int32) {
	println("returned", callExport(a, 0))
}

func main() {
	go worker(1)
	<-started
	go worker(2)
	select {}
}
`

// TestWasmExportOutOfOrderReturn checks that, under GOWASM=stackswitch, an
// outer //go:wasmexport call returning on another goroutine while an inner
// one is active is fatal, even though the two calls have the same wrapper
// SP offset: the goroutine's g is part of the call's identity.
func TestWasmExportOutOfOrderReturn(t *testing.T) {
	out := runJSStackSwitch(t, wasmExportOrderSrc)
	if want := "fatal error: wasm: out-of-order //go:wasmexport return"; !bytes.Contains(out, []byte(want)) {
		t.Errorf("output does not contain %q:\n%s", want, out)
	}
	if bytes.Contains(out, []byte("returned")) {
		t.Errorf("an export call returned:\n%s", out)
	}
}

// wasmExportGoexitSrc calls runtime.Goexit in a //go:wasmexport function
// that the host calls from an import. Without the exit check, nothing would
// be runnable, so on js beforeIdle would start a goroutine to pause, which
// could reuse the exited goroutine's g.
const wasmExportGoexitSrc = `package main

import "runtime"

//go:wasmimport _gotest callExport
func callExport(a int32, b int64) int64

//go:wasmexport testExport0
func testExport0() {}

//go:wasmexport testExport
func testExport(a int32, b int64) int64 {
	runtime.Goexit()
	return b
}

func main() {
	go func() {
		println("returned", callExport(1, 2))
	}()
	select {}
}
`

// wasmExportCoroGoexitSrc is wasmExportGoexitSrc with the export called
// from a coroutine (iter.Pull), whose goroutine exits through coroexit
// rather than goexit0.
var wasmExportCoroGoexitSrc = strings.NewReplacer(
	`import "runtime"`, `import ("iter"; "runtime")`,
	`println("returned", callExport(1, 2))`,
	`next, _ := iter.Pull(func(func(int) bool) { println("returned", callExport(1, 2)) }); next()`,
).Replace(wasmExportGoexitSrc)

// TestWasmExportGoexit checks that, under GOWASM=stackswitch, a goroutine
// exiting while running a //go:wasmexport call is immediately fatal: the
// call cannot return, and a new goroutine reusing the g must not be
// mistaken for the original goroutine.
func TestWasmExportGoexit(t *testing.T) {
	for name, src := range map[string]string{"goexit": wasmExportGoexitSrc, "coroexit": wasmExportCoroGoexitSrc} {
		t.Run(name, func(t *testing.T) {
			out := runJSStackSwitch(t, src)
			if want := "fatal error: wasm: goroutine exited during a //go:wasmexport call"; !bytes.Contains(out, []byte(want)) {
				t.Errorf("output does not contain %q:\n%s", want, out)
			}
			if bytes.Contains(out, []byte("returned")) || bytes.Contains(out, []byte("RuntimeError")) {
				t.Errorf("unexpected output:\n%s", out)
			}
		})
	}
}

// runJSStackSwitch builds src for js/wasm with GOWASM=stackswitch, runs it
// with lib/wasm/go_js_wasm_exec, and returns its output, which it expects
// to report a failure. It skips t unless node supports stack switching.
func runJSStackSwitch(t *testing.T, src string) []byte {
	t.Helper()
	testenv.MustHaveGoBuild(t)
	if !slices.Contains(targetGOOSes(t), "js") {
		t.Skip("js not among the targets")
	}
	node, err := exec.LookPath("node")
	if err != nil {
		t.Skip("node not found in $PATH")
	}
	// go_js_wasm_exec passes --experimental-wasm-wasmfx under
	// GOWASM=stackswitch. Node.js versions before 26 implement an older
	// encoding of the stack-switching proposal.
	check := `process.exit(parseInt(process.versions.node) >= 26 ? 0 : 1)`
	if exec.Command(node, "--experimental-wasm-wasmfx", "-e", check).Run() != nil {
		t.Skipf("%s does not support stack switching", node)
	}
	dir := t.TempDir()
	file := filepath.Join(dir, "main.go")
	if err := os.WriteFile(file, []byte(src), 0o666); err != nil {
		t.Fatal(err)
	}
	prog := filepath.Join(dir, "prog.wasm")
	env := append(os.Environ(), "GOOS=js", "GOARCH=wasm", "GOWASM=stackswitch")
	cmd := testenv.Command(t, testenv.GoToolPath(t), "build", "-o", prog, file)
	cmd.Env = env
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("go build: %v\n%s", err, out)
	}
	cmd = testenv.Command(t, filepath.Join(testenv.GOROOT(t), "lib", "wasm", "go_js_wasm_exec"), prog)
	cmd.Env = env
	out, err := cmd.CombinedOutput()
	if err == nil {
		t.Fatalf("program succeeded, want failure\n%s", out)
	}
	return out
}
