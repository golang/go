// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// This test exercises js/wasm runtime and wasm_exec.js exit behavior. It
// uses targetGOOSes (target_test.go) and nodeMajorVersion (module_test.go).

package testwasm

import (
	"fmt"
	"internal/testenv"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// exitSrc exits in the way selected by its first argument.
const exitSrc = `package main

import (
	"os"
	"syscall/js"
)

//go:wasmimport env hostcb
func hostcb() int32

// outer is called by the harness from the event loop (callOuter). The
// harness's hostcb calls pnc, whose panic outer recovers below the host
// call, so that the recovery is pending at outer's level, and then ex.
//
//go:wasmexport outer
func outer() (r int32) {
	defer func() {
		if recover() != nil {
			r = -1
		}
	}()
	return hostcb()
}

//go:wasmexport pnc
func pnc() int32 { panic("pnc") }

//go:wasmexport ex
func ex() int32 {
	println("exiting")
	os.Exit(3)
	return 0
}

func main() {
	switch os.Args[1] {
	case "main":
		println("exiting")
		os.Exit(3)
	case "goroutine":
		go func() {
			println("exiting")
			os.Exit(3)
		}()
		select {}
	case "callback":
		js.Global().Set("goCallback", js.FuncOf(func(js.Value, []js.Value) any {
			println("exiting")
			os.Exit(3)
			return nil
		}))
		js.Global().Call("setTimeout", js.Global().Get("goCallback"), 0)
		select {}
	case "sync-callback":
		js.Global().Set("goCallback", js.FuncOf(func(js.Value, []js.Value) any {
			println("exiting")
			os.Exit(3)
			return nil
		}))
		// Setting syncTrigger invokes goCallback synchronously through a JS
		// setter via syscall/js.valueSet (which calls Reflect.set without try/catch).
		js.Global().Set("syncTrigger", 1)
	case "export-pending":
		js.Global().Call("setTimeout", js.Global().Get("callOuter"), 0)
		select {}
	}
	println("unreachable")
}
`

// exitHarness loads wasm_exec.js from process.argv[2] and runs the Wasm
// module in process.argv[3] with argument process.argv[4], like
// lib/wasm/wasm_exec_node.js, except go.exit returns as in a browser.
// After go.run resolves, it prints "exit", the exit code, and go.exited.
// It provides env.hostcb, which calls the exports pnc and ex, and
// callOuter, which calls the export outer from the event loop and then
// prints "after outer", the exit code, and go.exited (go.run does not
// resolve when a call to an export exits).
const exitHarness = `
globalThis.require = require;
globalThis.fs = require("fs");
globalThis.path = require("path");
globalThis.TextEncoder = require("util").TextEncoder;
globalThis.TextDecoder = require("util").TextDecoder;
globalThis.performance ??= require("performance");
globalThis.crypto ??= require("crypto");
require(process.argv[2]);
const go = new Go();
const mode = process.argv[4];
go.argv = ["prog", mode];
if (mode === "schedinit") {
	go.env = { GOMEMLIMIT: "bogus" };
}
Object.defineProperty(globalThis, "syncTrigger", {
	set() { globalThis.goCallback(); }
});
let code = null;
go.exit = (c) => { code = c; };
let exp;
go.importObject.env = {
	hostcb: () => { exp.pnc(); exp.ex(); return 0; },
};
globalThis.callOuter = () => {
	try { console.log("outer returned", exp.outer()); }
	catch (e) { console.log("outer threw", String(e)); }
	console.log("after outer", code, go.exited);
};
WebAssembly.instantiate(fs.readFileSync(process.argv[3]), go.importObject).then((r) => {
	exp = r.instance.exports;
	return go.run(r.instance);
}).then(() => {
	console.log("exit", code, go.exited);
}).catch((err) => {
	console.error(err);
	process.exit(1);
});
`

// TestExitReturns checks that a Go program exits cleanly when the host's
// go.exit returns (as in a browser), with and without GOWASM=stackswitch:
// execution stops, go.exit receives the exit code, go.exited becomes true,
// and go.run resolves. Under GOWASM=stackswitch, runtime.exit throws $exit
// (caught by wasm_host_loop, or by wasm_export_run during rt0_go, before
// returning to the host) instead of returning 1 (RETUNWIND) through every
// frame.
func TestExitReturns(t *testing.T) {
	testenv.MustHaveGoBuild(t)
	if !slices.Contains(targetGOOSes(t), "js") {
		t.Skip("js not among the targets")
	}
	node, err := exec.LookPath("node")
	if err != nil {
		t.Skip("node not found in $PATH")
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module exit\n\ngo 1.26\n"), 0666); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "exit.go"), []byte(exitSrc), 0666); err != nil {
		t.Fatal(err)
	}
	harness := filepath.Join(dir, "harness.js")
	if err := os.WriteFile(harness, []byte(exitHarness), 0666); err != nil {
		t.Fatal(err)
	}
	wasmExec := filepath.Join(testenv.GOROOT(t), "lib", "wasm", "wasm_exec.js")
	for _, gowasm := range []string{"", "stackswitch"} {
		t.Run("GOWASM="+gowasm, func(t *testing.T) {
			var nodeArgs []string
			if gowasm == "stackswitch" {
				if nodeMajorVersion(node) < 26 {
					t.Skip("node is too old for stack switching")
				}
				for _, f := range []string{"--wasm-wasmfx", "--experimental-wasm-wasmfx"} {
					if exec.Command(node, f, "-e", "").Run() == nil {
						nodeArgs = append(nodeArgs, f)
						break
					}
				}
				if len(nodeArgs) == 0 {
					t.Skipf("%s does not support the required stack-switching proposals", node)
				}
			}
			out := filepath.Join(dir, fmt.Sprintf("exit_%s.wasm", gowasm))
			cmd := testenv.Command(t, testenv.GoToolPath(t), "build", "-o", out, ".")
			cmd.Dir = dir
			cmd.Env = append(cmd.Environ(), "GOOS=js", "GOARCH=wasm", "GOWASM="+gowasm)
			if b, err := cmd.CombinedOutput(); err != nil {
				t.Fatalf("%v: %v\n%s", cmd, err, b)
			}

			modes := []struct {
				name   string
				want   []string
				forbid []string
				onlySS bool
			}{
				{name: "main", want: []string{"exiting", "exit 3 true"}, forbid: []string{"unreachable"}},
				{name: "goroutine", want: []string{"exiting", "exit 3 true"}, forbid: []string{"unreachable"}},
				{name: "callback", want: []string{"exiting", "exit 3 true"}, forbid: []string{"unreachable"}},
				// On the default port, rt0_go calls CALLNORESUME runtime·schedinit(SB)
				// (asm_wasm.s), which traps with unreachable when exit(2) returns 1
				// (RETUNWIND). Under GOWASM=stackswitch, Throw $exit bypasses
				// CALLNORESUME and is caught by TryTable in wasm_export_run.
				{name: "schedinit", want: []string{"malformed GOMEMLIMIT", "exit 2 true"}, forbid: []string{"exiting", "unreachable"}, onlySS: true},
				// On the default port, wasm_pc_f_loop clears PAUSE and returns normally
				// to the host, so Reflect.set returns and outer Go code continues
				// running after exit. Under GOWASM=stackswitch, nested wasm_host_loop
				// rethrows $exit to stop the outer loop.
				{name: "sync-callback", want: []string{"exiting", "exit 3 true"}, forbid: []string{"unreachable"}, onlySS: true},
				// A top-level //go:wasmexport call that exits traps, as it has no
				// result to return, even if a recovery across host calls is
				// pending at its level (a nested export it called panicked, and
				// it recovers) when a later nested export exits.
				{name: "export-pending", want: []string{"exiting", "outer threw RuntimeError: unreachable", "after outer 3 true"}, forbid: []string{"outer returned"}, onlySS: true},
			}
			for _, tc := range modes {
				if tc.onlySS && gowasm != "stackswitch" {
					continue
				}
				t.Run(tc.name, func(t *testing.T) {
					args := append(append([]string{}, nodeArgs...), harness, wasmExec, out, tc.name)
					b, err := testenv.Command(t, node, args...).CombinedOutput()
					got := string(b)
					if err != nil {
						t.Fatalf("%v\n%s", err, got)
					}
					for _, w := range tc.want {
						if !strings.Contains(got, w) {
							t.Errorf("output missing %q:\n%s", w, got)
						}
					}
					for _, f := range tc.forbid {
						if strings.Contains(got, f) {
							t.Errorf("output unexpectedly contains %q:\n%s", f, got)
						}
					}
				})
			}
		})
	}
}
