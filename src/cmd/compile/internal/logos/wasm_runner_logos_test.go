// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package logos

import (
	"internal/testenv"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestGoJSWasmExecFallsBackToBun(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX bash script wrapper test")
	}
	script := filepath.Join(testenv.GOROOT(t), "lib", "wasm", "go_js_wasm_exec")
	st, err := os.Stat(script)
	if err != nil {
		t.Fatalf("stat %s: %v", script, err)
	}
	if st.Mode()&0o111 == 0 {
		t.Fatalf("%s is not executable (mode %v)", script, st.Mode())
	}

	writeStub := func(dir, name, tag string) {
		t.Helper()
		body := "#!/bin/sh\necho \"" + tag + ":$*\"\n"
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o755); err != nil {
			t.Fatal(err)
		}
	}

	var helperTools []string
	for _, tool := range []string{"bash", "dirname", "readlink"} {
		lp, err := exec.LookPath(tool)
		if err != nil {
			t.Skipf("%s not in PATH", tool)
		}
		helperTools = append(helperTools, lp)
	}

	// Case 1: Both node and bun exist -> node wins and passes --stack-size=8192.
	bothDir := t.TempDir()
	writeStub(bothDir, "node", "NODE")
	writeStub(bothDir, "bun", "BUN")
	cmd := exec.Command(script, "app.wasm")
	cmd.Env = append(os.Environ(), "PATH="+bothDir+string(os.PathListSeparator)+os.Getenv("PATH"))
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("both node+bun failed: %v\n%s", err, out)
	}
	if got := strings.TrimSpace(string(out)); !strings.HasPrefix(got, "NODE:--stack-size=8192 ") || !strings.HasSuffix(got, "/wasm_exec_node.js app.wasm") {
		t.Fatalf("both node+bun output = %q, want NODE:--stack-size=8192 .../wasm_exec_node.js app.wasm", got)
	}

	// Case 2: Only bun exists (no node in isolated PATH) -> bun fallback runs wasm_exec_node.js.
	bunOnlyDir := t.TempDir()
	for _, lp := range helperTools {
		if err := os.Symlink(lp, filepath.Join(bunOnlyDir, filepath.Base(lp))); err != nil {
			t.Fatal(err)
		}
	}
	writeStub(bunOnlyDir, "bun", "BUN")
	cmd2 := exec.Command(script, "app.wasm")
	cmd2.Env = append(os.Environ(), "PATH="+bunOnlyDir)
	out2, err := cmd2.CombinedOutput()
	if err != nil {
		t.Fatalf("bun-only fallback failed: %v\n%s", err, out2)
	}
	if got := strings.TrimSpace(string(out2)); !strings.HasPrefix(got, "BUN:") || !strings.HasSuffix(got, "/wasm_exec_node.js app.wasm") {
		t.Fatalf("bun-only output = %q, want BUN:.../wasm_exec_node.js app.wasm", got)
	}
}
