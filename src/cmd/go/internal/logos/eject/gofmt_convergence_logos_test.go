// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package eject

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"cmd/go/internal/cfg"
)

func TestEjectGofmtConvergence(t *testing.T) {
	if mode := os.Getenv("EJECT_CONVERGENCE_CASE"); mode != "" {
		cfg.GOBIN = os.Getenv("EJECT_CONVERGENCE_BIN")
		ejectToolExeSuffix = ""
		if mode == "many" {
			for i := range 100 {
				queueEjectGofmt(fmt.Sprintf("dirty%02d.go", i))
			}
		} else {
			ejectArgLengthLimit = 1
			queueEjectGofmt("b.go")
			queueEjectGofmt("a.go")
			queueEjectGofmt("b.go")
		}
		runEjectGofmt(t.Context())
		return
	}

	bin := t.TempDir()
	ejectTestWriteScript(t, filepath.Join(bin, "gofmt"), `#!/bin/sh
set -eu
printf '%s\n' "$*" >> calls
if [ "$1" = -l ]; then
    if [ "$EJECT_CONVERGENCE_CASE" = error ] && [ "$2" = b.go ] && [ -f pass4 ]; then
        echo 'final list failed' >&2
        exit 7
    fi
    exec "$STOCK_GOFMT" "$@"
fi
shift
clean() { printf 'package p\n' > "$1"; }
dirty() { printf 'package   p\n' > "$1"; }
for f do
    clean "$f"
    case "$EJECT_CONVERGENCE_CASE:$f" in
        many:*) dirty "$f" ;;
        always:b.go) dirty "$f" ;;
        alternate:b.go)
            if [ -f started ]; then dirty a.go; else touch started; dirty b.go; fi ;;
        alternate:a.go) dirty b.go ;;
        settle:b.go|error:b.go)
            for n in 1 2 3 4; do
                if [ ! -f "pass$n" ]; then
                    touch "pass$n"
                    if [ "$n" != 4 ]; then dirty "$f"; fi
                    break
                fi
            done ;;
    esac
done
`)
	stock := filepath.Join(cfg.GOROOT, "bin", "gofmt"+cfg.ToolExeSuffix())
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	const checkBoth = "-l a.go\n-l b.go\n"
	for _, tc := range []struct{ mode, diagnostic string }{
		{"clean", ""}, {"settle", ""}, {"always", "b.go"},
		{"alternate", "a.go"}, {"error", "final list failed"}, {"many", "dirty"},
	} {
		t.Run(tc.mode, func(t *testing.T) {
			dir := t.TempDir()
			cmd := exec.CommandContext(t.Context(), exe, "-test.run=^TestEjectGofmtConvergence$")
			cmd.Dir = dir
			cmd.Env = append(cmd.Environ(), "EJECT_CONVERGENCE_CASE="+tc.mode, "EJECT_CONVERGENCE_BIN="+bin, "STOCK_GOFMT="+stock)
			out, err := cmd.CombinedOutput()
			if tc.diagnostic == "" {
				if err != nil {
					t.Fatalf("eject: %v: %s", err, out)
				}
				check := exec.CommandContext(t.Context(), stock, "-l", "a.go", "b.go")
				check.Dir = dir
				if dirty, err := check.CombinedOutput(); err != nil || len(dirty) != 0 {
					t.Fatalf("stock gofmt -l: %v: %s", err, dirty)
				}
			} else if err == nil || !strings.Contains(string(out), tc.diagnostic) {
				t.Errorf("want failure naming %q, got %v: %s", tc.diagnostic, err, out)
			}
			if tc.mode == "many" {
				if n := strings.Count(string(out), ".go"); n == 0 || n >= 100 {
					t.Errorf("want a bounded sample of outstanding paths: %s", out)
				}
				return
			}
			data, err := os.ReadFile(filepath.Join(dir, "calls"))
			if err != nil {
				t.Fatal(err)
			}
			var writes string
			for line := range strings.Lines(string(data)) {
				if strings.HasPrefix(line, "-w ") {
					writes += line
				}
			}
			want := "-w a.go\n-w b.go\n"
			switch tc.mode {
			case "clean":
				if string(data) != want+checkBoth {
					t.Errorf("did not stop at first clean check: %q", data)
				}
			case "alternate":
				want += "-w b.go\n-w a.go\n-w b.go\n"
			default:
				want += strings.Repeat("-w b.go\n", 3)
			}
			if writes != want || !strings.HasSuffix(string(data), checkBoth) {
				t.Errorf("want writes %q and final check of both paths; calls = %q", want, data)
			}
		})
	}
}
