// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ld

import (
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"

	"cmd/internal/sys"
)

func TestLogosExtldCommand(t *testing.T) {
	if runtime.GOOS == "windows" || runtime.GOOS == "plan9" {
		t.Skip("requires a POSIX shell")
	}
	tmp := t.TempDir()
	t.Setenv("GOCACHE", filepath.Join(tmp, "cache"))
	oldTmp, oldExt := *flagTmpdir, flagExtld
	t.Cleanup(func() { *flagTmpdir, flagExtld = oldTmp, oldExt })
	*flagTmpdir = tmp

	// The wrapper consumes both arguments before it forwards the rest to
	// its driver. A flag probe without the prefix cannot predict support.
	wrapper := filepath.Join(tmp, "ld.wrapper")
	log := filepath.Join(tmp, "calls")
	t.Setenv("EXTLD_LOG", log)
	const script = `#!/bin/sh
[ "$1" = "target with spaces" ] || exit 2
printf '%s\n' "$2" >> "$EXTLD_LOG"
[ "$2" = accept ]
`
	if err := os.WriteFile(wrapper, []byte(script), 0755); err != nil {
		t.Fatal(err)
	}
	ctxt := &Link{Target: Target{Arch: sys.ArchAMD64}}
	long := strings.Repeat("x", sys.ExecArgLengthLimit)
	// Use the same driver and cache while switching its selector. A stale
	// positive decision would pass a response file to the rejecting driver.
	for _, mode := range []string{"accept", "reject", "accept"} {
		flagExtld = []string{wrapper, "target with spaces", mode}
		args := append(slices.Clone(ctxt.extld()), long)
		got := ctxt.passLongArgsInResponseFile(args, "")
		if mode == "reject" {
			if !slices.Equal(got, args) {
				t.Fatal("rejecting driver received a response file")
			}
			continue
		}
		path := filepath.Join(tmp, "response")
		want := append(slices.Clone(ctxt.extld()), "@"+path)
		if !slices.Equal(got, want) {
			t.Fatalf("response command lost the driver prefix or failed the probe (argc=%d)", len(got))
		}
		if data, err := os.ReadFile(path); err != nil || string(data) != strconv.Quote(long)+"\n" {
			t.Fatalf("response file must contain only the long argument (err=%v)", err)
		}
	}
	if got, err := os.ReadFile(log); err != nil || string(got) != "accept\nreject\naccept\n" {
		t.Fatalf("wrapper calls = %q (err=%v)", got, err)
	}
}
