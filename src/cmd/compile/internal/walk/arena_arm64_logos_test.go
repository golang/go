// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package walk_test

import (
	"internal/testenv"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLogosArenaARM64PlacementParity(t *testing.T) {
	testenv.MustHaveGoBuild(t)
	tmp := t.TempDir()

	src := `package main

var sink int

//go:noinline
func ConstSlice256(seed byte) int {
	buf := make([]byte, 256)
	buf[0] = seed
	buf[255] = seed ^ 0x5a
	return int(buf[0]) + int(buf[255])
}

//go:noinline
func DynSlice(n int) int {
	if n <= 0 || n > 1024 {
		return 0
	}
	s := make([]int64, n)
	s[0] = 7
	s[n-1] = 35
	return int(s[0] + s[n-1])
}

//go:noinline
func LoopScratch(iters int) int {
	acc := 0
	for i := 0; i < iters; i++ {
		buf := make([]byte, 512)
		buf[0] = byte(i)
		acc += int(buf[0])
	}
	return acc
}

//go:noinline
func LargeStackObject(v byte) int {
	// 128 KiB exceeds maxImplicitStackVarSize (64 KiB)? Note LogosArenaMaxBytes is 63 KiB,
	// while Go's maxImplicitStackVarSize for new() is 64 KiB, or interface conversion > 1024 B:
	var big [4096]byte
	big[0] = v
	var anyVal any = big
	return int(anyVal.([4096]byte)[0])
}

func main() {
	sink = ConstSlice256(3) + DynSlice(16) + LoopScratch(4) + LargeStackObject(9)
}
`
	if err := os.WriteFile(filepath.Join(tmp, "go.mod"), []byte("module example.com/arm64arena\n\ngo 1.27\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(tmp, "main.go"), []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}

	binPath := filepath.Join(tmp, "arm64arena.exe")
	buildCmd := testenv.Command(t, testenv.GoToolPath(t), "build", "-o", binPath, ".")
	buildCmd.Dir = tmp
	buildCmd.Env = append(os.Environ(),
		"GOOS=linux",
		"GOARCH=arm64",
		"CGO_ENABLED=0",
		"GOEXPERIMENT=logosarena",
	)
	if out, err := buildCmd.CombinedOutput(); err != nil {
		t.Fatalf("GOARCH=arm64 GOEXPERIMENT=logosarena build failed: %v\n%s", err, out)
	}

	checkSym := func(fnSym string, wantCalls []string, forbidCalls []string) {
		t.Helper()
		dumpCmd := testenv.Command(t, testenv.GoToolPath(t), "tool", "objdump", "-s", "^main\\."+fnSym+"$", binPath)
		out, err := dumpCmd.CombinedOutput()
		if err != nil {
			t.Fatalf("objdump %s failed: %v\n%s", fnSym, err, out)
		}
		dis := string(out)
		for _, want := range wantCalls {
			if !strings.Contains(dis, want) {
				t.Errorf("arm64 %s disassembly missing call to %s:\n%s", fnSym, want, dis)
			}
		}
		for _, forbid := range forbidCalls {
			if strings.Contains(dis, forbid) {
				t.Errorf("arm64 %s disassembly unexpectedly contains %s:\n%s", fnSym, forbid, dis)
			}
		}
	}

	checkSym("ConstSlice256",
		[]string{"runtime.logosArenaAlloc"},
		[]string{"runtime.makeslice"},
	)
	checkSym("DynSlice",
		[]string{"runtime.logosArenaMakeSlice"},
		[]string{"runtime.makeslice"},
	)
	checkSym("LoopScratch",
		[]string{"runtime.logosArenaAlloc", "runtime.logosArenaMarkSave", "runtime.logosArenaMarkRestore"},
		[]string{"runtime.makeslice"},
	)
	checkSym("LargeStackObject",
		[]string{"runtime.logosArenaMakeSlice"},
		[]string{"runtime.convT"},
	)
}
