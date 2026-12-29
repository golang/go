// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !js && !wasip1

package lintcmd_test

import (
	"errors"
	"internal/testenv"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
)

func TestLogosLintSkipsVCSSubprocesses(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX shell fake git test")
	}
	testenv.MustHaveGoBuild(t)

	goBin := testenv.GoToolPath(t)
	tmp := t.TempDir()
	binDir := filepath.Join(tmp, "bin")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	logosBin := filepath.Join(binDir, "logos")
	if err := os.Symlink(goBin, logosBin); err != nil {
		t.Fatal(err)
	}

	// Poison git on PATH inside a directory containing .git so any VCS status/log
	// subprocess during `logos lint` would write git_called and fail exit 99.
	gitMarker := filepath.Join(tmp, "git_called")
	fakeGit := filepath.Join(binDir, "git")
	gitScript := "#!/bin/sh\necho \"$@\" >> \"" + gitMarker + "\"\nexit 99\n"
	if err := os.WriteFile(fakeGit, []byte(gitScript), 0o755); err != nil {
		t.Fatal(err)
	}

	repoDir := filepath.Join(tmp, "repo")
	if err := os.MkdirAll(filepath.Join(repoDir, ".git"), 0o755); err != nil {
		t.Fatal(err)
	}
	files := map[string]string{
		"go.mod":        "module example.com/lintnovcs\n\ngo 1.27\n",
		"logos.toml":    "[lints]\nslop = \"warn\"\n",
		"main.lgo":      "package main\n\nfunc Value() int { return 42 }\n\nfunc main() { _ = Value() }\n",
		"main_test.lgo": "package main\n\nimport \"testing\"\n\nfunc TestValue(t *testing.T) {\n\tif Value() != 42 { t.Fatal() }\n}\n",
		"ext_test.lgo":  "package main_test\n\nimport (\n\t\"testing\"\n\tp \"example.com/lintnovcs\"\n)\n\nfunc TestExt(t *testing.T) {\n\tif p.Value() != 42 { t.Fatal() }\n}\n",
	}
	for name, body := range files {
		if err := os.WriteFile(filepath.Join(repoDir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	cmd := exec.CommandContext(t.Context(), logosBin, "lint", "./...")
	cmd.Dir = repoDir
	env := slices.DeleteFunc(slices.Clone(os.Environ()), func(kv string) bool {
		return strings.HasPrefix(kv, "PATH=") || strings.HasPrefix(kv, "GOCACHE=") || strings.HasPrefix(kv, "GOFLAGS=")
	})
	cmd.Env = append(env,
		"PATH="+binDir+string(os.PathListSeparator)+os.Getenv("PATH"),
		"GOCACHE="+filepath.Join(tmp, "gocache"),
	)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("logos lint ./... failed: %v\n%s", err, out)
	}
	if _, err := os.Stat(gitMarker); !errors.Is(err, fs.ErrNotExist) {
		data, readErr := os.ReadFile(gitMarker)
		if readErr != nil {
			t.Fatalf("logos lint unexpectedly touched git marker (stat err=%v, read err=%v)", err, readErr)
		}
		t.Fatalf("logos lint unexpectedly spawned git subprocess: %s", data)
	}
}
