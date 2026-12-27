// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package lsp

import (
	"internal/testenv"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeFallbackFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o777); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o666); err != nil {
		t.Fatal(err)
	}
}

func TestWorkspaceSiblingModuleFreeLogos(t *testing.T) {
	_, tc := realWorkspace(t)
	t.Setenv("GO111MODULE", "on")
	t.Setenv("GOWORK", "")
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	writeFallbackFile(t, filepath.Join(root, "go.work"), "go 1.27\n\nuse ./app\n")
	writeFallbackFile(t, filepath.Join(root, "app", "go.mod"), "module example.com/app\n\ngo 1.27\n")
	writeFallbackFile(t, filepath.Join(root, "app", "a.go"), "package app\n")
	dir := filepath.Join(root, "scratch")
	path := filepath.Join(dir, "a.lgo")
	writeFallbackFile(t, path, aLgo)

	low, err := tc.Lower(t.Context(), dir, map[string][]byte{path: []byte(aLgo)})
	if err != nil {
		t.Fatalf("Lower in a module-free sibling of a workspace module = %v, want a lowering", err)
	}
	if len(low.Files) != 1 || len(low.Missing) != 0 {
		t.Fatalf("Lower in a module-free sibling of a workspace module = %+v, want the one file lowered", low)
	}
}

func TestGopathAutoLogosImport(t *testing.T) {
	testenv.MustHaveGoBuild(t)
	t.Setenv("GOFLAGS", "")
	t.Setenv("GOTOOLCHAIN", "local")
	t.Setenv("GOPROXY", "off")
	t.Setenv("GO111MODULE", "auto")
	t.Setenv("GOWORK", "off")
	gopath, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("GOPATH", gopath)
	appDir := filepath.Join(gopath, "src", "example.com", "app")
	writeFallbackFile(t, filepath.Join(appDir, "app.lgo"), "package app\n\nimport \"example.com/dep\"\n\nfunc Value() int {\n\treturn dep.Base()\n}\n")
	writeFallbackFile(t, filepath.Join(gopath, "src", "example.com", "dep", "dep.go"), "package dep\n\nfunc Base() int { return 1 }\n")
	tc := newToolchain(testenv.GoToolPath(t))
	ctx := t.Context()

	low, err := tc.Lower(ctx, appDir, nil)
	if err != nil {
		t.Fatalf("Lower in a GOPATH package under GO111MODULE=auto = %v, want a lowering", err)
	}
	if len(low.Files) != 1 || len(low.Missing) != 0 {
		t.Fatalf("Lower in a GOPATH package under GO111MODULE=auto = %+v, want the one file lowered", low)
	}
	diags, err := tc.Diagnose(ctx, appDir, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range diags {
		if strings.Contains(d.Message, "example.com/dep") {
			t.Errorf("diagnostic = %q, want the GOPATH-only import resolved", d.Message)
		}
	}
}

func TestTempRootLogosFile(t *testing.T) {
	_, tc := realWorkspace(t)
	t.Setenv("GO111MODULE", "on")
	t.Setenv("GOWORK", "off")
	dir := os.TempDir()
	if resolved, err := filepath.EvalSymlinks(dir); err == nil {
		dir = resolved
	}
	f, err := os.CreateTemp(dir, "logoslsp-temp-root-*.lgo")
	if err != nil {
		t.Fatal(err)
	}
	path := f.Name()
	if _, err := f.WriteString(aLgo); err != nil {
		t.Fatalf("%v (close: %v)", err, f.Close())
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := os.Remove(path); err != nil {
			t.Error(err)
		}
	}()

	low, err := tc.Lower(t.Context(), dir, map[string][]byte{path: []byte(aLgo)})
	if err != nil {
		t.Fatalf("Lower directly in the system temp root = %v, want a lowering", err)
	}
	if len(low.Files) != 1 || len(low.Missing) != 0 {
		t.Fatalf("Lower directly in the system temp root = %+v, want the one file lowered", low)
	}
}

func TestSymlinkedStandaloneDirUnsavedLogos(t *testing.T) {
	_, tc := realWorkspace(t)
	t.Setenv("GO111MODULE", "on")
	t.Setenv("GOWORK", "off")
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	target := filepath.Join(root, "scratch")
	if err := os.MkdirAll(target, 0o777); err != nil {
		t.Fatal(err)
	}
	testenv.MustHaveSymlink(t)
	link := filepath.Join(root, "link")
	if err := os.Symlink(target, link); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(link, "hello.lgo")
	unsaved := "// unsaved\n" + aLgo

	low, err := tc.Lower(t.Context(), link, map[string][]byte{path: []byte(unsaved)})
	if err != nil {
		t.Fatalf("Lower of an unsaved file in a symlinked module-free directory = %v, want a lowering", err)
	}
	if len(low.Files) != 1 || len(low.Missing) != 0 {
		t.Fatalf("Lower of an unsaved file in a symlinked module-free directory = %+v, want the one file lowered", low)
	}
}

func TestSymlinkIntoModuleSubdirectoryUsesTargetModule(t *testing.T) {
	_, tc := realWorkspace(t)
	t.Setenv("GO111MODULE", "on")
	t.Setenv("GOWORK", "off")
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	module := filepath.Join(root, "module")
	writeFallbackFile(t, filepath.Join(module, "go.mod"), "module example.com/linked\n\ngo 1.27\n")
	libPath := filepath.Join(module, "lib", "lib.lgo")
	const lib = "package lib\n\nconst Base = 1\n"
	writeFallbackFile(t, libPath, lib)
	target := filepath.Join(module, "sub")
	writeFallbackFile(t, filepath.Join(target, "hello.lgo"), "package sub\n")
	testenv.MustHaveSymlink(t)
	link := filepath.Join(root, "link")
	if err := os.Symlink(target, link); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(link, "hello.lgo")
	unsaved := "// unsaved\npackage sub\n\nimport \"example.com/linked/lib\"\n\nvar _ = lib.Base\n"

	low, err := tc.Lower(t.Context(), link, map[string][]byte{path: []byte(unsaved)})
	if err != nil {
		t.Fatalf("Lower through a symlink into a module = %v, want a lowering", err)
	}
	if len(low.Files) != 2 || len(low.Missing) != 0 || low.UnresolvedImport {
		t.Fatalf("Lower through a symlink into a module = %+v, want the opened file and its module dependency lowered with the import resolved", low)
	}
	sources := make(map[string]string, len(low.Files))
	for _, file := range low.Files {
		sources[file.Path] = string(file.Src)
	}
	if sources[path] != unsaved || sources[libPath] != lib {
		t.Fatalf("Lower through a symlink into a module lowered sources %q, want the opened spelling %s with its unsaved text and %s", sources, path, libPath)
	}
}

func TestExplicitWorkspaceGoTargetLowersLogosDependency(t *testing.T) {
	_, tc := realWorkspace(t)
	t.Setenv("GO111MODULE", "on")
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	workPath := filepath.Join(root, "go.work")
	writeFallbackFile(t, workPath, "go 1.27\n\nuse (\n\t./app\n\t./lib\n)\n")
	t.Setenv("GOWORK", workPath)
	appDir := filepath.Join(root, "app")
	writeFallbackFile(t, filepath.Join(appDir, "go.mod"), "module example.com/app\n\ngo 1.27\n")
	writeFallbackFile(t, filepath.Join(appDir, "app.go"), "package app\n\nimport \"example.com/lib\"\n\nvar _ = lib.Base\n")
	writeFallbackFile(t, filepath.Join(root, "lib", "go.mod"), "module example.com/lib\n\ngo 1.27\n")
	libPath := filepath.Join(root, "lib", "lib.lgo")
	writeFallbackFile(t, libPath, "package lib\n\nfunc Base() int { return 1 }\n")

	low, err := tc.Lower(t.Context(), appDir, nil)
	if err != nil {
		t.Fatalf("Lower of a Go target importing a Logos dependency in an explicit workspace = %v, want a lowering", err)
	}
	if len(low.Files) != 1 || len(low.Missing) != 0 || low.UnresolvedImport {
		t.Fatalf("Lower of a Go target importing a Logos dependency in an explicit workspace = %+v, want the lib.lgo file lowered with no missing or unresolved imports", low)
	}
	if low.Files[0].Path != libPath {
		t.Fatalf("Lower of a Go target importing a Logos dependency in an explicit workspace = %+v, want the file at %s", low, libPath)
	}
}

func TestExplicitWorkspaceExcludedModuleUsesRealModule(t *testing.T) {
	_, tc := realWorkspace(t)
	t.Setenv("GO111MODULE", "on")
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	workPath := filepath.Join(root, "go.work")
	writeFallbackFile(t, workPath, "go 1.27\n\nuse ./selected\n")
	t.Setenv("GOWORK", workPath)
	writeFallbackFile(t, filepath.Join(root, "selected", "go.mod"), "module example.com/selected\n\ngo 1.27\n")
	writeFallbackFile(t, filepath.Join(root, "tools", "go.mod"), "module example.com/tools\n\ngo 1.27\n")
	utilPath := filepath.Join(root, "tools", "util", "util.lgo")
	writeFallbackFile(t, utilPath, "package util\n\nfunc Value() int { return 1 }\n")
	toolDir := filepath.Join(root, "tools", "cmd", "tool")
	mainPath := filepath.Join(toolDir, "main.lgo")
	writeFallbackFile(t, mainPath, "package main\n\nimport \"example.com/tools/util\"\n\nfunc main() {\n\t_ = util.Value()\n}\n")

	low, err := tc.Lower(t.Context(), toolDir, nil)
	if err != nil {
		t.Fatalf("Lower in a module excluded from an explicit workspace = %v, want a lowering", err)
	}
	if len(low.Files) != 2 || len(low.Missing) != 0 || low.UnresolvedImport {
		t.Fatalf("Lower in a module excluded from an explicit workspace = %+v, want the main.lgo and util.lgo files lowered with no missing or unresolved imports", low)
	}
	var sawMain, sawUtil bool
	for _, file := range low.Files {
		if file.Path == mainPath {
			sawMain = true
		}
		if file.Path == utilPath {
			sawUtil = true
		}
	}
	if !sawMain || !sawUtil {
		t.Fatalf("Lower in a module excluded from an explicit workspace = %+v, want the files at %s and %s", low, mainPath, utilPath)
	}
}
