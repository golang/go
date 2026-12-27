// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package eject

import (
	"bytes"
	"internal/testenv"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"

	"cmd/go/internal/cfg"
	"cmd/go/internal/load"
	"cmd/go/internal/modinfo"
	"cmd/internal/logos/ejectpath"
	"golang.org/x/mod/modfile"
)

func TestEjectIndependentTestGraphs(t *testing.T) {
	const childOut = "LOGOS_TEST_EJECT_INDEPENDENT_GRAPHS_OUT"
	if out := os.Getenv(childOut); out != "" {
		cfg.Logos = true
		cfg.BuildContext.ToolTags = append(cfg.BuildContext.ToolTags, "logos")
		ejectToDir(t.Context(), out)
		return
	}

	goTool := testenv.GoToolPath(t)
	src, dst := t.TempDir(), t.TempDir()
	for name, text := range map[string]string{
		"go.mod":                "module example.com/eject\n\ngo 1.27\n",
		"value/value.lgo":       "package value\n\nvar number = 1\n\nfunc Get() int { return number }\n",
		"value/export_test.lgo": "package value\n\nfunc SetForTest(n int) { number = n }\n",
		"value/value_test.lgo": `package value_test

import (
	"testing"

	"example.com/eject/reader"
	"example.com/eject/value"
)

func TestReaderUsesTestVariant(t *testing.T) {
	value.SetForTest(7)
	if got := reader.Read(); got != 7 {
		t.Fatalf("reader.Read() = %d, want 7", got)
	}
}
`,
		"reader/reader.lgo": `package reader

import "example.com/eject/value"

func Read() int { return value.Get() }
`,
		"reader/reader_test.lgo": `package reader_test

import (
	"testing"

	"example.com/eject/reader"
)

func TestReaderUsesOrdinaryPackage(t *testing.T) {
	if got := reader.Read(); got != 1 {
		t.Fatalf("reader.Read() = %d, want 1", got)
	}
}
`,
	} {
		path := filepath.Join(src, name)
		if err := os.MkdirAll(filepath.Dir(path), 0777); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(text), 0666); err != nil {
			t.Fatal(err)
		}
	}
	env := []string{"GOPATH=" + t.TempDir(), "GO111MODULE=on", "GOWORK=off", "GOENV=off", "GOFLAGS=", "GOPROXY=off",
		"GOSUMDB=off", "GOTOOLCHAIN=local", "GOOS=" + runtime.GOOS, "GOARCH=" + runtime.GOARCH, "CGO_ENABLED=0"}
	cmd := testenv.Command(t, testenv.Executable(t), "-test.run=^TestEjectIndependentTestGraphs$")
	cmd.Dir = src
	cmd.Env = append(cmd.Environ(), env...)
	cmd.Env = append(cmd.Env, childOut+"="+dst)
	cmd.Env = append(cmd.Env, "LOGOSEJECT_IN_VARIANT=")
	if output, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("eject: %v\n%s", err, output)
	}

	cmd = testenv.Command(t, goTool, "test", "-v", "-count=1", "./...")
	cmd.Dir = dst
	cmd.Env = append(cmd.Environ(), env...)
	output, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("test ejected module: %v\n%s", err, output)
	}
	for _, name := range []string{"TestReaderUsesTestVariant", "TestReaderUsesOrdinaryPackage"} {
		if !bytes.Contains(output, []byte("--- PASS: "+name+" ")) {
			t.Errorf("ejected module did not run %s:\n%s", name, output)
		}
	}
}

func findVariantContextFromLinuxAMD64(pkgDir, name string, hostTags []string) (string, string, []string, bool) {
	vc, ok := selectVariantContext(pkgDir, name, "linux", "amd64", hostTags)
	return vc.goos, vc.goarch, vc.tags, ok
}

func TestEmitPackagePlatformFiles(t *testing.T) {
	modDir := t.TempDir()
	outDir := t.TempDir()
	staging := t.TempDir()

	pkgDir := filepath.Join(modDir, "plat")
	if err := os.MkdirAll(pkgDir, 0777); err != nil {
		t.Fatal(err)
	}

	if err := os.WriteFile(filepath.Join(pkgDir, "main.lgo"), []byte("package main\n\nfunc main() {}\n"), 0666); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(pkgDir, "plat_linux.lgo"), []byte("package main\n\nfunc Platform() string { return \"linux\" }\n"), 0666); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(pkgDir, "plat_windows.lgo"), []byte("package main\n\nfunc Platform() string { return \"windows\" }\n"), 0666); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(pkgDir, "plat_notlinux.lgo"), []byte("//go:build !linux\n\npackage main\n\nfunc NotLinux() {}\n"), 0666); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(pkgDir, "plat_ignore.lgo"), []byte("//go:build ignore\n\npackage main\n\nfunc Ignored() {}\n"), 0666); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(pkgDir, "plus_ignore.lgo"), []byte("// +build ignore\n\npackage main\n\nfunc PlusIgnored() {}\n"), 0666); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(pkgDir, "cgo_helper.lgo"), []byte("package main\n\nfunc CgoHelper() {}\n"), 0666); err != nil {
		t.Fatal(err)
	}

	stagingPkg := filepath.Join(staging, "example.com/plat")
	if err := os.MkdirAll(stagingPkg, 0777); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(stagingPkg, "main.go"), []byte("package main\n\nfunc main() {}\n"), 0666); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(stagingPkg, "plat_linux.go"), []byte("package main\n\nfunc Platform() string { return \"linux\" }\n"), 0666); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(stagingPkg, "plat_windows.go"), []byte("package main\n\nfunc Platform() string { return \"windows\" }\n"), 0666); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(stagingPkg, "plat_notlinux.go"), []byte("//go:build !linux\n\npackage main\n\nfunc NotLinux() {}\n"), 0666); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(stagingPkg, "cgo_helper.go"), []byte("package main\n\nfunc CgoHelper() {}\n"), 0666); err != nil {
		t.Fatal(err)
	}

	p := &load.Package{
		PackagePublic: load.PackagePublic{
			ImportPath:     "example.com/plat",
			Name:           "main",
			Dir:            pkgDir,
			Module:         &modinfo.ModulePublic{Path: "example.com/plat", Main: true, Dir: modDir},
			GoFiles:        []string{"main.lgo", "plat_linux.lgo"},
			CgoFiles:       []string{"cgo_helper.lgo"},
			IgnoredGoFiles: []string{"plat_windows.lgo", "plat_notlinux.lgo", "plat_ignore.lgo", "plus_ignore.lgo"},
		},
	}

	plan := &ejectPlan{
		main:      &ejectModule{dir: modDir, pkgs: []*load.Package{p}},
		testBuilt: map[*load.Package]bool{},
	}

	emitPackageGoFiles(p, plan, staging, outDir, modDir)

	if _, err := os.Stat(filepath.Join(outDir, "plat", "main.go")); err != nil {
		t.Errorf("main.go missing: %v", err)
	}
	if _, err := os.Stat(filepath.Join(outDir, "plat", "plat_linux.go")); err != nil {
		t.Errorf("plat_linux.go missing: %v", err)
	}
	if _, err := os.Stat(filepath.Join(outDir, "plat", "plat_windows.go")); err != nil {
		t.Errorf("plat_windows.go missing: %v", err)
	}
	if _, err := os.Stat(filepath.Join(outDir, "plat", "plat_notlinux.go")); err != nil {
		t.Errorf("plat_notlinux.go missing: %v", err)
	}
	if _, err := os.Stat(filepath.Join(outDir, "plat", "cgo_helper.go")); err != nil {
		t.Errorf("cgo_helper.go missing: %v", err)
	}
	if _, err := os.Stat(filepath.Join(outDir, "plat", "plat_ignore.go")); !os.IsNotExist(err) {
		t.Errorf("plat_ignore.go should not be emitted, stat err: %v", err)
	}
	if _, err := os.Stat(filepath.Join(outDir, "plat", "plus_ignore.go")); !os.IsNotExist(err) {
		t.Errorf("plus_ignore.go should not be emitted, stat err: %v", err)
	}
}

func TestEmitPackageGoFilesLinkedPackageDir(t *testing.T) {
	for _, tc := range []struct {
		name       string
		linkedRoot bool
	}{
		{"package link", false},
		{"module root link", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			modDir := t.TempDir()
			outDir := t.TempDir()
			staging := t.TempDir()
			implDir := filepath.Join(modDir, "impl")
			if err := os.MkdirAll(implDir, 0777); err != nil {
				t.Fatal(err)
			}
			source := "package alias\n\nfunc Value() string { return \"aliased\" }\n"
			if err := os.WriteFile(filepath.Join(implDir, "value.lgo"), []byte(source), 0666); err != nil {
				t.Fatal(err)
			}
			stagingPkg := filepath.Join(staging, "example.com/app/alias")
			if err := os.MkdirAll(stagingPkg, 0777); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(stagingPkg, "value.go"), []byte(source), 0666); err != nil {
				t.Fatal(err)
			}
			pkgDir := filepath.Join(modDir, "alias")
			modRoot := modDir
			if tc.linkedRoot {
				linkRoot := filepath.Join(t.TempDir(), "linked")
				if err := os.Symlink(modDir, linkRoot); err != nil {
					t.Skipf("symlink: %v", err)
				}
				modRoot = linkRoot
				pkgDir = implDir
			} else if err := os.Symlink(implDir, pkgDir); err != nil {
				t.Skipf("symlink: %v", err)
			}
			p := &load.Package{
				PackagePublic: load.PackagePublic{
					ImportPath: "example.com/app/alias",
					Name:       "alias",
					Dir:        pkgDir,
					Module:     &modinfo.ModulePublic{Path: "example.com/app", Main: true, Dir: modRoot},
					GoFiles:    []string{"value.lgo"},
				},
			}
			plan := &ejectPlan{
				main:      &ejectModule{dir: modRoot, pkgs: []*load.Package{p}},
				testBuilt: map[*load.Package]bool{},
			}
			emitPackageGoFiles(p, plan, staging, outDir, modRoot)
			if _, err := os.Stat(filepath.Join(outDir, "alias", "value.go")); err != nil {
				t.Errorf("alias/value.go missing: %v", err)
			}
			if _, err := os.Stat(filepath.Join(outDir, "impl", "value.go")); !os.IsNotExist(err) {
				t.Errorf("impl/value.go emitted, stat err: %v", err)
			}
		})
	}
}

func TestFindVariantContextPlatformLogosSyntax(t *testing.T) {
	modDir := t.TempDir()
	pkgDir := filepath.Join(modDir, "plat")
	if err := os.MkdirAll(pkgDir, 0777); err != nil {
		t.Fatal(err)
	}
	linuxSrc := "package main\n\nfunc Platform() string {\n\tvar u *User? = &User{Name: \"linux\"}\n\treturn (u?.Name ?? \"fallback\")\n}\n"
	windowsSrc := "package main\n\nfunc Platform() string {\n\tvar u *User? = &User{Name: \"windows\"}\n\treturn (u?.Name ?? \"fallback\")\n}\n"
	arm64Src := "package main\n\nfunc PlatformARM64() string {\n\tvar u *User? = &User{Name: \"windows-arm64\"}\n\treturn (u?.Name ?? \"fallback\")\n}\n"
	for name, src := range map[string]string{
		"plat_linux.lgo":         linuxSrc,
		"plat_windows.lgo":       windowsSrc,
		"plat_windows_arm64.lgo": arm64Src,
	} {
		if err := os.WriteFile(filepath.Join(pkgDir, name), []byte(src), 0666); err != nil {
			t.Fatal(err)
		}
	}
	if goos, goarch, _, ok := findVariantContextFromLinuxAMD64(pkgDir, "plat_windows.lgo", nil); !ok || goos != "windows" {
		t.Errorf("plat_windows.lgo context = %q/%q ok=%v, want windows", goos, goarch, ok)
	}
	if goos, goarch, _, ok := findVariantContextFromLinuxAMD64(pkgDir, "plat_windows_arm64.lgo", nil); !ok || goos != "windows" || goarch != "arm64" {
		t.Errorf("plat_windows_arm64.lgo context = %q/%q ok=%v, want windows/arm64", goos, goarch, ok)
	}
}

func TestSupportRelPathMapping(t *testing.T) {
	cases := map[string]string{
		"logos/rt":              "",
		"logos/rt/json":         "json",
		"logos/json":            "logos/json",
		"logos/arena":           "arena",
		"logos/sync":            "sync",
		"logos/ascii":           "logos/ascii",
		"logos/enum":            "logos/enum",
		"logos/proc":            "logos/proc",
		"logos/leak":            "logos/leak",
		"logos/io":              "logos/io",
		"logos/log":             "logos/log",
		"logos/strconv":         "logos/strconv",
		"logos/net/uri":         "logos/net/uri",
		"logos/encoding/base64": "logos/encoding/base64",
	}
	for path, want := range cases {
		got, ok := ejectpath.SupportRelPath(path)
		if !ok {
			t.Errorf("ejectpath.SupportRelPath(%q) = not ok, want %q", path, want)
			continue
		}
		if got != want {
			t.Errorf("ejectpath.SupportRelPath(%q) = %q, want %q", path, got, want)
		}
	}
	for _, path := range []string{"fmt", "example.com/logos/rt", "logosrt", ""} {
		if rel, ok := ejectpath.SupportRelPath(path); ok {
			t.Errorf("ejectpath.SupportRelPath(%q) = %q, ok, want not ok", path, rel)
		}
	}
}

func TestSupportDestinationsDistinct(t *testing.T) {
	dst, err := supportDestinations([]string{"logos/rt", "logos/rt/json", "logos/json", "logos/arena"})
	if err != nil {
		t.Fatalf("supportDestinations: %v", err)
	}
	want := map[string]string{"": "logos/rt", "json": "logos/rt/json", "logos/json": "logos/json", "arena": "logos/arena"}
	if len(dst) != len(want) {
		t.Fatalf("supportDestinations = %v, want %v", dst, want)
	}
	for rel, path := range want {
		if dst[rel] != path {
			t.Errorf("supportDestinations[%q] = %q, want %q", rel, dst[rel], path)
		}
	}
}

func TestSupportDestinationsCollision(t *testing.T) {
	want := "support packages logos/json and logos/rt/logos/json map to the same path logos/json"
	for _, paths := range [][]string{
		{"logos/json", "logos/rt/logos/json"},
		{"logos/rt/logos/json", "logos/json"},
		{"logos/rt", "logos/json", "logos/rt/logos/json"},
	} {
		_, err := supportDestinations(paths)
		if err == nil {
			t.Errorf("supportDestinations(%v) = nil error, want collision", paths)
			continue
		}
		if err.Error() != want {
			t.Errorf("supportDestinations(%v) error = %q, want %q", paths, err.Error(), want)
		}
	}
}

func TestEjectSupportRootsSkipsUnusedHTTP(t *testing.T) {
	plain := &load.Package{PackagePublic: load.PackagePublic{ImportPath: "example.com/plain", Imports: []string{"net/http"}}}
	plan := &ejectPlan{main: &ejectModule{pkgs: []*load.Package{plain}}}
	roots := ejectSupportRoots(plan)
	for _, r := range roots {
		if r == "logos/net/http" {
			t.Errorf("stock net/http import pulled %s without a rewrite", r)
		}
	}
	if !slices.Equal(roots, []string{"logos/rt"}) {
		t.Errorf("roots = %v, want only the fixed runtime root", roots)
	}
}

func TestEjectDiscoverDirsCoversUnloadable(t *testing.T) {
	saved := cfg.GOROOT
	t.Cleanup(func() { cfg.GOROOT = saved })
	cfg.GOROOT = filepath.Join("fake", "goroot")
	a := &load.Package{PackagePublic: load.PackagePublic{
		Dir: "fake/goroot/src/logos/a", ImportPath: "logos/a",
		Goroot: true, Standard: true,
	}}
	plan := &ejectPlan{provenance: map[string][]*load.Package{"logos/a": {a}}}
	unloadable := map[string]bool{"logos/b": true}
	dirs := ejectDiscoverDirs(plan, unloadable)
	want := filepath.Join("fake", "goroot", "src", "logos", "b")
	found := false
	for _, d := range dirs {
		if d == want {
			found = true
			break
		}
	}
	if !found {
		t.Errorf("discover dirs = %q, want unloadable dir %q", dirs, want)
	}
}

func TestRebaseAbsoluteReplaceTargets(t *testing.T) {
	root := t.TempDir()
	mainDir := filepath.Join(root, "main")
	outDir := filepath.Join(root, "out")
	for _, d := range []string{filepath.Join(mainDir, "testonly"), filepath.Join(outDir, "testonly")} {
		if err := os.MkdirAll(d, 0777); err != nil {
			t.Fatal(err)
		}
	}
	// A kept nested module carries its go.mod into the export; the
	// rebase only follows targets that hold one.
	for _, d := range []string{filepath.Join(mainDir, "testonly"), filepath.Join(outDir, "testonly")} {
		if err := os.WriteFile(filepath.Join(d, "go.mod"), []byte("module example.com/testonly\n\ngo 1.27\n"), 0666); err != nil {
			t.Fatal(err)
		}
	}
	absTarget := filepath.Join(mainDir, "testonly")
	mainMod := "module example.com/ejectabs\n\ngo 1.27\n\nrequire example.com/testonly v0.0.0\n\nreplace example.com/testonly => " + strconv.Quote(absTarget) + "\n"
	if err := os.WriteFile(filepath.Join(mainDir, "go.mod"), []byte(mainMod), 0666); err != nil {
		t.Fatal(err)
	}
	depDir := filepath.Join(root, "dep")
	if err := os.MkdirAll(depDir, 0777); err != nil {
		t.Fatal(err)
	}
	depMod := "module example.com/deptestdep\n\ngo 1.27\n\nrequire example.com/testonly v0.0.0\n\nreplace example.com/testonly => " + strconv.Quote(absTarget) + "\n"
	if err := os.WriteFile(filepath.Join(depDir, "go.mod"), []byte(depMod), 0666); err != nil {
		t.Fatal(err)
	}
	if keep := localReplaceDirs(mainDir); !keep["testonly"] {
		t.Errorf("localReplaceDirs = %v, want testonly kept", keep)
	}
	f := parseGoModFile(filepath.Join(mainDir, "go.mod"))
	rebaseLocalReplaces(f, mainDir, outDir, nil)
	if got := replacePath(f); got != "./testonly" {
		t.Errorf("main replace = %q, want %q", got, "./testonly")
	}
	g := parseGoModFile(filepath.Join(depDir, "go.mod"))
	plan := &ejectPlan{main: &ejectModule{dir: mainDir}}
	rebaseDepReplacesOnMain(g, map[string]string{}, plan, depDir, outDir)
	got := replacePath(g)
	if got == "" {
		t.Fatal("dep replace dropped")
	}
	if filepath.IsAbs(got) {
		t.Errorf("dep replace still absolute: %q", got)
	}
	if abs, err := filepath.Abs(filepath.Join(depDir, filepath.FromSlash(got))); err != nil || abs != filepath.Join(outDir, "testonly") {
		t.Errorf("dep replace = %q, resolves to %v, want %v", got, abs, filepath.Join(outDir, "testonly"))
	}
}

func TestLocalReplaceThroughLinkedRoot(t *testing.T) {
	root := t.TempDir()
	realDir := filepath.Join(root, "real")
	linkDir := filepath.Join(root, "linked")
	outDir := filepath.Join(root, "out")
	for _, d := range []string{filepath.Join(realDir, "testonly"), filepath.Join(outDir, "testonly")} {
		if err := os.MkdirAll(d, 0777); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(d, "go.mod"), []byte("module example.com/testonly\n\ngo 1.27\n"), 0666); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Symlink(realDir, linkDir); err != nil {
		t.Skipf("symlink: %v", err)
	}
	for _, tc := range []struct{ name, mod, target string }{
		{"physical root, linked target", realDir, filepath.Join(linkDir, "testonly")},
		{"linked root, physical target", linkDir, filepath.Join(realDir, "testonly")},
	} {
		gomod := "module example.com/m\n\ngo 1.27\n\nrequire example.com/testonly v0.0.0\n\nreplace example.com/testonly => " + strconv.Quote(tc.target) + "\n"
		if err := os.WriteFile(filepath.Join(realDir, "go.mod"), []byte(gomod), 0666); err != nil {
			t.Fatal(err)
		}
		if keep := localReplaceDirs(tc.mod); !keep["testonly"] {
			t.Errorf("%s: localReplaceDirs = %v, want testonly kept", tc.name, keep)
		}
		f := parseGoModFile(filepath.Join(tc.mod, "go.mod"))
		rebaseLocalReplaces(f, tc.mod, outDir, nil)
		if got := replacePath(f); got != "./testonly" {
			t.Errorf("%s: replace = %q, want %q", tc.name, got, "./testonly")
		}
	}
}

func TestCopyPackageLinkFilesExclusions(t *testing.T) {
	modDir, dstDir := t.TempDir(), t.TempDir()
	implDir := filepath.Join(modDir, "impl")
	for name, data := range map[string]string{
		"go.mod":                 "module example.com/app\n\ngo 1.27\n",
		"impl/data.txt":          "data\n",
		"impl/sub/data.txt":      "sub\n",
		"impl/nested/go.mod":     "module example.com/nested\n\ngo 1.27\n",
		"impl/nested/data.txt":   "nested\n",
		"impl/export/data.txt":   "output\n",
		"impl/.private/data.txt": "private\n",
	} {
		path := filepath.Join(modDir, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(path), 0777); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(data), 0666); err != nil {
			t.Fatal(err)
		}
	}
	aliasDir := filepath.Join(modDir, "alias")
	if err := os.Symlink(implDir, aliasDir); err != nil {
		t.Skipf("symlink: %v", err)
	}
	p := &load.Package{PackagePublic: load.PackagePublic{
		ImportPath: "example.com/app/alias",
		Dir:        aliasDir,
		Module:     &modinfo.ModulePublic{Path: "example.com/app", Main: true, Dir: modDir},
	}}
	copyPackageLinkFiles(p, modDir, dstDir, filepath.Join(aliasDir, "export"), filepath.Join(implDir, ".private"))
	for _, name := range []string{"data.txt", "sub/data.txt"} {
		if _, err := os.Stat(filepath.Join(dstDir, "alias", filepath.FromSlash(name))); err != nil {
			t.Errorf("package file %s not copied: %v", name, err)
		}
	}
	for _, name := range []string{"nested", "export", ".private"} {
		if _, err := os.Lstat(filepath.Join(dstDir, "alias", name)); !os.IsNotExist(err) {
			t.Errorf("excluded directory %s copied: %v", name, err)
		}
	}
}

func replacePath(f *modfile.File) string {
	for _, r := range f.Replace {
		if r.Old.Path == "example.com/testonly" {
			return r.New.Path
		}
	}
	return ""
}

func TestCopyDataFileAvoidsSiblingAlias(t *testing.T) {
	srcDir := t.TempDir()
	dstDir := t.TempDir()
	sibling := "package p\n\nconst ejectedhttp = 1\n"
	if err := os.WriteFile(filepath.Join(srcDir, "sibling.go"), []byte(sibling), 0666); err != nil {
		t.Fatal(err)
	}
	caller := "package p\n\nimport \"net/http\"\n\nfunc enable(s *http.Server) {\n\ts.EnableHTTP2ExtendedConnect()\n}\n"
	if err := os.WriteFile(filepath.Join(srcDir, "caller.go"), []byte(caller), 0666); err != nil {
		t.Fatal(err)
	}
	dst := filepath.Join(dstDir, "caller.go")
	if _, err := copyDataFile(filepath.Join(srcDir, "caller.go"), dst, map[string]map[string]bool{}); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(dst)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(got), `ejectedhttp2 "github.com/gosuda/loGos/rt/logos/net/http"`) {
		t.Errorf("copied file does not avoid the sibling name:\n%s", got)
	}
	if !strings.Contains(string(got), `ejectedhttp2.RequireExtendedConnect("s", s)`) {
		t.Errorf("delegation does not use the reserved alias:\n%s", got)
	}
}

func TestRebaseLinkedReplaceWithoutCopiedManifest(t *testing.T) {
	root := t.TempDir()
	realDir := filepath.Join(root, "real")
	linkDir := filepath.Join(root, "linked")
	outDir := filepath.Join(root, "out")
	nestedDir := filepath.Join(realDir, "testonly")
	if err := os.MkdirAll(nestedDir, 0777); err != nil {
		t.Fatal(err)
	}
	manifest := []byte("module example.com/testonly\n\ngo 1.27\n")
	if err := os.WriteFile(filepath.Join(nestedDir, "manifest.mod"), manifest, 0666); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("manifest.mod", filepath.Join(nestedDir, "go.mod")); err != nil {
		t.Skipf("symlink: %v", err)
	}
	if err := os.Symlink(realDir, linkDir); err != nil {
		t.Skipf("symlink: %v", err)
	}
	absTarget := filepath.Join(linkDir, "testonly")
	mainMod := "module example.com/app\n\ngo 1.27\n\nrequire example.com/testonly v0.0.0\n\nreplace example.com/testonly => " + strconv.Quote(absTarget) + "\n"
	if err := os.WriteFile(filepath.Join(realDir, "go.mod"), []byte(mainMod), 0666); err != nil {
		t.Fatal(err)
	}
	copyModuleTree(realDir, outDir, nil)
	if _, err := os.Stat(filepath.Join(outDir, "testonly", "go.mod")); err == nil {
		t.Fatal("fixture copied the symlinked manifest")
	}
	f := parseGoModFile(filepath.Join(realDir, "go.mod"))
	rebaseLocalReplaces(f, realDir, outDir, nil)
	if got := replacePath(f); got != absTarget {
		t.Errorf("replace = %q, want original usable target %q", got, absTarget)
	}
}
