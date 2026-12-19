// Copyright 2018 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package imports

import (
	"bytes"
	"errors"
	"internal/testenv"
	"os"
	"path"
	"path/filepath"
	"strings"
	"testing"
)

func TestScan(t *testing.T) {
	testenv.MustHaveGoBuild(t)

	imports, testImports, err := ScanDir(filepath.Join(testenv.GOROOT(t), "src/cmd/go/internal/imports/testdata/test"), Tags())
	if err != nil {
		t.Fatal(err)
	}
	foundFmt := false
	for _, p := range imports {
		if p == "fmt" {
			foundFmt = true // test package imports fmt directly
		}
		if p == "encoding/binary" {
			// A dependency but not an import
			t.Errorf("testdata/test reported as importing encoding/binary but does not")
		}
		if p == "net/http" {
			// A test import but not an import
			t.Errorf("testdata/test reported as importing net/http but does not")
		}
	}
	if !foundFmt {
		t.Errorf("testdata/test missing import fmt (%q)", imports)
	}

	foundHTTP := false
	for _, p := range testImports {
		if p == "net/http" {
			foundHTTP = true
		}
		if p == "fmt" {
			// A package import but not a test import
			t.Errorf("testdata/test reported as test-importing fmt  but does not")
		}
	}
	if !foundHTTP {
		t.Errorf("testdata/test missing test import net/http (%q)", testImports)
	}
}
func TestScanDir(t *testing.T) {
	testenv.MustHaveGoBuild(t)

	dirs, err := os.ReadDir("testdata")
	if err != nil {
		t.Fatal(err)
	}
	for _, dir := range dirs {
		if !dir.IsDir() || strings.HasPrefix(dir.Name(), ".") {
			continue
		}
		t.Run(dir.Name(), func(t *testing.T) {
			tagsData, err := os.ReadFile(filepath.Join("testdata", dir.Name(), "tags.txt"))
			if err != nil {
				t.Fatalf("error reading tags: %v", err)
			}
			tags := make(map[string]bool)
			for _, t := range strings.Fields(string(tagsData)) {
				tags[t] = true
			}

			wantData, err := os.ReadFile(filepath.Join("testdata", dir.Name(), "want.txt"))
			if err != nil {
				t.Fatalf("error reading want: %v", err)
			}
			want := string(bytes.TrimSpace(wantData))

			imports, _, err := ScanDir(path.Join("testdata", dir.Name()), tags)
			if err != nil {
				t.Fatal(err)
			}
			got := strings.Join(imports, "\n")
			if got != want {
				t.Errorf("ScanDir: got imports:\n%s\n\nwant:\n%s", got, want)
			}
		})
	}
}

func TestScanDirDocumentation(t *testing.T) {
	t.Run("only_documentation", func(t *testing.T) {
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "doc.go"), []byte("package documentation\n"), 0644); err != nil {
			t.Fatal(err)
		}
		if _, _, err := ScanDir(dir, Tags()); !errors.Is(err, ErrNoGo) {
			t.Fatalf("ScanDir(only documentation) err = %v, want %v", err, ErrNoGo)
		}
	})

	t.Run("mixed_with_package", func(t *testing.T) {
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "doc.go"), []byte("package documentation\nimport \"net/http\"\n"), 0644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "a.go"), []byte("package p\nimport \"fmt\"\n"), 0644); err != nil {
			t.Fatal(err)
		}
		imps, _, err := ScanDir(dir, Tags())
		if err != nil {
			t.Fatalf("ScanDir(mixed) err = %v", err)
		}
		if got := strings.Join(imps, ","); got != "fmt" {
			t.Errorf("ScanDir(mixed) imports = %q, want %q", got, "fmt")
		}
	})

	t.Run("syntax_error", func(t *testing.T) {
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "doc.go"), []byte("package documentation\nimport (\n"), 0644); err != nil {
			t.Fatal(err)
		}
		if _, _, err := ScanDir(dir, Tags()); err != nil {
			t.Fatalf("ScanDir(syntax error) err = %v, want nil", err)
		}
	})

	t.Run("explicit_file", func(t *testing.T) {
		dir := t.TempDir()
		f := filepath.Join(dir, "doc.go")
		if err := os.WriteFile(f, []byte("package documentation\nimport \"fmt\"\n"), 0644); err != nil {
			t.Fatal(err)
		}
		imps, _, err := ScanFiles([]string{f}, Tags())
		if err != nil {
			t.Fatalf("ScanFiles(documentation) err = %v", err)
		}
		if got := strings.Join(imps, ","); got != "fmt" {
			t.Errorf("ScanFiles(documentation) imports = %q, want %q", got, "fmt")
		}
	})
}
