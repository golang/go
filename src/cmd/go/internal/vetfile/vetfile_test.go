// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package vetfile

import (
	"errors"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"cmd/go/internal/cfg"

	"golang.org/x/mod/modfile"
)

func TestParseDecl(t *testing.T) {
	for _, test := range []struct {
		text string // a go.vet file containing (at most) one declaration
		want string // formatted first decl (or "" if empty) on success; or substring of expected error
	}{
		// successful single declarations
		{text: "enable . example.com/c.A", want: "enable . example.com/c.A"},
		{text: "enable ./... example.com/c.A", want: "enable ./... example.com/c.A"},
		{text: "enable importers example.com/c.A", want: "enable importers example.com/c.A"},
		{text: "enable\t.\texample.com/c.A", want: "enable . example.com/c.A"},
		{text: "disable . example.com/c.A", want: "disable . example.com/c.A"},
		{text: "disable ./... example.com/c.A", want: "disable ./... example.com/c.A"},
		{text: "enable . example.com/c.Suite[*]", want: "enable . example.com/c.Suite[*]"},
		{text: "enable . example.com/c.Suite[A,B]", want: "enable . example.com/c.Suite[A,B]"},
		{text: "enable . example.com/c.Suite [A, B]", want: "enable . example.com/c.Suite[A,B]"},
		{text: "disable . example.com/c.Suite[A]", want: "disable . example.com/c.Suite[A]"},
		{text: "enable . fmt/internal/x.A", want: "enable . fmt/internal/x.A"},
		{text: "enable . example.com/a.b/c.A", want: "enable . example.com/a.b/c.A"},
		{text: "enable . example.com/c.A // comment", want: "enable . example.com/c.A"},
		{text: "enable (\n\t. example.com/c.A\n)", want: "enable . example.com/c.A"},
		{text: `disable . "printf"`, want: "disable . \"printf\""},
		{text: "disable . `printf`", want: "disable . \"printf\""},
		{text: `disable ./... "printf"`, want: "disable ./... \"printf\""},
		{text: "enable . example.com/c.S[A] ", want: "enable . example.com/c.S[A]"},

		// empty files
		{text: "// enable . example.com/c.A", want: ""},
		{text: "", want: ""},

		// errors
		{text: "enable", want: "malformed enable declaration"},
		{text: "enable .", want: "malformed enable declaration: want scope and reference"},
		{text: "enable . a.B c", want: `malformed enable declaration: extra operand "c"`},
		{text: "disable", want: "malformed disable declaration"},
		{text: "enable everywhere example.com/c.A", want: `invalid scope "everywhere" in enable declaration`},
		{text: "enable .. example.com/c.A", want: `invalid scope ".." in enable declaration`},
		{text: "disable importers example.com/c.A", want: `disable does not accept scope "importers"`},
		{text: "disable everywhere example.com/c.A", want: `invalid scope "everywhere" in disable declaration`},
		{text: "enable . A", want: "want qualified name pkgpath.Var"},
		{text: `enable . "printf"`, want: "analyzer names may be used only in disable"},
		{text: `enable importers "printf"`, want: "analyzer names may be used only in disable"},
		{text: `disable importers "printf"`, want: `disable does not accept scope "importers"`},
		{text: "disable . printf[A]", want: "want qualified name pkgpath.Var"},
		{text: "disable . print-f", want: "want qualified name pkgpath.Var"},
		{text: "disable . printf", want: `want qualified name pkgpath.Var (to disable analyzers by name, quote it: "printf")`},
		{text: `disable . "print-f"`, want: "not an identifier"},
		{text: `disable . "printf"[A]`, want: "want a quoted identifier"},
		{text: "enable . .A", want: "empty package path"},
		{text: "enable . example.com/c.a", want: `"a" is not an exported identifier`},
		{text: "enable . example.com/c.", want: `"" is not an exported identifier`},
		{text: "enable . example.com/c.A-B", want: `"A-B" is not an exported identifier`},
		{text: "enable . example.com/c.S[", want: "missing ']'"},
		{text: "enable . example.com/c.S[A", want: "missing ']'"},
		{text: "enable . example.com/c.S[]", want: "empty member name"},
		{text: "enable . example.com/c.S[A,]", want: "empty member name"},
		{text: "enable . example.com/c.S[,A]", want: "empty member name"},
		{text: "enable . example.com/c.S[A,,B]", want: "empty member name"},
		{text: "enable . example.com/c.S[A,A]", want: `duplicate member name "A"`},
		{text: "enable . example.com/c.S[A,*]", want: `invalid member name "*"`},
		{text: "enable . example.com/c.S[1]", want: `invalid member name "1"`},
		{text: "enable . example.com/c.S[A]x", want: "missing ']'"},
		{text: "enable . example com/c.A", want: "malformed enable declaration"},
		{text: "enable . /abs.A", want: "invalid reference"},
		{text: `enable . "example.com/c.A"`, want: "invalid reference"},
		{text: "enabler . example.com/c.A", want: "unknown directive: enabler"},
		{text: "frobnicate (\n\t. example.com/c.A\n)", want: "unknown block type: frobnicate"},
		{text: "enable . example.com/c.A /* comment */", want: "mod files must use // comments"},
	} {
		file, err := Parse("go.vet", []byte(test.text))
		if err != nil {
			got := err.Error()
			if !strings.Contains(got, test.want) {
				t.Errorf("Parse(%q) = %#q, want substring %q", test.text, got, test.want)
			}
			continue
		}
		if len(file.Decls) != 1 {
			if test.want != "" {
				t.Errorf("Parse(%q) returned %d declarations (want 1)", test.text, len(file.Decls))
			}
			continue
		}
		got := file.Decls[0].String()
		if got != test.want {
			t.Errorf("Parse(%q) = %#q, want %#q", test.text, got, test.want)
		}
	}
}

func TestParse(t *testing.T) {
	const src = `// Analyzers for this tree.

enable . example.com/c.A
// A doc comment.
disable ./... example.com/c.S[X]

enable (
	importers example.com/c.B
	./...     example.com/c.C // suffix comment
)
`
	f, err := Parse("dir/go.vet", []byte(src))
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, d := range f.Decls {
		got = append(got, d.Position()+" "+d.String())
	}
	want := []string{
		"dir/go.vet:3:1 enable . example.com/c.A",
		"dir/go.vet:5:1 disable ./... example.com/c.S[X]",
		"dir/go.vet:8:2 enable importers example.com/c.B",
		"dir/go.vet:9:2 enable ./... example.com/c.C",
	}
	if !slices.Equal(got, want) {
		t.Errorf("references = %q, want %q", got, want)
	}
}

// TestParseErrors checks that any invalid declaration causes Parse
// to fail, reporting every one.
func TestParseErrors(t *testing.T) {
	const src = `enable . example.com/c.A
enable bad example.com/c.A
enable (
	. example.com/c.b
)
`
	f, err := Parse("dir/go.vet", []byte(src))
	if f != nil {
		t.Errorf("Parse returned a File (%d decls) despite errors", len(f.Decls))
	}
	list, ok := errors.AsType[modfile.ErrorList](err)
	if !ok {
		t.Fatalf("Parse error = %v (%T), want modfile.ErrorList", err, err)
	}
	var got []string
	for _, e := range list {
		got = append(got, e.Error())
	}
	want := []string{
		`dir/go.vet:2: invalid scope "bad" in enable declaration (want ., ./..., or importers)`,
		`dir/go.vet:4:2: invalid reference "example.com/c.b": "b" is not an exported identifier`,
	}
	if !slices.Equal(got, want) {
		t.Errorf("errors = %q, want %q", got, want)
	}
}

func TestEnclosingDirs(t *testing.T) {
	// Directories beneath $GOROOT/src are relative to cfg.GOROOTsrc.
	fromSlash := func(dir string) string {
		if rest, ok := strings.CutPrefix(dir, "$GOROOT/src"); ok {
			return filepath.Join(cfg.GOROOTsrc, filepath.FromSlash(rest))
		}
		return filepath.FromSlash(dir)
	}
	for _, test := range []struct {
		pkgdir, pkgPath, modPath string
		want                     []string // "dir=path"
	}{
		{"/m", "example.com/m", "example.com/m", []string{"/m=example.com/m"}},
		{"/m/a/b", "example.com/m/a/b", "example.com/m", []string{"/m/a/b=example.com/m/a/b", "/m/a=example.com/m/a", "/m=example.com/m"}},
		{"/gopath/pkg/mod/example.com/m@v1.0.0/a", "example.com/m/a", "example.com/m", []string{"/gopath/pkg/mod/example.com/m@v1.0.0/a=example.com/m/a", "/gopath/pkg/mod/example.com/m@v1.0.0=example.com/m"}},
		{"/m/a/testdata/b", "example.com/m/a/testdata/b", "example.com/m", []string{"/m/a/testdata/b=example.com/m/a/testdata/b", "/m/a/testdata=example.com/m/a/testdata"}},
		{"/m/_x/b", "example.com/m/_x/b", "example.com/m", []string{"/m/_x/b=example.com/m/_x/b", "/m/_x=example.com/m/_x"}},
		{"/w/vendor/example.com/m/a", "example.com/m/a", "example.com/m", []string{"/w/vendor/example.com/m/a=example.com/m/a", "/w/vendor/example.com/m=example.com/m"}},
		{"/w/vendor/example.com/m/a", "example.com/w/vendor/example.com/m/a", "example.com/w", []string{"/w/vendor/example.com/m/a=example.com/w/vendor/example.com/m/a", "/w/vendor/example.com/m=example.com/w/vendor/example.com/m", "/w/vendor/example.com=example.com/w/vendor/example.com", "/w/vendor=example.com/w/vendor"}},
		{"$GOROOT/src/fmt", "fmt", "", []string{"$GOROOT/src/fmt=fmt", "$GOROOT/src="}},
		{"$GOROOT/src/fmt", "fmt", "std", []string{"$GOROOT/src/fmt=fmt", "$GOROOT/src="}}, // std is the main module
		{"$GOROOT/src/a/testdata/b", "a/testdata/b", "", []string{"$GOROOT/src/a/testdata/b=a/testdata/b", "$GOROOT/src/a/testdata=a/testdata"}},
		{"$GOROOT/src/cmd/go/internal/load", "cmd/go/internal/load", "", []string{"$GOROOT/src/cmd/go/internal/load=cmd/go/internal/load", "$GOROOT/src/cmd/go/internal=cmd/go/internal", "$GOROOT/src/cmd/go=cmd/go", "$GOROOT/src/cmd=cmd"}},
		// Vendored packages of std and cmd, like those of any module,
		// are not subject to the declarations above the vendor directory.
		{"$GOROOT/src/vendor/golang.org/x/a", "vendor/golang.org/x/a", "", []string{"$GOROOT/src/vendor/golang.org/x/a=vendor/golang.org/x/a", "$GOROOT/src/vendor/golang.org/x=vendor/golang.org/x", "$GOROOT/src/vendor/golang.org=vendor/golang.org", "$GOROOT/src/vendor=vendor"}},
		{"$GOROOT/src/cmd/vendor/golang.org/x/mod/a", "cmd/vendor/golang.org/x/mod/a", "", []string{"$GOROOT/src/cmd/vendor/golang.org/x/mod/a=cmd/vendor/golang.org/x/mod/a", "$GOROOT/src/cmd/vendor/golang.org/x/mod=cmd/vendor/golang.org/x/mod", "$GOROOT/src/cmd/vendor/golang.org/x=cmd/vendor/golang.org/x", "$GOROOT/src/cmd/vendor/golang.org=cmd/vendor/golang.org", "$GOROOT/src/cmd/vendor=cmd/vendor"}}, // cmd is not the main module
		{"$GOROOT/src/cmd/vendor/golang.org/x/mod/a", "golang.org/x/mod/a", "golang.org/x/mod", []string{"$GOROOT/src/cmd/vendor/golang.org/x/mod/a=golang.org/x/mod/a", "$GOROOT/src/cmd/vendor/golang.org/x/mod=golang.org/x/mod"}},                                                                                                                                                                                 // cmd is the main module
		{"/m/a", "example.com/mx/a", "example.com/m", nil}, // not within module
		{"/m", "example.com/m", "", nil},                   // no module
		{"/m", "m", "", nil},                               // no module (standard-looking path outside GOROOT)
	} {
		var want []string
		for _, d := range test.want {
			dir, path, _ := strings.Cut(d, "=")
			want = append(want, fromSlash(dir)+"="+path)
		}
		var got []string
		for dir, path := range EnclosingDirs(fromSlash(test.pkgdir), test.pkgPath, test.modPath) {
			got = append(got, dir+"="+path)
		}
		if !slices.Equal(got, want) {
			t.Errorf("EnclosingDirs(%q, %q, %q) = %q, want %q", test.pkgdir, test.pkgPath, test.modPath, got, want)
		}
	}
}

func TestInStd(t *testing.T) {
	// Directories beneath $GOROOT/src are relative to cfg.GOROOTsrc.
	fromSlash := func(dir string) string {
		if rest, ok := strings.CutPrefix(dir, "$GOROOT/src"); ok {
			return filepath.Join(cfg.GOROOTsrc, filepath.FromSlash(rest))
		}
		return filepath.FromSlash(dir)
	}
	for _, test := range []struct {
		pkgdir, pkgPath string
		want            bool
	}{
		{"$GOROOT/src/fmt", "fmt", true},
		{"$GOROOT/src/cmd/go", "cmd/go", true},
		{"$GOROOT/src/vendor/golang.org/x/net/dns", "vendor/golang.org/x/net/dns", true},
		{"$GOROOT/src/cmd/vendor/golang.org/x/mod/a", "cmd/vendor/golang.org/x/mod/a", true}, // cmd is not the main module
		{"$GOROOT/src/cmd/vendor/golang.org/x/mod/a", "golang.org/x/mod/a", false},           // cmd is the main module
		{"/m/a", "m/a", false}, // dot-free main module
		{"/m/a", "example.com/m/a", false},
	} {
		if got := InStd(fromSlash(test.pkgdir), test.pkgPath); got != test.want {
			t.Errorf("InStd(%q, %q) = %t, want %t", test.pkgdir, test.pkgPath, got, test.want)
		}
	}
}

func TestVisible(t *testing.T) {
	for _, test := range []struct {
		from    string
		fromStd bool
		pkg     string
		want    bool
	}{
		{"example.com/m/x", false, "example.com/c", true},                        // not internal
		{"example.com/m", false, "example.com/m/internal/c", true},               // parent itself
		{"example.com/m/x/y", false, "example.com/m/internal/c", true},           // beneath parent
		{"example.com/mx", false, "example.com/m/internal/c", false},             // not a path prefix
		{"example.com/other", false, "example.com/m/internal/c", false},          // elsewhere
		{"example.com/m/p/q", false, "example.com/m/p/internal", true},           // .../internal
		{"example.com/m/q", false, "example.com/m/p/internal", false},            //
		{"example.com/m/p", false, "example.com/m/internal/a/internal/b", false}, // final internal governs
		{"example.com/m/internal/a/x", false, "example.com/m/internal/a/internal/b", true},
		{"fmt", true, "internal/vet/printf", true},             // std top-level internal, from std
		{"", true, "internal/vet/printf", true},                // GOROOT/src itself
		{"example.com/m", false, "internal/vet/printf", false}, // ...from user code
		{"fmt", true, "fmt/internal/zz", true},                 //
		{"log", true, "fmt/internal/zz", false},                // std, but outside fmt
		{"cmd/go", true, "cmd/internal/x", true},               //
		{"fmt", true, "cmd/internal/x", false},                 //
		{"fmt", true, "internal", true},                        // top-level internal itself
		{"example.com/m", false, "internal", false},            //
	} {
		if got := Visible(test.from, test.fromStd, test.pkg); got != test.want {
			t.Errorf("Visible(%q, %t, %q) = %t, want %t", test.from, test.fromStd, test.pkg, got, test.want)
		}
	}
}
