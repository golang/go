// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package syntax

import (
	"bytes"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestFormatLogosConstructsAndComments(t *testing.T) {
	const input = `//go:build linux

// Package demo exercises native LoGOs formatting.
package demo

// #include <stdlib.h>
import "C"

import (
"context"
"os" // stdlib os
)

type Shape interface {
Circle | Square
}

type Config struct : Shape {
Host const string = "localhost" // default host
Port int = 8080 // default port
Enabled bool ` + "`json:\"enabled\"`" + `
}

//logos:zeroalloc
const func add(a,b int) int {
return (a+b)*2
}

func Run(ctx context.Context, path string?, fallback string) (string, error) {
//logos:allow(slop::discarded_error)
errdefer cleanup()
scope defer trace()
defer closeIt()?
p := path ?? fallback
raw := os.ReadFile(p)?
msg := $"read {len(raw)} bytes from {p}"
fn := (x,y)=>x+y
_ = fn(1,2)
go group (ctx, limit=4) {
go {
_ = msg
}
}
res := switch len(raw) {
case 0 => "empty"
default => msg
}
return res, nil
}
`

	out, err := FormatLogos("demo.lgo", []byte(input))
	if err != nil {
		t.Fatalf("FormatLogos failed: %v", err)
	}
	got := string(out)

	for _, wantSub := range []string{
		"//go:build linux\n\n// Package demo exercises native LoGOs formatting.\npackage demo\n",
		"// #include <stdlib.h>\nimport \"C\"\n",
		"Host    const string = \"localhost\" // default host\n",
		"Port    int = 8080",
		"// default port\n",
		"\treturn (a + b) * 2\n",
		"\t//logos:allow(slop::discarded_error)\n\terrdefer cleanup()\n",
		"\tscope defer trace()\n",
		"\tdefer closeIt()?\n",
		"\tp := path ?? fallback\n",
		"\traw := os.ReadFile(p)?\n",
		"\tmsg := $\"read {len(raw)} bytes from {p}\"\n",
		"\tfn := (x, y) => x + y\n",
		"\tgo group (ctx, limit = 4) {\n\t\tgo {\n\t\t\t_ = msg\n\t\t}\n\t}\n",
		"\tres := switch len(raw) {\n\t\tcase 0 => \"empty\"\n\t\tdefault => msg\n\t}\n",
	} {
		if !strings.Contains(got, wantSub) {
			t.Errorf("formatted output missing %q:\n%s", wantSub, got)
		}
	}

	again, err := FormatLogos("demo.lgo", out)
	if err != nil {
		t.Fatalf("second FormatLogos failed: %v", err)
	}
	if !bytes.Equal(out, again) {
		t.Fatalf("FormatLogos is not idempotent:\nfirst:\n%s\nsecond:\n%s", out, again)
	}
}

func TestFormatLogosPreservesMultilineLiteralsAndCommentTabs(t *testing.T) {
	input := "package demo\n\n" +
		"/* block header\n   \n\tindented detail */\n" +
		"// vertical\vtab\n" +
		"//logos:sizeof\tBox\n" +
		"const boxSize = 8\n\n" +
		"type Box struct {\n" +
		"\t//logos:guardedby\tmu\n" +
		"\tval int64\n" +
		"}\n\n" +
		"func Render(name string) string {\n" +
		"\traw := `first\n   \n\tthird`\n" +
		"\tinterp := $\"hello {`first\n   \n\tthird`} end\"\n" +
		"\treturn raw + interp\n" +
		"}\n"

	out, err := FormatLogos("literals.lgo", []byte(input))
	if err != nil {
		t.Fatalf("FormatLogos failed: %v", err)
	}
	if bytes.IndexByte(out, 0xff) >= 0 {
		t.Fatalf("FormatLogos leaked tabwriter.Escape (0xff) bytes:\n%q", out)
	}
	got := string(out)
	for _, want := range []string{
		"/* block header\n   \n\tindented detail */",
		"//logos:sizeof\tBox\n",
		"\t//logos:guardedby\tmu\n",
		"`first\n   \n\tthird`",
		"// vertical\vtab\n",
		"$\"hello {`first\n   \n\tthird`} end\"",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("formatted output missing verbatim %q:\n%s", want, got)
		}
	}

	again, err := FormatLogos("literals.lgo", out)
	if err != nil {
		t.Fatalf("second FormatLogos failed: %v", err)
	}
	if !bytes.Equal(out, again) {
		t.Fatalf("FormatLogos is not idempotent on multiline literals:\nfirst:\n%s\nsecond:\n%s", out, again)
	}
}

func TestFormatLogosRejectsSyntaxErrors(t *testing.T) {
	if out, err := FormatLogos("bad.lgo", []byte("package p\nfunc f( {\n")); err == nil {
		t.Fatalf("FormatLogos accepted invalid source with output:\n%s", out)
	}
}

func TestFormatLogosStdlibCorpusIdempotent(t *testing.T) {
	roots := []string{
		filepath.Join("..", "..", "..", "..", "logos"),
		filepath.Join("..", "logos", "testdata", "hints"),
	}
	tested := 0
	for _, root := range roots {
		err := filepath.WalkDir(root, func(path string, d fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				return walkErr
			}
			if d.IsDir() || filepath.Ext(path) != ".lgo" {
				return nil
			}
			src, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			var parseErr error
			if _, err := Parse(NewFileBase(path), bytes.NewReader(src), func(e error) {
				if parseErr == nil {
					parseErr = e
				}
			}, nil, LogosMode); err != nil || parseErr != nil {
				return nil // negative syntax fixture
			}
			tested++
			first, err := FormatLogos(path, src)
			if err != nil {
				t.Errorf("%s: first FormatLogos failed: %v", path, err)
				return nil
			}
			second, err := FormatLogos(path, first)
			if err != nil {
				t.Errorf("%s: second FormatLogos failed: %v\nformatted:\n%s", path, err, first)
				return nil
			}
			if !bytes.Equal(first, second) {
				t.Errorf("%s: FormatLogos not idempotent:\n--- first ---\n%s\n--- second ---\n%s", path, first, second)
			}
			return nil
		})
		if err != nil {
			t.Fatalf("walking %s: %v", root, err)
		}
	}
	if tested == 0 {
		t.Fatal("found zero .lgo files in stdlib corpus")
	}
}
