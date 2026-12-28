// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package config

import (
	"strings"
	"testing"
)

func TestBuildStripKeyParseAndFormat(t *testing.T) {
	for _, mode := range []string{"auto", "none", "debug", "symbols", "compact", "all"} {
		src := "[build]\nstrip = \"" + mode + "\"\n"
		f, err := Parse("logos.toml", []byte(src))
		if err != nil {
			t.Fatalf("Parse(%q) failed: %v", mode, err)
		}
		if f.Build.Strip != mode {
			t.Fatalf("Build.Strip = %q, want %q", f.Build.Strip, mode)
		}
		out := string(f.Format())
		if mode == "auto" {
			if strings.Contains(out, "strip =") {
				t.Fatalf("Format() should omit default strip = auto, got:\n%s", out)
			}
			continue
		}
		rt, err := Parse("logos.toml", []byte(out))
		if err != nil {
			t.Fatalf("round-trip Parse(%q) failed: %v", mode, err)
		}
		if rt.Build.Strip != mode {
			t.Fatalf("round-trip Build.Strip = %q, want %q", rt.Build.Strip, mode)
		}
	}

	_, err := Parse("logos.toml", []byte("[build]\nstrip = \"bogus\"\n"))
	if err == nil || !strings.Contains(err.Error(), "strip must be one of auto, none, debug, symbols, compact, all") {
		t.Fatalf("expected strip enum diagnostic, got: %v", err)
	}
}
