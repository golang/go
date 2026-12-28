// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package settings

import (
	"fmt"
	"strings"
	"testing"
)

func TestO2OptimizationScope(t *testing.T) {
	empty := logosModule(t, "")
	o2Toml := logosModule(t, "[build]\nopt_level = \"O2\"\n")
	o3Toml := logosModule(t, "[build]\nopt_level = \"O3\"\n")

	for _, logos := range []bool{false, true} {
		for _, level := range []string{"", "0", "1", "2", "3", "s"} {
			t.Run(fmt.Sprintf("logos=%t/level=%s", logos, level), func(t *testing.T) {
				s, err := Load(empty, Flags{Logos: logos, Opt: level})
				if err != nil {
					t.Fatal(err)
				}
				joined := strings.Join(s.Gcflags, " ")
				wantO2 := level == "2" || (logos && level == "")
				if got := strings.Contains(joined, "logoso2=1"); got != wantO2 {
					t.Fatalf("flags = %q: logoso2=1 = %t, want %t", s.Gcflags, got, wantO2)
				}
				if got := strings.Contains(joined, "logosopt=1"); got != (level == "3") {
					t.Fatalf("flags = %q: logosopt=1 = %t, want %t", s.Gcflags, got, level == "3")
				}
			})
		}
	}

	for _, tc := range []struct {
		name   string
		dir    string
		flags  Flags
		wantO2 bool
	}{
		{"logos_o2_toml", o2Toml, Flags{Logos: true}, true},
		{"plain_go_ignores_o2_toml", o2Toml, Flags{}, false},
		{"logos_o3_toml_override_to_o2", o3Toml, Flags{Logos: true, Opt: "2"}, true},
		{"logos_o2_toml_override_to_o1", o2Toml, Flags{Logos: true, Opt: "1"}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, err := Load(tc.dir, tc.flags)
			if err != nil {
				t.Fatal(err)
			}
			joined := strings.Join(s.Gcflags, " ")
			if got := strings.Contains(joined, "logoso2=1"); got != tc.wantO2 {
				t.Fatalf("flags = %q: logoso2=1 = %t, want %t", s.Gcflags, got, tc.wantO2)
			}
		})
	}
}
