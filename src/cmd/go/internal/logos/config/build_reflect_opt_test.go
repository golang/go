// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package config

import (
	"strings"
	"testing"
)

func TestBuildReflectOptKey(t *testing.T) {
	tests := []struct {
		name    string
		src     string
		wantNil bool
		want    bool
	}{
		{"absent", "[build]\ncgo = \"forbid\"\n", true, true},
		{"noBuildTable", "", true, true},
		{"true", "[build]\nreflect_opt = true\n", false, true},
		{"false", "[build]\nreflect_opt = false\n", false, false},
		{"commentAfter", "[build]\nreflect_opt = false # opt out\n", false, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f, err := Parse("logos.toml", []byte(tt.src))
			if err != nil {
				t.Fatalf("Parse error: %v", err)
			}
			if (f.Build.ReflectOpt == nil) != tt.wantNil {
				t.Fatalf("Build.ReflectOpt nil = %v, want nil %v", f.Build.ReflectOpt == nil, tt.wantNil)
			}
			eff := f.Build.ReflectOpt == nil || *f.Build.ReflectOpt
			if eff != tt.want {
				t.Errorf("effective Build.ReflectOpt = %v, want %v", eff, tt.want)
			}
			out := f.Format()
			g, err := Parse("logos.toml", out)
			if err != nil {
				t.Fatalf("Parse of Format output: %v", err)
			}
			if (g.Build.ReflectOpt == nil) != tt.wantNil {
				t.Fatalf("round trip Build.ReflectOpt nil = %v, want nil %v", g.Build.ReflectOpt == nil, tt.wantNil)
			}
			eff2 := g.Build.ReflectOpt == nil || *g.Build.ReflectOpt
			if eff2 != tt.want {
				t.Errorf("round trip effective Build.ReflectOpt = %v, want %v", eff2, tt.want)
			}
		})
	}
}

func TestBuildReflectOptKeyErrors(t *testing.T) {
	tests := []struct {
		name string
		src  string
		want string
	}{
		{"bareYes", "[build]\nreflect_opt = yes\n", `logos.toml:2:15: want boolean for key "reflect_opt"`},
		{"string", "[build]\nreflect_opt = \"true\"\n", `want boolean for key "reflect_opt"`},
		{"integer", "[build]\nreflect_opt = 1\n", `want boolean for key "reflect_opt"`},
		{"wrongTable", "[project]\nreflect_opt = true\n", `unknown key "reflect_opt"`},
		{"duplicate", "[build]\nreflect_opt = true\nreflect_opt = false\n", `duplicate key "reflect_opt"`},
	}
	for _, tt := range tests {
		_, err := Parse("logos.toml", []byte(tt.src))
		if err == nil {
			t.Errorf("%s: Parse accepted %q", tt.name, tt.src)
			continue
		}
		if !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: error %q does not contain %q", tt.name, err.Error(), tt.want)
		}
	}
}
