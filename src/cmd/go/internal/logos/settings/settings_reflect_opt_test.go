// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package settings

import "testing"

func TestReflectOptResolution(t *testing.T) {
	defaultRoot := logosModule(t, "")
	optOutRoot := logosModule(t, "[build]\nreflect_opt = false\n")
	optInRoot := logosModule(t, "[build]\nreflect_opt = true\n")

	tests := []struct {
		name  string
		root  string
		flags Flags
		want  bool
	}{
		{"plainGoBaseline", defaultRoot, Flags{Logos: false}, false},
		{"plainGoOs", defaultRoot, Flags{Logos: false, Opt: "s", OptSet: true}, false},
		{"logosDefaultO2", defaultRoot, Flags{Logos: true}, true},
		{"logosO3", defaultRoot, Flags{Logos: true, Opt: "3", OptSet: true}, true},
		{"logosOs", defaultRoot, Flags{Logos: true, Opt: "s", OptSet: true}, true},
		{"logosO1DefaultOff", defaultRoot, Flags{Logos: true, Opt: "1", OptSet: true}, false},
		{"logosO0DefaultOff", defaultRoot, Flags{Logos: true, Opt: "0", OptSet: true}, false},
		{"logosOptOutAtO2", optOutRoot, Flags{Logos: true}, false},
		{"logosOptOutAtOs", optOutRoot, Flags{Logos: true, Opt: "s", OptSet: true}, false},
		{"logosExplicitOptInAtO1", optInRoot, Flags{Logos: true, Opt: "1", OptSet: true}, true},
		{"logosExplicitOptInAtO0StaysOff", optInRoot, Flags{Logos: true, Opt: "0", OptSet: true}, false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			s, err := Load(tc.root, tc.flags)
			if err != nil {
				t.Fatalf("Load error: %v", err)
			}
			if s.ReflectOpt != tc.want {
				t.Errorf("Settings.ReflectOpt = %v, want %v (OptLevel=%q)", s.ReflectOpt, tc.want, s.OptLevel)
			}
		})
	}
}
