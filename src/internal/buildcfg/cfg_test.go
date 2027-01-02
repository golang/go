// Copyright 2021 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package buildcfg

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestConfigFlags(t *testing.T) {
	os.Setenv("GOAMD64", "v1")
	if goamd64() != 1 {
		t.Errorf("Wrong parsing of GOAMD64=v1")
	}
	os.Setenv("GOAMD64", "v4")
	if goamd64() != 4 {
		t.Errorf("Wrong parsing of GOAMD64=v4")
	}
	Error = nil
	os.Setenv("GOAMD64", "1")
	if goamd64(); Error == nil {
		t.Errorf("Wrong parsing of GOAMD64=1")
	}

	os.Setenv("GORISCV64", "rva20u64")
	if goriscv64() != 20 {
		t.Errorf("Wrong parsing of RISCV64=rva20u64")
	}
	os.Setenv("GORISCV64", "rva22u64")
	if goriscv64() != 22 {
		t.Errorf("Wrong parsing of RISCV64=rva22u64")
	}
	os.Setenv("GORISCV64", "rva23u64")
	if goriscv64() != 23 {
		t.Errorf("Wrong parsing of RISCV64=rva23u64")
	}
	Error = nil
	os.Setenv("GORISCV64", "rva22")
	if _ = goriscv64(); Error == nil {
		t.Errorf("Wrong parsing of RISCV64=rva22")
	}
	Error = nil
	os.Setenv("GOARM64", "v7.0")
	if _ = goarm64(); Error == nil {
		t.Errorf("Wrong parsing of GOARM64=7.0")
	}
	Error = nil
	os.Setenv("GOARM64", "8.0")
	if _ = goarm64(); Error == nil {
		t.Errorf("Wrong parsing of GOARM64=8.0")
	}
	Error = nil
	os.Setenv("GOARM64", "v8.0,lsb")
	if _ = goarm64(); Error == nil {
		t.Errorf("Wrong parsing of GOARM64=v8.0,lsb")
	}
	os.Setenv("GOARM64", "v8.0,lse")
	if goarm64().Version != "v8.0" || goarm64().LSE != true || goarm64().Crypto != false {
		t.Errorf("Wrong parsing of GOARM64=v8.0,lse")
	}
	os.Setenv("GOARM64", "v8.0,crypto")
	if goarm64().Version != "v8.0" || goarm64().LSE != false || goarm64().Crypto != true {
		t.Errorf("Wrong parsing of GOARM64=v8.0,crypto")
	}
	os.Setenv("GOARM64", "v8.0,crypto,lse")
	if goarm64().Version != "v8.0" || goarm64().LSE != true || goarm64().Crypto != true {
		t.Errorf("Wrong parsing of GOARM64=v8.0,crypto,lse")
	}
	os.Setenv("GOARM64", "v8.0,lse,crypto")
	if goarm64().Version != "v8.0" || goarm64().LSE != true || goarm64().Crypto != true {
		t.Errorf("Wrong parsing of GOARM64=v8.0,lse,crypto")
	}
	os.Setenv("GOARM64", "v9.0")
	if goarm64().Version != "v9.0" || goarm64().LSE != true || goarm64().Crypto != false {
		t.Errorf("Wrong parsing of GOARM64=v9.0")
	}
	defer func(goarch string) { GOARCH = goarch }(GOARCH)
	GOARCH = "wasm"
	os.Setenv("GOWASM", "stackswitch")
	if !gowasm().StackSwitch {
		t.Errorf("Wrong parsing of GOWASM=stackswitch")
	}
	Error = nil
	os.Setenv("GOWASM", "invalid")
	if _ = gowasm(); Error == nil {
		t.Errorf("Wrong parsing of GOWASM=invalid")
	}
	GOARCH = "wasm32" // ignores GOWASM, but still checks it
	Error = nil
	os.Setenv("GOWASM", "stackswitch")
	if f := gowasm(); f != (GowasmFeatures{}) || Error != nil {
		t.Errorf("GOWASM=stackswitch on wasm32: got %+v, %v; want {}, nil", f, Error)
	}
	os.Setenv("GOWASM", "invalid")
	if _ = gowasm(); Error == nil {
		t.Errorf("Wrong parsing of GOWASM=invalid on wasm32")
	}
	Error = nil
}

func TestGoarm64FeaturesSupports(t *testing.T) {
	g, _ := ParseGoarm64("v9.3")

	if !g.Supports("v9.3") {
		t.Errorf("Wrong goarm64Features.Supports for v9.3, v9.3")
	}

	if g.Supports("v9.4") {
		t.Errorf("Wrong goarm64Features.Supports for v9.3, v9.4")
	}

	if !g.Supports("v8.8") {
		t.Errorf("Wrong goarm64Features.Supports for v9.3, v8.8")
	}

	if g.Supports("v8.9") {
		t.Errorf("Wrong goarm64Features.Supports for v9.3, v8.9")
	}

	if g.Supports(",lse") {
		t.Errorf("Wrong goarm64Features.Supports for v9.3, ,lse")
	}
}

func TestGogoarchTags(t *testing.T) {
	old_goarch := GOARCH
	old_goarm64 := GOARM64

	GOARCH = "arm64"

	os.Setenv("GOARM64", "v9.5")
	GOARM64 = goarm64()
	tags := gogoarchTags()
	want := []string{"arm64.v9.0", "arm64.v9.1", "arm64.v9.2", "arm64.v9.3", "arm64.v9.4", "arm64.v9.5",
		"arm64.v8.0", "arm64.v8.1", "arm64.v8.2", "arm64.v8.3", "arm64.v8.4", "arm64.v8.5", "arm64.v8.6", "arm64.v8.7", "arm64.v8.8", "arm64.v8.9"}
	if len(tags) != len(want) {
		t.Errorf("Wrong number of tags for GOARM64=v9.5")
	} else {
		for i, v := range tags {
			if v != want[i] {
				t.Error("Wrong tags for GOARM64=v9.5")
				break
			}
		}
	}

	GOARCH = old_goarch
	GOARM64 = old_goarm64

	// GogoarchTags uses its arguments, not the current configuration.
	for _, tt := range []struct {
		goarch, archEnv string
		want            []string
	}{
		{"amd64", "v3", []string{"amd64.v1", "amd64.v2", "amd64.v3"}},
		{"arm", "6", []string{"arm.5", "arm.6"}},
		{"arm", "7", []string{"arm.5", "arm.6", "arm.7"}},
		{"ppc64le", "power9", []string{"ppc64le.power8", "ppc64le.power9"}},
		{"riscv64", "rva22u64", []string{"riscv64.rva20u64", "riscv64.rva22u64"}},
	} {
		if got := GogoarchTags(tt.goarch, tt.archEnv); strings.Join(got, ",") != strings.Join(tt.want, ",") {
			t.Errorf("GogoarchTags(%s, %s) = %v, want %v", tt.goarch, tt.archEnv, got, tt.want)
		}
	}

	if got, want := GogoarchTags("wasm", "satconv,stackswitch"), []string{"wasm.satconv", "wasm.signext", "wasm.stackswitch"}; strings.Join(got, ",") != strings.Join(want, ",") {
		t.Errorf("GogoarchTags(wasm, satconv,stackswitch) = %v, want %v", got, want)
	}
	if got := GogoarchTags("wasm32", "satconv,stackswitch"); got != nil {
		t.Errorf("GogoarchTags(wasm32, satconv,stackswitch) = %v, want nil", got)
	}
}

func TestParseGowasm(t *testing.T) {
	tests := []struct {
		in      string
		want    GowasmFeatures
		wantErr string
	}{
		{"", GowasmFeatures{}, ""},
		{"stackswitch", GowasmFeatures{StackSwitch: true}, ""},
		{"satconv,stackswitch", GowasmFeatures{StackSwitch: true}, ""},
		{",stackswitch,", GowasmFeatures{StackSwitch: true}, ""},
		{"bogus", GowasmFeatures{}, `invalid GOWASM: no such feature "bogus"`},
		{"stackswitch,bogus", GowasmFeatures{StackSwitch: true}, `invalid GOWASM: no such feature "bogus"`},
		{"first,second", GowasmFeatures{}, `invalid GOWASM: no such feature "first"`},
	}
	for _, tt := range tests {
		got, err := ParseGowasm(tt.in)
		if got != tt.want {
			t.Errorf("ParseGowasm(%q) = %+v, want %+v", tt.in, got, tt.want)
		}
		if tt.wantErr == "" {
			if err != nil {
				t.Errorf("ParseGowasm(%q) unexpected error: %v", tt.in, err)
			}
		} else if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
			t.Errorf("ParseGowasm(%q) error = %v, want %q", tt.in, err, tt.wantErr)
		}
	}
}

var goodFIPS = []string{
	"v1.0.0",
	"v1.0.1",
	"v1.2.0",
	"v1.2.3",
}

var badFIPS = []string{
	"v1.0.0-fips",
	"v1.0.0+fips",
	"1.0.0",
	"x1.0.0",
}

func TestIsFIPSVersion(t *testing.T) {
	// good
	for _, s := range goodFIPS {
		if !isFIPSVersion(s) {
			t.Errorf("isFIPSVersion(%q) = false, want true", s)
		}
	}
	// truncated
	const v = "v1.2.3"
	for i := 0; i < len(v); i++ {
		if isFIPSVersion(v[:i]) {
			t.Errorf("isFIPSVersion(%q) = true, want false", v[:i])
		}
	}
	// bad
	for _, s := range badFIPS {
		if isFIPSVersion(s) {
			t.Errorf("isFIPSVersion(%q) = true, want false", s)
		}
	}
	// all snapshots and aliases in lib/fips140
	entries, err := os.ReadDir(filepath.Join(runtime.GOROOT(), "lib/fips140"))
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		name := e.Name()
		if v, ok := strings.CutSuffix(name, ".zip"); ok {
			t.Setenv("GOFIPS140", v)
			if Error = nil; gofips140() != v || Error != nil {
				t.Errorf("gofips140(%q): Error = %v", v, Error)
			}
		} else if v, ok := strings.CutSuffix(name, ".txt"); ok {
			t.Setenv("GOFIPS140", v)
			if Error = nil; gofips140() != v || Error != nil {
				t.Errorf("gofips140(%q): Error = %v", v, Error)
			}
		}
	}
}
