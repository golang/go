// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package config

import (
	"strings"
	"testing"
)

func TestBuildWasmControlsParseAndFormat(t *testing.T) {
	f, err := Parse("logos.toml", []byte("[build]\npreemptible_loops = false\nwasm_loader = false\n"))
	if err != nil {
		t.Fatalf("Parse failed: %v", err)
	}
	if f.Build.PreemptibleLoops == nil || *f.Build.PreemptibleLoops {
		t.Fatalf("PreemptibleLoops = %v, want false", f.Build.PreemptibleLoops)
	}
	if f.Build.WasmLoader == nil || *f.Build.WasmLoader {
		t.Fatalf("WasmLoader = %v, want false", f.Build.WasmLoader)
	}
	out := string(f.Format())
	if !strings.Contains(out, "preemptible_loops = false\n") || !strings.Contains(out, "wasm_loader = false\n") {
		t.Fatalf("Format omitted wasm build controls:\n%s", out)
	}
	rt, err := Parse("logos.toml", []byte(out))
	if err != nil {
		t.Fatalf("round-trip Parse failed: %v", err)
	}
	if rt.Build.PreemptibleLoops == nil || *rt.Build.PreemptibleLoops != false {
		t.Fatalf("round-trip PreemptibleLoops mismatch")
	}
	if rt.Build.WasmLoader == nil || *rt.Build.WasmLoader != false {
		t.Fatalf("round-trip WasmLoader mismatch")
	}
}

func TestBuildWasmDataPackAndSegOverheadParseAndFormat(t *testing.T) {
	f, err := Parse("logos.toml", []byte("[build]\nwasm_data_pack = false\nwasm_seg_overhead = 32\n"))
	if err != nil {
		t.Fatalf("Parse failed: %v", err)
	}
	if f.Build.WasmDataPack == nil || *f.Build.WasmDataPack {
		t.Fatalf("WasmDataPack = %v, want false", f.Build.WasmDataPack)
	}
	if f.Build.WasmSegOverhead == nil || *f.Build.WasmSegOverhead != 32 {
		t.Fatalf("WasmSegOverhead = %v, want 32", f.Build.WasmSegOverhead)
	}
	out := string(f.Format())
	if !strings.Contains(out, "wasm_data_pack = false\n") || !strings.Contains(out, "wasm_seg_overhead = 32\n") {
		t.Fatalf("Format omitted wasm data controls:\n%s", out)
	}
	rt, err := Parse("logos.toml", []byte(out))
	if err != nil {
		t.Fatalf("round-trip Parse failed: %v", err)
	}
	if rt.Build.WasmDataPack == nil || *rt.Build.WasmDataPack != false {
		t.Fatalf("round-trip WasmDataPack mismatch")
	}
	if rt.Build.WasmSegOverhead == nil || *rt.Build.WasmSegOverhead != 32 {
		t.Fatalf("round-trip WasmSegOverhead mismatch")
	}

	for _, bad := range []string{
		"[build]\nwasm_seg_overhead = 0\n",
		"[build]\nwasm_seg_overhead = -4\n",
		"[build]\nwasm_seg_overhead = \"32\"\n",
		"[build]\nwasm_data_pack = \"false\"\n",
	} {
		if _, err := Parse("logos.toml", []byte(bad)); err == nil {
			t.Errorf("Parse unexpectedly accepted %q", bad)
		}
	}
}
