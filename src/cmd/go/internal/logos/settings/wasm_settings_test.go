// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package settings

import "testing"

func TestWasmSettingsControls(t *testing.T) {
	mod := logosModule(t, "[build]\npreemptible_loops = false\nwasm_loader = false\n")

	// Config disables both when CLI flag and GOEXPERIMENT are unset.
	s, err := Load(mod, Flags{Logos: true, WasmLoader: true})
	if err != nil {
		t.Fatal(err)
	}
	if s.WasmLoader {
		t.Fatalf("WasmLoader = true, want false from logos.toml")
	}
	if s.PreemptibleLoops == nil || *s.PreemptibleLoops {
		t.Fatalf("PreemptibleLoops = %v, want false", s.PreemptibleLoops)
	}
	prev := Current()
	SetCurrent(s)
	defer SetCurrent(prev)
	if raw, apply := PreemptibleDefault("", "", false, true, "wasm"); apply || raw != "" {
		t.Fatalf("PreemptibleDefault applied (%q, %t) despite preemptible_loops=false", raw, apply)
	}

	// Explicit --wasm-loader=true overrides logos.toml wasm_loader=false.
	sOverride, err := Load(mod, Flags{Logos: true, WasmLoader: true, WasmLoaderSet: true})
	if err != nil {
		t.Fatal(err)
	}
	if !sOverride.WasmLoader {
		t.Fatalf("explicit --wasm-loader=true did not override logos.toml")
	}

	// Plain go ignores logos.toml controls.
	sPlain, err := Load(mod, Flags{Logos: false, WasmLoader: true})
	if err != nil {
		t.Fatal(err)
	}
	if !sPlain.WasmLoader {
		t.Fatalf("plain go read logos.toml wasm_loader")
	}
}

func TestWasmDataPackAndSegOverheadSettings(t *testing.T) {
	mod := logosModule(t, "[build]\nwasm_data_pack = false\nwasm_seg_overhead = 48\n")

	s, err := Load(mod, Flags{Logos: true})
	if err != nil {
		t.Fatal(err)
	}
	if s.WasmDataPack == nil || *s.WasmDataPack {
		t.Fatalf("WasmDataPack = %v, want false", s.WasmDataPack)
	}
	if s.WasmSegOverhead == nil || *s.WasmSegOverhead != 48 {
		t.Fatalf("WasmSegOverhead = %v, want 48", s.WasmSegOverhead)
	}

	sPlain, err := Load(mod, Flags{Logos: false})
	if err != nil {
		t.Fatal(err)
	}
	if sPlain.WasmDataPack != nil || sPlain.WasmSegOverhead != nil {
		t.Fatalf("plain go read logos.toml wasm data controls: pack=%v seg=%v", sPlain.WasmDataPack, sPlain.WasmSegOverhead)
	}
}

func TestWasmDataControlsWorkspaceRoots(t *testing.T) {
	rootA := logosModule(t, "[build]\nwasm_data_pack = true\nwasm_seg_overhead = 24\n")
	rootB := logosModule(t, "[build]\nwasm_data_pack = false\nwasm_seg_overhead = 64\n")

	s, err := Load("", Flags{Logos: true, Roots: []string{rootA, rootB}})
	if err != nil {
		t.Fatal(err)
	}
	if s.WasmDataPack == nil || *s.WasmDataPack {
		t.Fatalf("workspace WasmDataPack = %v, want false", s.WasmDataPack)
	}
	if s.WasmSegOverhead == nil || *s.WasmSegOverhead != 64 {
		t.Fatalf("workspace WasmSegOverhead = %v, want 64", s.WasmSegOverhead)
	}
}
