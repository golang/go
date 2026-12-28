// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Package config reads logos.toml, the loGo/s module configuration file.
//
// logos.toml sits next to go.mod in the main module. In logos mode the go
// command loads it for the main module containing the current directory;
// plain go reads no logos.toml. When the file is absent every key takes its
// default.
//
// The parser accepts a minimal TOML subset: the [project], [build],
// [capabilities], [lints], and [lints.thresholds] tables, bare keys, basic
// and literal strings, decimal integers (thresholds only), string arrays
// (including multi-line arrays with trailing commas), and hash comments. It
// rejects everything outside the schema. Every error reports file, line, and
// column as name:line:col: message, where name is the name argument passed
// to Parse.
package config

import (
	"fmt"
	"internal/logosfile"
	"os"
	"path/filepath"
	"strings"
)

// File is a parsed logos.toml document.
type File struct {
	// Project holds the [project] table.
	Project Project
	// Build holds the [build] table.
	Build Build
	// Capabilities holds the [capabilities] table.
	Capabilities Capabilities
	// Lints holds the [lints] and [lints.thresholds] tables.
	Lints Lints
}

// Project holds the [project] table: the enabled loGo/s source extensions.
type Project struct {
	// StrictFiles lists the enabled loGo/s extensions. It defaults to all four.
	StrictFiles []string
}

// Build holds the [build] table: the cgo policy and its allowlist, the
// optimization level, the CPU target, the arena experiment, wasm build
// controls, and automatic reflection size/comptime optimization.
type Build struct {
	// Cgo is one of "forbid", "restricted", or "allow". It defaults to "forbid".
	Cgo string
	// CgoSet reports whether the cgo key was present in the file.
	CgoSet bool
	// CgoAllowlist holds path globs enabled under the "restricted" policy.
	CgoAllowlist []string
	// OptLevel is one of "O0", "O1", "O2", "O3", or "Os". It defaults to "O2".
	OptLevel string
	// TargetCPU is one of "deterministic", "baseline", or "native". It defaults to "deterministic".
	TargetCPU string
	// Arena enables the arena experiment (GOEXPERIMENT=logosarena)
	// for the build. Nil means the default, which is true.
	Arena *bool
	// PreemptibleLoops controls the default GOARCH=wasm preemptibleloops
	// experiment when GOEXPERIMENT does not mention it. Nil means true.
	PreemptibleLoops *bool
	// WasmLoader controls default emission of <out>.loader.mjs on wasm builds
	// when --wasm-loader is not explicitly passed. Nil means true.
	WasmLoader *bool
	// ReflectOpt enables compile-time static reflection folding and linker
	// reflection metadata pruning under logos builds. Nil means the default,
	// which is enabled at O2, O3, and Os.
	ReflectOpt *bool
	// Strip controls automatic linker symbol/DWARF/pclntab stripping under logos
	// builds: one of "auto", "none", "debug", "symbols", "compact", or "all".
	// Empty or "auto" selects the optimization-tier default.
	Strip string
	// WasmDataPack controls 64 KiB raw DEFLATE packing of .gopclntab, .types,
	// and .noptrdata on wasm builds. Nil means true (raw-size default).
	WasmDataPack *bool
	// WasmSegOverhead sets the minimum zero-run byte length required to split
	// a wasm active data segment. Nil means 10 (raw-size default).
	WasmSegOverhead *int
}

// Capabilities holds the [capabilities] table (M12): severity keys, each one
// of "deny", "warn", or "allow", and allowlist keys holding path globs.
// Severities default to deny, except TransitiveReflect which defaults to
// warn and TransitiveUnsafe which defaults to allow; allowlists default to empty.
type Capabilities struct {
	// TransitiveReflect guards transitive reachability of reflect sinks.
	TransitiveReflect string
	// TransitiveExec guards transitive reachability of exec sinks.
	TransitiveExec string
	// TransitiveNet guards transitive reachability of net sinks.
	TransitiveNet string
	// TransitiveUnsafe guards transitive imports of "unsafe".
	TransitiveUnsafe string
	// ReflectAllowlist holds path globs exempt from reflect checks.
	ReflectAllowlist []string
	// TransitiveExecAllowlist holds path globs exempt from exec checks.
	TransitiveExecAllowlist []string
	// TransitiveNetAllowlist holds path globs exempt from net checks.
	TransitiveNetAllowlist []string
	// TransitiveUnsafeAllowlist holds path globs exempt from unsafe checks.
	TransitiveUnsafeAllowlist []string
}

// defaultFile returns the File used when logos.toml (or a table or key) is
// absent: all four extensions enabled, cgo "forbid" with the
// key marked absent, opt_level "O2", target_cpu "deterministic",
// and arena unset (default true).
func defaultFile() *File {
	return &File{
		Project: Project{StrictFiles: logosfile.Exts()},
		Build:   Build{Cgo: "forbid", OptLevel: "O2", TargetCPU: "deterministic"},
		Capabilities: Capabilities{
			TransitiveReflect: "warn",
			TransitiveExec:    "deny",
			TransitiveNet:     "deny",
			TransitiveUnsafe:  "allow",
		},
	}
}

// Load reads logos.toml from modRoot. An empty modRoot or an absent file
// yields defaults. A present file is parsed with Parse. Read failures
// (other than absence) are prefixed with the logos.toml path.
func Load(modRoot string) (*File, error) {
	if modRoot == "" {
		return defaultFile(), nil
	}
	path := filepath.Join(modRoot, "logos.toml")
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return defaultFile(), nil
		}
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return Parse("logos.toml", data)
}

// Format renders f as canonical TOML that re-parses to an equal File.
// Keys with default-absent state are omitted: an unset cgo key
// (which must keep CgoSet false) and nil allowlists.
func (f *File) Format() []byte {
	var b strings.Builder
	b.WriteString("[project]\n")
	writeStringArray(&b, "strict_files", f.Project.StrictFiles)
	b.WriteString("[build]\n")
	if f.Build.CgoSet {
		b.WriteString("cgo = ")
		appendQuoted(&b, f.Build.Cgo)
		b.WriteByte('\n')
	}
	writeStringArray(&b, "cgo_allowlist", f.Build.CgoAllowlist)
	if f.Build.OptLevel != "" && f.Build.OptLevel != "O2" {
		b.WriteString("opt_level = ")
		appendQuoted(&b, f.Build.OptLevel)
		b.WriteByte('\n')
	}
	if f.Build.TargetCPU != "" && f.Build.TargetCPU != "deterministic" {
		b.WriteString("target_cpu = ")
		appendQuoted(&b, f.Build.TargetCPU)
		b.WriteByte('\n')
	}
	if f.Build.Arena != nil {
		if *f.Build.Arena {
			b.WriteString("arena = true\n")
		} else {
			b.WriteString("arena = false\n")
		}
	}
	if f.Build.PreemptibleLoops != nil {
		if *f.Build.PreemptibleLoops {
			b.WriteString("preemptible_loops = true\n")
		} else {
			b.WriteString("preemptible_loops = false\n")
		}
	}
	if f.Build.WasmLoader != nil {
		if *f.Build.WasmLoader {
			b.WriteString("wasm_loader = true\n")
		} else {
			b.WriteString("wasm_loader = false\n")
		}
	}
	if f.Build.ReflectOpt != nil {
		if *f.Build.ReflectOpt {
			b.WriteString("reflect_opt = true\n")
		} else {
			b.WriteString("reflect_opt = false\n")
		}
	}
	if f.Build.Strip != "" && f.Build.Strip != "auto" {
		b.WriteString("strip = ")
		appendQuoted(&b, f.Build.Strip)
		b.WriteByte('\n')
	}
	if f.Build.WasmDataPack != nil {
		if *f.Build.WasmDataPack {
			b.WriteString("wasm_data_pack = true\n")
		} else {
			b.WriteString("wasm_data_pack = false\n")
		}
	}
	if f.Build.WasmSegOverhead != nil {
		fmt.Fprintf(&b, "wasm_seg_overhead = %d\n", *f.Build.WasmSegOverhead)
	}
	writeCapabilities(&b, f.Capabilities)
	return []byte(b.String())
}

// writeCapabilities renders the [capabilities] table, omitting severities
// at their defaults and nil allowlists so Format output re-parses to an
// equal File.
func writeCapabilities(b *strings.Builder, c Capabilities) {
	var body strings.Builder
	sev := func(key, v, def string) {
		if v != "" && v != def {
			body.WriteString(key)
			body.WriteString(" = ")
			appendQuoted(&body, v)
			body.WriteByte('\n')
		}
	}
	sev("transitive_reflect", c.TransitiveReflect, "warn")
	sev("transitive_exec", c.TransitiveExec, "deny")
	sev("transitive_net", c.TransitiveNet, "deny")
	sev("transitive_unsafe", c.TransitiveUnsafe, "allow")
	writeStringArray(&body, "reflect_allowlist", c.ReflectAllowlist)
	writeStringArray(&body, "transitive_exec_allowlist", c.TransitiveExecAllowlist)
	writeStringArray(&body, "transitive_net_allowlist", c.TransitiveNetAllowlist)
	writeStringArray(&body, "transitive_unsafe_allowlist", c.TransitiveUnsafeAllowlist)
	if body.Len() == 0 {
		return
	}
	b.WriteString("[capabilities]\n")
	b.WriteString(body.String())
}

func writeStringArray(b *strings.Builder, key string, vs []string) {
	if vs == nil {
		return
	}
	b.WriteString(key)
	b.WriteString(" = [")
	for i, s := range vs {
		if i > 0 {
			b.WriteString(", ")
		}
		appendQuoted(b, s)
	}
	b.WriteString("]\n")
}

// appendQuoted writes s as a TOML basic string, escaping quotes, backslashes,
// and control characters (including DEL) and leaving all other runes
// (including multibyte extensions) raw.
func appendQuoted(b *strings.Builder, s string) {
	b.WriteByte('"')
	for _, r := range s {
		switch r {
		case '"':
			b.WriteString("\\\"")
		case '\\':
			b.WriteString("\\\\")
		case '\b':
			b.WriteString("\\b")
		case '\t':
			b.WriteString("\\t")
		case '\n':
			b.WriteString("\\n")
		case '\f':
			b.WriteString("\\f")
		case '\r':
			b.WriteString("\\r")
		default:
			if r < 0x20 || r == 0x7F {
				const hex = "0123456789ABCDEF"
				b.WriteString("\\u00")
				b.WriteByte(hex[byte(r)>>4])
				b.WriteByte(hex[byte(r)&0x0f])
			} else {
				b.WriteRune(r)
			}
		}
	}
	b.WriteByte('"')
}
