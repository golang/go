// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package work

import (
	"strconv"

	"cmd/go/internal/cfg"
	"cmd/go/internal/logos/settings"
)

func logosStripEligible(s *settings.Settings, cmdName, buildmode string, linkShared, race, msan, asan bool) bool {
	if s == nil || !s.Logos || s.OptLevel == "0" {
		return false
	}
	if cmdName == "test" || linkShared || race || msan || asan {
		return false
	}
	return buildmode == "exe" || buildmode == "pie"
}

func logosResolveStripLdflags(stripMode, optLevel string) []string {
	if optLevel == "0" || stripMode == "none" {
		return nil
	}
	switch stripMode {
	case "debug":
		return []string{"-w", "-logos.symstrip"}
	case "symbols":
		return []string{"-s", "-logos.symstrip"}
	case "compact":
		return []string{"-s", "-logos.symstrip", "-logos.pclntab=short"}
	case "all":
		return []string{"-s", "-logos.symstrip", "-logos.pclntab=strip"}
	default: // "auto"
		switch optLevel {
		case "2", "3":
			return []string{"-w", "-logos.symstrip"}
		case "s":
			return []string{"-s", "-logos.symstrip"}
		default:
			return nil
		}
	}
}

func logosWasmDataLdflags(s *settings.Settings, goarch string) []string {
	if s == nil || !s.Logos || goarch != "wasm" {
		return nil
	}
	var flags []string
	if s.WasmDataPack != nil && !*s.WasmDataPack {
		flags = append(flags, "-logos.wasm-pack-data=false")
	}
	if s.WasmSegOverhead != nil {
		flags = append(flags, "-logos.wasm-seg-overhead="+strconv.Itoa(*s.WasmSegOverhead))
	}
	return flags
}

func logosApplyStripAndWasmData(s *settings.Settings) {
	if logosStripEligible(s, cfg.CmdName, ldBuildmode, cfg.BuildLinkshared, cfg.BuildRace, cfg.BuildMSan, cfg.BuildASan) {
		forcedLdflags = append(forcedLdflags, logosResolveStripLdflags(s.Strip, s.OptLevel)...)
	}
	forcedLdflags = append(forcedLdflags, logosWasmDataLdflags(s, cfg.Goarch)...)
}
