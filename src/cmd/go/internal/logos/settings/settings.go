// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package settings

import (
	"cmp"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"

	"cmd/go/internal/logos/config"
)

// Env is the user environment observed at process start (cfg takes it
// before main.invoke injects MkEnv defaults, covering the GOENV file).
type Env struct {
	GOEXPERIMENT, CGO_ENABLED, GOAMD64, GOARM64 string
	OptLevel                                    string
}

// Flags is every input of Load that is not a logos.toml.
type Flags struct {
	Logos         bool
	Env           Env
	Roots         []string
	Opt           string
	OptSet        bool
	Pedantic      bool
	PedanticSet   bool
	JSON          bool
	WasmLoader    bool
	WasmLoaderSet bool
	WasmFeatures  string
	LintCmd       bool
	RaceRuntime   bool
	GOROOTSrc     string
}

// CommandLine is the storage the flag-registration hook lines bind to.
var CommandLine Flags

// Cgo is the build-wide cgo decision: Enabled and Opinion OR across the
// main module roots outside GOROOT, and Changed tracks an explicit user
// CGO_ENABLED. The std and cmd modules keep the toolchain cgo default:
// the .lgo packages of std do not put the standard library under the
// LoGOs cgo policy, which the per-package check exempts it from too.
// RaceRuntimeOnly marks a build whose roots all ban cgo and whose race
// runtime still links through runtime/cgo: the per-package refusal stays
// in force, and the standard library keeps its pure-Go paths.
type Cgo struct{ Enabled, Opinion, Changed, RaceRuntimeOnly bool }

// Settings is the resolved logos build state: every decision Load derives
// from the flags, the environment, and the main module roots' logos.toml.
type Settings struct {
	Logos                     bool
	Module                    *Module
	OptLevel                  string
	Gcflags                   []string
	GOAMD64, GOARM64          string
	Cgo                       Cgo
	Arena                     bool
	ReflectOpt                bool
	Strip                     string
	WasmDataPack              *bool
	WasmSegOverhead           *int
	Experiment                string
	Pedantic                  config.PedanticMode
	JSON, WasmLoader, LintCmd bool
	PreemptibleLoops          *bool
	WasmFeatures              string
}

// Load resolves the settings: the -O level from the flag first, then the
// LOGOS_OPT_LEVEL variable, then the logos.toml of each main module root.
// Plain go reads no logos.toml and keeps the upstream opt level. Its only
// errors are an invalid -O value or, in logos mode, an invalid
// LOGOS_OPT_LEVEL value, and it still returns a non-nil Settings whose
// file-derived fields are valid, so the caller applies the environment
// before reporting the error. A broken logos.toml is not an error of
// Load: it is Settings.Module.Err, and every field takes the broken-file
// fallbacks.
func Load(modRoot string, flags Flags) (*Settings, error) {
	s := &Settings{
		Logos:        flags.Logos,
		JSON:         flags.JSON,
		WasmLoader:   flags.WasmLoader,
		LintCmd:      flags.LintCmd,
		WasmFeatures: flags.WasmFeatures,
		Pedantic:     pedanticMode(flags),
	}
	var err error
	level := ""
	prog := "go"
	if flags.Logos {
		prog = "logos"
	}
	if flags.OptSet || flags.Opt != "" {
		if validOptLevel(flags.Opt) {
			level = flags.Opt
		} else {
			err = fmt.Errorf("%s build: invalid -O level %q (want 0, 1, 2, 3, s)", prog, flags.Opt)
		}
	} else if flags.Logos && flags.Env.OptLevel != "" {
		if validOptLevel(flags.Env.OptLevel) {
			level = flags.Env.OptLevel
		} else {
			err = fmt.Errorf("%s build: invalid LOGOS_OPT_LEVEL %q (want 0, 1, 2, 3, s)", prog, flags.Env.OptLevel)
		}
	}
	fallback := "1"
	var m *Module
	var f *config.File
	if flags.Logos {
		m = ModuleAt(modRoot)
		f = m.File
		if f == nil {
			f = ModuleAt("").File
		}
		fallback = strings.TrimPrefix(f.Build.OptLevel, "O")
	}
	s.OptLevel = cmp.Or(level, fallback)
	s.Gcflags = optLevelFlags[s.OptLevel]
	if !flags.Logos {
		s.Experiment = flags.Env.GOEXPERIMENT
		return s, err
	}
	s.Module = m
	if !flags.WasmLoaderSet && f.Build.WasmLoader != nil {
		s.WasmLoader = *f.Build.WasmLoader
	}
	s.PreemptibleLoops = f.Build.PreemptibleLoops
	s.GOAMD64, s.GOARM64 = archLevels(f, flags.Env)
	roots := flags.Roots
	if len(roots) == 0 && modRoot != "" {
		roots = []string{modRoot}
	}
	s.Cgo = cgoDecision(roots, flags.GOROOTSrc, flags.Env.CGO_ENABLED, flags.RaceRuntime)
	s.Arena = anyRootArena(roots)
	s.ReflectOpt = resolveReflectOpt(roots, s.OptLevel)
	s.Strip = resolveStripMode(roots)
	s.WasmDataPack, s.WasmSegOverhead = resolveWasmDataControls(f, roots)
	if s.Arena {
		s.Experiment = WithArena(flags.Env.GOEXPERIMENT)
	} else {
		s.Experiment = flags.Env.GOEXPERIMENT
	}
	return s, err
}

var zeroSettings Settings

var current atomic.Pointer[Settings]

// Current returns the settings published by SetCurrent, or the zero
// Settings before it.
func Current() *Settings {
	if s := current.Load(); s != nil {
		return s
	}
	return &zeroSettings
}

// SetCurrent publishes the process-wide settings; work BuildInit calls it
// once.
func SetCurrent(s *Settings) {
	current.Store(s)
}

// CWDModuleRoot reports the module root above the working directory by
// walking up to the nearest go.mod file, or "" when there is none. It
// runs after the -C chdir, so -C targets resolve to the target module.
func CWDModuleRoot() string {
	wd, err := os.Getwd()
	if err != nil {
		return ""
	}
	dir := wd
	for {
		if info, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil && !info.IsDir() {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return ""
		}
		dir = parent
	}
}

// LintPolicy returns the -logos.cfg policy bytes of m in this build's
// pedantic state: nil on a broken file or a marshal error.
func (s *Settings) LintPolicy(m *Module) []byte {
	if m == nil || m.Err != nil || m.File == nil {
		return nil
	}
	policy, err := m.File.Lints.PolicyJSON(s.Pedantic)
	if err != nil {
		return nil
	}
	return policy
}

// TargetArchEnv returns the KEY=VALUE pairs of the architecture levels
// this settings pins, for test binary environments: an unset level and a
// level of another architecture contribute nothing.
func (s *Settings) TargetArchEnv(goarch string) []string {
	prefix := "GO" + strings.ToUpper(goarch) + "="
	var env []string
	for _, level := range []struct{ key, val string }{{"GOAMD64", s.GOAMD64}, {"GOARM64", s.GOARM64}} {
		if level.val == "" {
			continue
		}
		if entry := level.key + "=" + level.val; strings.HasPrefix(entry, prefix) {
			env = append(env, entry)
		}
	}
	return env
}

// OptLevelEnv returns the LOGOS_OPT_LEVEL variable for the environment of
// a program logos starts (a test binary or a run program): the host's
// effective level, so a bare child build reuses it. An empty level
// contributes nothing.
func (s *Settings) OptLevelEnv() []string {
	if s.OptLevel == "" {
		return nil
	}
	return []string{"LOGOS_OPT_LEVEL=" + s.OptLevel}
}

// PedanticFlag returns the --pedantic flag value storing into f: a
// boolean that also records that it was given, so --pedantic=false
// overrides a logos.toml pedantic key and an absent flag does not.
func PedanticFlag(f *Flags) flag.Value {
	return pedanticFlag{f}
}

// WasmFeaturesFlag returns the --wasm-features flag value storing into f:
// a comma-separated list validated against the supported features where
// the flag is parsed.
func WasmFeaturesFlag(f *Flags) flag.Value {
	return wasmFeaturesFlag{f}
}

// WasmLoaderFlag returns the --wasm-loader flag value storing into f while
// recording explicit presence so it overrides logos.toml wasm_loader.
func WasmLoaderFlag(f *Flags) flag.Value {
	return wasmLoaderFlag{f}
}

type wasmLoaderFlag struct{ f *Flags }

func (w wasmLoaderFlag) IsBoolFlag() bool { return true }

func (w wasmLoaderFlag) String() string { return strconv.FormatBool(w.f.WasmLoader) }

func (w wasmLoaderFlag) Set(s string) error {
	v, err := strconv.ParseBool(s)
	if err != nil {
		return err
	}
	w.f.WasmLoader, w.f.WasmLoaderSet = v, true
	return nil
}

var wasmFeatureNames = []string{"stack-switching"}

type pedanticFlag struct{ f *Flags }

func (p pedanticFlag) IsBoolFlag() bool { return true }

func (p pedanticFlag) String() string { return strconv.FormatBool(p.f.Pedantic) }

func (p pedanticFlag) Set(s string) error {
	v, err := strconv.ParseBool(s)
	if err != nil {
		return err
	}
	p.f.Pedantic, p.f.PedanticSet = v, true
	return nil
}

type wasmFeaturesFlag struct{ f *Flags }

func (w wasmFeaturesFlag) String() string { return w.f.WasmFeatures }

func (w wasmFeaturesFlag) Set(s string) error {
	for f := range strings.SplitSeq(s, ",") {
		if !slices.Contains(wasmFeatureNames, f) {
			return fmt.Errorf("unsupported wasm feature %q (want %s)", f, strings.Join(wasmFeatureNames, ", "))
		}
	}
	w.f.WasmFeatures = s
	return nil
}

func pedanticMode(flags Flags) config.PedanticMode {
	switch {
	case !flags.PedanticSet:
		return config.PedanticDefault
	case flags.Pedantic:
		return config.PedanticOn
	}
	return config.PedanticOff
}

func archLevels(f *config.File, env Env) (amd64, arm64 string) {
	amd64, arm64 = config.ArchLevels(f.Build.TargetCPU)
	if f.Build.TargetCPU == "baseline" {
		return amd64, arm64
	}
	if env.GOAMD64 != "" {
		amd64 = ""
	}
	if env.GOARM64 != "" {
		arm64 = ""
	}
	return amd64, arm64
}

func cgoDecision(roots []string, gorootSrc, cgoEnv string, raceRuntime bool) (c Cgo) {
	c.Changed = cgoEnv == "0" || cgoEnv == "1"
	for _, root := range roots {
		if gorootSrc != "" && (root == gorootSrc || root == filepath.Join(gorootSrc, "cmd")) {
			continue
		}
		enabled, opinion := ModuleAt(root).CgoOpinion(cgoEnv)
		if opinion {
			c.Opinion = true
			c.Enabled = c.Enabled || enabled
		}
	}
	if raceRuntime && c.Opinion && !c.Enabled && cgoEnv != "0" {
		c.Enabled, c.RaceRuntimeOnly = true, true
	}
	return c
}

func anyRootArena(roots []string) bool {
	if len(roots) == 0 {
		return true
	}
	for _, root := range roots {
		m := ModuleAt(root)
		if m.Err == nil && (m.File == nil || m.File.Build.Arena == nil || *m.File.Build.Arena) {
			return true
		}
	}
	return false
}

// resolveReflectOpt resolves automatic reflection size/comptime optimization
// for logos builds: any main-module root setting reflect_opt = false opts out;
// an explicit reflect_opt = true enables it at every non-O0 tier; otherwise
// it activates automatically at O2, O3, and Os.
func resolveReflectOpt(roots []string, optLevel string) bool {
	if optLevel == "0" {
		return false
	}
	explicitTrue := false
	for _, root := range roots {
		m := ModuleAt(root)
		if m.Err != nil || m.File == nil || m.File.Build.ReflectOpt == nil {
			continue
		}
		if !*m.File.Build.ReflectOpt {
			return false
		}
		explicitTrue = true
	}
	if explicitTrue {
		return true
	}
	return optLevel == "2" || optLevel == "3" || optLevel == "s"
}

var optLevelFlags = map[string][]string{
	"0": {"-N", "-l", "-d=variablemakethreshold=32,variablemakeundern=1"},
	"1": nil,
	"2": {"-d=inlbudget=120,variablemakethreshold=256,logoso2=1"},
	"3": {"-d=inlbudget=400,inlrecursivebudget=80,variablemakethreshold=4096,logosopt=1"},
	"s": {"-d=inlbudget=15"},
}

func validOptLevel(level string) bool {
	_, ok := optLevelFlags[level]
	return ok
}

// resolveStripMode resolves the workspace-wide [build] strip setting across
// main-module roots under logos. When multiple workspace roots specify explicit
// modes, the most conservative mode wins (none > debug > auto > symbols > compact > all).
func resolveStripMode(roots []string) string {
	rank := func(mode string) int {
		switch mode {
		case "none":
			return 6
		case "debug":
			return 5
		case "auto":
			return 4
		case "symbols":
			return 3
		case "compact":
			return 2
		case "all":
			return 1
		default:
			return 0
		}
	}
	best := ""
	bestRank := 0
	for _, root := range roots {
		m := ModuleAt(root)
		if m.Err != nil || m.File == nil || m.File.Build.Strip == "" {
			continue
		}
		if r := rank(m.File.Build.Strip); r > bestRank {
			bestRank = r
			best = m.File.Build.Strip
		}
	}
	if best == "" {
		return "auto"
	}
	return best
}

// resolveWasmDataControls resolves workspace-wide [build] wasm_data_pack and
// wasm_seg_overhead settings across main-module roots under logos. Any root
// setting wasm_data_pack = false opts out of raw DEFLATE section packing, and
// when multiple roots set wasm_seg_overhead the highest threshold wins.
func resolveWasmDataControls(f *config.File, roots []string) (*bool, *int) {
	var pack *bool
	var overhead *int
	apply := func(cf *config.File) {
		if cf == nil {
			return
		}
		if cf.Build.WasmDataPack != nil {
			v := *cf.Build.WasmDataPack
			if pack == nil {
				pack = &v
			} else if !v {
				f := false
				pack = &f
			}
		}
		if cf.Build.WasmSegOverhead != nil {
			n := *cf.Build.WasmSegOverhead
			if overhead == nil || n > *overhead {
				v := n
				overhead = &v
			}
		}
	}
	if len(roots) == 0 {
		apply(f)
		return pack, overhead
	}
	for _, root := range roots {
		m := ModuleAt(root)
		if m.Err == nil && m.File != nil {
			apply(m.File)
		}
	}
	if pack == nil && overhead == nil {
		apply(f)
	}
	return pack, overhead
}
