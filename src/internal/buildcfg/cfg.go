// Copyright 2021 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Package buildcfg provides access to the build configuration
// described by the current environment. It is for use by build tools
// such as cmd/go or cmd/compile and for setting up go/build's Default context.
//
// Note that it does NOT provide access to the build configuration used to
// build the currently-running binary. For that, use runtime.GOOS etc
// as well as internal/goexperiment.
package buildcfg

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"golang.org/x/sys/cpu"
)

var (
	GOROOT    = os.Getenv("GOROOT") // cached for efficiency
	GOARCH    = envOr("GOARCH", defaultGOARCH)
	GOOS      = envOr("GOOS", defaultGOOS)
	GO386     = envOr("GO386", DefaultGO386)
	GOAMD64   = goamd64()
	GOARM     = goarm()
	GOARM64   = goarm64()
	GOMIPS    = gomips()
	GOMIPS64  = gomips64()
	GOPPC64   = goppc64()
	GORISCV64 = goriscv64()
	GOWASM    = gowasm()
	ToolTags  = toolTags()
	GO_LDSO   = defaultGO_LDSO
	GOFIPS140 = gofips140()
	// Version holds the local toolchain name.
	//
	// Its value is determined at the time the toolchain is built,
	// during its bootstrap process. See [cmd/dist.findgoversion].
	//
	// Note that this string doesn't include "X:<GOEXPERIMENT>" when any
	// non-default GOEXPERIMENT values are set while [runtime.Version] does.
	Version = version
)

// Error is one of the errors found (if any) in the build configuration.
var Error error

// Check exits the program with a fatal error if Error is non-nil.
func Check() {
	if Error != nil {
		fmt.Fprintf(os.Stderr, "%s: %v\n", filepath.Base(os.Args[0]), Error)
		os.Exit(2)
	}
}

func envOr(key, value string) string {
	if x := os.Getenv(key); x != "" {
		return x
	}
	return value
}

func parseGoamd64(v string) (int, error) {
	switch v {
	case "v1":
		return 1, nil
	case "v2":
		return 2, nil
	case "v3":
		return 3, nil
	case "v4":
		return 4, nil
	case "local":
		switch {
		case !(cpu.X86.HasCX16 && cpu.X86.HasLAHF && cpu.X86.HasPOPCNT &&
			cpu.X86.HasSSE3 && cpu.X86.HasSSE41 && cpu.X86.HasSSE42 && cpu.X86.HasSSSE3):
			return 1, nil
		case !(cpu.X86.HasAVX && cpu.X86.HasAVX2 && cpu.X86.HasBMI1 && cpu.X86.HasBMI2 &&
			cpu.X86.HasF16C && cpu.X86.HasFMA && cpu.X86.HasLZCNT && cpu.X86.HasMOVBE &&
			cpu.X86.HasOSXSAVE):
			return 2, nil
		case !(cpu.X86.HasAVX512F && cpu.X86.HasAVX512BW && cpu.X86.HasAVX512CD &&
			cpu.X86.HasAVX512DQ && cpu.X86.HasAVX512VL):
			return 3, nil
		default:
			return 4, nil
		}
	}
	return int(DefaultGOAMD64[len("v")] - '0'), fmt.Errorf("invalid GOAMD64: must be v1, v2, v3, v4, local")
}

func goamd64() int {
	v, err := parseGoamd64(envOr("GOAMD64", DefaultGOAMD64))
	if err != nil {
		Error = err
	}
	return v
}

func gofips140() string {
	v := envOr("GOFIPS140", DefaultGOFIPS140)
	switch v {
	case "off", "latest", "inprocess", "certified":
		return v
	}
	if isFIPSVersion(v) {
		return v
	}
	Error = fmt.Errorf("invalid GOFIPS140: must be off, latest, inprocess, certified, or v1.Y.Z")
	return DefaultGOFIPS140
}

// isFIPSVersion reports whether v is a valid FIPS version,
// of the form v1.Y.Z or v1.Y.Z-hhhhhhhh or v1.Y.Z-rcN.
func isFIPSVersion(v string) bool {
	v, ok := strings.CutPrefix(v, "v1.")
	if !ok {
		return false
	}
	if v, ok = cutNum(v); !ok {
		return false
	}
	if v, ok = strings.CutPrefix(v, "."); !ok {
		return false
	}
	if v, ok = cutNum(v); !ok {
		return false
	}
	if v == "" {
		return true
	}
	if v, ok = strings.CutPrefix(v, "-rc"); ok {
		v, ok = cutNum(v)
		return ok && v == ""
	}
	if v, ok = strings.CutPrefix(v, "-"); ok {
		return len(v) == 8
	}
	return false
}

// cutNum skips the leading text matching [0-9]+
// in s, returning the rest and whether such text was found.
func cutNum(s string) (rest string, ok bool) {
	i := 0
	for i < len(s) && '0' <= s[i] && s[i] <= '9' {
		i++
	}
	return s[i:], i > 0
}

type GoarmFeatures struct {
	Version   int
	SoftFloat bool
}

func (g GoarmFeatures) String() string {
	armStr := strconv.Itoa(g.Version)
	if g.SoftFloat {
		armStr += ",softfloat"
	} else {
		armStr += ",hardfloat"
	}
	return armStr
}

func parseGoarm(v, def string) (g GoarmFeatures, err error) {
	const (
		softFloatOpt = ",softfloat"
		hardFloatOpt = ",hardfloat"
	)

	floatSpecified := false
	if strings.HasSuffix(v, softFloatOpt) {
		g.SoftFloat = true
		floatSpecified = true
		v = v[:len(v)-len(softFloatOpt)]
	}
	if strings.HasSuffix(v, hardFloatOpt) {
		floatSpecified = true
		v = v[:len(v)-len(hardFloatOpt)]
	}

	switch v {
	case "5":
		g.Version = 5
	case "6":
		g.Version = 6
	case "7":
		g.Version = 7
	default:
		err = fmt.Errorf("invalid GOARM: must start with 5, 6, or 7, and may optionally end in either %q or %q", hardFloatOpt, softFloatOpt)
		g.Version = int(def[0] - '0')
	}

	// 5 defaults to softfloat. 6 and 7 default to hardfloat.
	if !floatSpecified && g.Version == 5 {
		g.SoftFloat = true
	}
	return g, err
}

func goarm() (g GoarmFeatures) {
	def := DefaultGOARM
	if GOOS == "android" && GOARCH == "arm" {
		// Android arm devices always support GOARM=7.
		def = "7"
	}
	var err error
	g, err = parseGoarm(envOr("GOARM", def), def)
	if err != nil {
		Error = err
	}
	return g
}

type Goarm64Features struct {
	Version string
	// Large Systems Extension
	LSE bool
	// ARM v8.0 Cryptographic Extension. It includes the following features:
	// * FEAT_AES, which includes the AESD and AESE instructions.
	// * FEAT_PMULL, which includes the PMULL, PMULL2 instructions.
	// * FEAT_SHA1, which includes the SHA1* instructions.
	// * FEAT_SHA256, which includes the SHA256* instructions.
	Crypto bool
}

func (g Goarm64Features) String() string {
	arm64Str := g.Version
	if g.LSE {
		arm64Str += ",lse"
	}
	if g.Crypto {
		arm64Str += ",crypto"
	}
	return arm64Str
}

func ParseGoarm64(v string) (g Goarm64Features, e error) {
	const (
		lseOpt    = ",lse"
		cryptoOpt = ",crypto"
	)

	g.LSE = false
	g.Crypto = false
	// We allow any combination of suffixes, in any order
	for {
		if strings.HasSuffix(v, lseOpt) {
			g.LSE = true
			v = v[:len(v)-len(lseOpt)]
			continue
		}

		if strings.HasSuffix(v, cryptoOpt) {
			g.Crypto = true
			v = v[:len(v)-len(cryptoOpt)]
			continue
		}

		break
	}

	switch v {
	case "v8.0":
		g.Version = v
	case "v8.1", "v8.2", "v8.3", "v8.4", "v8.5", "v8.6", "v8.7", "v8.8", "v8.9",
		"v9.0", "v9.1", "v9.2", "v9.3", "v9.4", "v9.5":
		g.Version = v
		// LSE extension is mandatory starting from 8.1
		g.LSE = true
	default:
		e = fmt.Errorf("invalid GOARM64: must start with v8.{0-9} or v9.{0-5} and may optionally end in %q and/or %q",
			lseOpt, cryptoOpt)
		g.Version = DefaultGOARM64
	}

	return
}

func goarm64() (g Goarm64Features) {
	g, Error = ParseGoarm64(envOr("GOARM64", DefaultGOARM64))
	return
}

// Returns true if g supports giving ARM64 ISA
// Note that this function doesn't accept / test suffixes (like ",lse" or ",crypto")
func (g Goarm64Features) Supports(s string) bool {
	// We only accept "v{8-9}.{0-9}. Everything else is malformed.
	if len(s) != 4 {
		return false
	}

	major := s[1]
	minor := s[3]

	// We only accept "v{8-9}.{0-9}. Everything else is malformed.
	if major < '8' || major > '9' ||
		minor < '0' || minor > '9' ||
		s[0] != 'v' || s[2] != '.' {
		return false
	}

	g_major := g.Version[1]
	g_minor := g.Version[3]

	if major == g_major {
		return minor <= g_minor
	} else if g_major == '9' {
		// v9.0 diverged from v8.5. This means we should compare with g_minor increased by five.
		return minor <= g_minor+5
	} else {
		return false
	}
}

func parseGomips(v string) (string, error) {
	switch v {
	case "hardfloat", "softfloat":
		return v, nil
	}
	return DefaultGOMIPS, fmt.Errorf("invalid GOMIPS: must be hardfloat, softfloat")
}

func gomips() string {
	v, err := parseGomips(envOr("GOMIPS", DefaultGOMIPS))
	if err != nil {
		Error = err
	}
	return v
}

func parseGomips64(v string) (string, error) {
	switch v {
	case "hardfloat", "softfloat":
		return v, nil
	}
	return DefaultGOMIPS64, fmt.Errorf("invalid GOMIPS64: must be hardfloat, softfloat")
}

func gomips64() string {
	v, err := parseGomips64(envOr("GOMIPS64", DefaultGOMIPS64))
	if err != nil {
		Error = err
	}
	return v
}

func parseGoppc64(v string) (int, error) {
	switch v {
	case "power8":
		return 8, nil
	case "power9":
		return 9, nil
	case "power10":
		return 10, nil
	}
	return int(DefaultGOPPC64[len("power")] - '0'), fmt.Errorf("invalid GOPPC64: must be power8, power9, power10")
}

func goppc64() int {
	v, err := parseGoppc64(envOr("GOPPC64", DefaultGOPPC64))
	if err != nil {
		Error = err
	}
	return v
}

func parseGoriscv64(v string) (int, error) {
	switch v {
	case "rva20u64":
		return 20, nil
	case "rva22u64":
		return 22, nil
	case "rva23u64":
		return 23, nil
	}
	def := DefaultGORISCV64[len("rva"):]
	i := strings.IndexFunc(def, func(r rune) bool {
		return r < '0' || r > '9'
	})
	year, _ := strconv.Atoi(def[:i])
	return year, fmt.Errorf("invalid GORISCV64: must be rva20u64, rva22u64, rva23u64")
}

func goriscv64() int {
	v, err := parseGoriscv64(envOr("GORISCV64", DefaultGORISCV64))
	if err != nil {
		Error = err
	}
	return v
}

// GowasmFeatures describes the WebAssembly features that GOWASM enables.
// The legacy satconv and signext features are always enabled.
type GowasmFeatures struct {
	StackSwitch bool
}

func (f GowasmFeatures) String() string {
	var flags []string
	if f.StackSwitch {
		flags = append(flags, "stackswitch")
	}
	return strings.Join(flags, ",")
}

// ParseGowasm parses a GOWASM value: a comma-separated list of features.
// It returns the features it recognizes, and an error for the first feature it
// doesn't.
func ParseGowasm(v string) (f GowasmFeatures, err error) {
	for opt := range strings.SplitSeq(v, ",") {
		switch opt {
		case "satconv":
			// ignore, always enabled
		case "signext":
			// ignore, always enabled
		case "stackswitch":
			f.StackSwitch = true
		case "":
			// ignore
		default:
			if err == nil {
				err = fmt.Errorf("invalid GOWASM: no such feature %q", opt)
			}
		}
	}
	return f, err
}

func gowasm() GowasmFeatures {
	f, err := ParseGowasm(envOr("GOWASM", ""))
	if err != nil {
		Error = err
	}
	if GOARCH == "wasm32" {
		// No GOWASM feature applies to wasm32.
		// TODO(go.dev/issue/81963): support stack switching on wasm32.
		return GowasmFeatures{}
	}
	return f
}

func Getgoextlinkenabled() string {
	return envOr("GO_EXTLINK_ENABLED", defaultGO_EXTLINK_ENABLED)
}

func toolTags() []string {
	tags := experimentTags()
	tags = append(tags, gogoarchTags()...)
	return tags
}

func experimentTags() []string {
	var list []string
	// For each experiment that has been enabled in the toolchain, define a
	// build tag with the same name but prefixed by "goexperiment." which can be
	// used for compiling alternative files for the experiment. This allows
	// changes for the experiment, like extra struct fields in the runtime,
	// without affecting the base non-experiment code at all.
	for _, exp := range Experiment.Enabled() {
		list = append(list, "goexperiment."+exp)
	}
	return list
}

// GOGOARCH returns the name and value of the GO$GOARCH setting.
// For example, if GOARCH is "amd64" it might return "GOAMD64", "v2".
func GOGOARCH() (name, value string) {
	switch GOARCH {
	case "386":
		return "GO386", GO386
	case "amd64":
		return "GOAMD64", fmt.Sprintf("v%d", GOAMD64)
	case "arm":
		return "GOARM", GOARM.String()
	case "arm64":
		return "GOARM64", GOARM64.String()
	case "mips", "mipsle":
		return "GOMIPS", GOMIPS
	case "mips64", "mips64le":
		return "GOMIPS64", GOMIPS64
	case "ppc64", "ppc64le":
		return "GOPPC64", fmt.Sprintf("power%d", GOPPC64)
	case "riscv64":
		return "GORISCV64", fmt.Sprintf("rva%du64", GORISCV64)
	case "wasm":
		return "GOWASM", GOWASM.String()
	}
	return "", ""
}

func gogoarchTags() []string {
	_, val := GOGOARCH()
	return GogoarchTags(GOARCH, val)
}

// GogoarchTags returns the tool build tags for goarch and its GO$GOARCH
// setting archEnv (for example, "v2" for GOAMD64 or "satconv,stackswitch" for
// GOWASM).
func GogoarchTags(goarch, archEnv string) []string {
	switch goarch {
	case "386":
		if archEnv == "" {
			archEnv = DefaultGO386
		}
		return []string{goarch + "." + archEnv}
	case "amd64":
		v, _ := parseGoamd64(archEnv)
		var list []string
		for i := 1; i <= v; i++ {
			list = append(list, fmt.Sprintf("%s.v%d", goarch, i))
		}
		return list
	case "arm":
		g, _ := parseGoarm(archEnv, DefaultGOARM)
		var list []string
		for i := 5; i <= g.Version; i++ {
			list = append(list, fmt.Sprintf("%s.%d", goarch, i))
		}
		return list
	case "arm64":
		g, _ := ParseGoarm64(archEnv)
		var list []string
		major := int(g.Version[1] - '0')
		minor := int(g.Version[3] - '0')
		for i := 0; i <= minor; i++ {
			list = append(list, fmt.Sprintf("%s.v%d.%d", goarch, major, i))
		}
		// ARM64 v9.x also includes support of v8.x+5 (i.e. v9.1 includes v8.(1+5) = v8.6).
		if major == 9 {
			for i := 0; i <= minor+5 && i <= 9; i++ {
				list = append(list, fmt.Sprintf("%s.v%d.%d", goarch, 8, i))
			}
		}
		return list
	case "mips", "mipsle":
		v, _ := parseGomips(archEnv)
		return []string{goarch + "." + v}
	case "mips64", "mips64le":
		v, _ := parseGomips64(archEnv)
		return []string{goarch + "." + v}
	case "ppc64", "ppc64le":
		v, _ := parseGoppc64(archEnv)
		var list []string
		for i := 8; i <= v; i++ {
			list = append(list, fmt.Sprintf("%s.power%d", goarch, i))
		}
		return list
	case "riscv64":
		v, _ := parseGoriscv64(archEnv)
		list := []string{goarch + "." + "rva20u64"}
		if v >= 22 {
			list = append(list, goarch+"."+"rva22u64")
		}
		if v >= 23 {
			list = append(list, goarch+"."+"rva23u64")
		}
		return list
	case "wasm":
		f, err := ParseGowasm(archEnv)
		var list []string
		// SatConv is always enabled
		list = append(list, goarch+".satconv")
		// SignExt is always enabled
		list = append(list, goarch+".signext")
		if err == nil && f.StackSwitch {
			list = append(list, goarch+".stackswitch")
		}
		return list
	}
	return nil
}
