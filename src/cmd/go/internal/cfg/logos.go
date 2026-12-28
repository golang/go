// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package cfg

import (
	"fmt"
	"internal/logosfile"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"

	"cmd/go/internal/logos/settings"
	"cmd/internal/par"
	"cmd/internal/pathcache"
	"cmd/internal/quoted"
)

// logosRelaunchEnv is set by the go command when it starts a logos run. A user variable of another name is never read for it.
const (
	logosRelaunchEnv = "LOGOS_INTERNAL_GO_RELAUNCH"
	logosRelaunchVal = "1"
)

// Logos selects LoGOs language mode. DirectLogos also selects the logos
// workspace defaults, which a go command switching language must not use.
var (
	Logos       = selectLogosDriver()
	DirectLogos = Logos && os.Getenv(logosRelaunchEnv) != logosRelaunchVal
)

// Select the driver before package initialization derives build defaults and
// registers flags. For "logos go", the selector becomes Go's argv[0].
func selectLogosDriver() bool {
	if strings.TrimSuffix(filepath.Base(os.Args[0]), ".exe") != "logos" {
		return false
	}
	if len(os.Args) > 1 && os.Args[1] == "go" && os.Getenv(logosRelaunchEnv) != logosRelaunchVal {
		os.Args = os.Args[1:]
		return false
	}
	return true
}

func init() {
	if os.Getenv(logosRelaunchEnv) == logosRelaunchVal {
		os.Unsetenv(logosRelaunchEnv)
	}
}

// SelfEnv returns env for a run of this toolchain inside the current
// command. Unless the command started as logos, the run keeps the go
// workspace defaults.
func SelfEnv(env []string) []string {
	if DirectLogos {
		return env
	}
	env = slices.DeleteFunc(slices.Clone(env), func(kv string) bool { return strings.HasPrefix(kv, logosRelaunchEnv+"=") })
	return append(env, logosRelaunchEnv+"="+logosRelaunchVal)
}

// WasmLoader is the text of the host loader a wasm build writes beside its
// output. cmd/go/internal/logos sets it at program start, because that
// package imports the packages that import work and so work cannot import
// it.
var WasmLoader string

// logosInitCC snapshots the user CC at process startup, covering both the
// process environment and the GOENV file. main.invoke later injects every
// MkEnv value (including a CC default) into the process environment, so a
// post-invoke Getenv can never observe an unset CC; the zig fallback and
// any other consumer must read this snapshot instead.
var logosInitCC = Getenv("CC")

// logosInitCXX snapshots the user CXX at process startup, covering both the
// process environment and the GOENV file, for the same reason as
// logosInitCC: the zig c++ fallback must tell an explicit user setting
// (including `go env -w CXX=...`) from an injected MkEnv default.
var logosInitCXX = Getenv("CXX")

// logosInitCGOEnabled snapshots the user CGO_ENABLED at process startup,
// covering both the process environment and the GOENV file. main.invoke
// injects the effective CGO_ENABLED into the process environment before
// commands run, so per-package precedence must read this snapshot instead
// of the live environment; see StartupCgoEnabled.
var logosInitCGOEnabled = Getenv("CGO_ENABLED")

var logosInitGOEXPERIMENT = RawGOEXPERIMENT

var logosInitGOAMD64 = Getenv("GOAMD64")

var logosInitGOARM64 = Getenv("GOARM64")

// logosInitOptLevel snapshots the user LOGOS_OPT_LEVEL at process startup,
// covering both the process environment and the GOENV file. Settings.Load
// reads the level from this snapshot in logos mode, after the -O flag.
var logosInitOptLevel = Getenv("LOGOS_OPT_LEVEL")

func LogosStartupEnv() settings.Env {
	return settings.Env{
		GOEXPERIMENT: logosInitGOEXPERIMENT,
		CGO_ENABLED:  logosInitCGOEnabled,
		GOAMD64:      logosInitGOAMD64,
		GOARM64:      logosInitGOARM64,
		OptLevel:     logosInitOptLevel,
	}
}

// LogosOptLevelEnv reports LOGOS_OPT_LEVEL for the environment of a program
// logos starts (a test binary or a run program): the host's effective
// level, so a bare child build reuses it. It contributes nothing outside
// logos mode or with no level set.
func LogosOptLevelEnv() []string {
	if !Logos {
		return nil
	}
	return settings.Current().OptLevelEnv()
}

// logosToolTags returns tags plus the "logos" tool tag in logos mode.
// defaultContext calls it, so every rebuilt BuildContext keeps the tag.
func logosToolTags(tags []string) []string {
	if !Logos {
		return tags
	}
	return append(tags, "logos")
}

// IsGoFile reports whether name is a Go-family source file: a ".go"
// file, or a loGo/s file when the current process is the logos command.
// It is valid only at run time, after init has set Logos.
func IsGoFile(name string) bool {
	if strings.HasSuffix(name, ".go") {
		return true
	}
	return Logos && logosfile.Is(name)
}

var logosZigTargets = map[string]string{
	"android/386":     "x86-linux-android",
	"android/amd64":   "x86_64-linux-android",
	"android/arm":     "arm-linux-androideabi",
	"android/arm64":   "aarch64-linux-android",
	"darwin/amd64":    "x86_64-macos",
	"darwin/arm64":    "aarch64-macos",
	"dragonfly/amd64": "x86_64-dragonfly",
	"freebsd/386":     "x86-freebsd",
	"freebsd/amd64":   "x86_64-freebsd",
	"freebsd/arm":     "arm-freebsd",
	"freebsd/arm64":   "aarch64-freebsd",
	"freebsd/riscv64": "riscv64-freebsd",
	"illumos/amd64":   "x86_64-illumos",
	"ios/amd64":       "x86_64-ios",
	"ios/arm64":       "aarch64-ios",
	"linux/386":       "x86-linux-musl",
	"linux/amd64":     "x86_64-linux-musl",
	"linux/arm":       "arm-linux-musl",
	"linux/arm64":     "aarch64-linux-musl",
	"linux/loong64":   "loongarch64-linux-musl",
	"linux/mips":      "mips-linux-musl",
	"linux/mips64":    "mips64-linux-muslabi64",
	"linux/mips64le":  "mips64el-linux-muslabi64",
	"linux/mipsle":    "mipsel-linux-musl",
	"linux/ppc64":     "powerpc64-linux-musl",
	"linux/ppc64le":   "powerpc64le-linux-musl",
	"linux/riscv64":   "riscv64-linux-musl",
	"linux/s390x":     "s390x-linux-musl",
	"linux/sparc64":   "sparc64-linux-musl",
	"netbsd/386":      "x86-netbsd",
	"netbsd/amd64":    "x86_64-netbsd",
	"netbsd/arm":     "arm-netbsd",
	"netbsd/arm64":    "aarch64-netbsd",
	"openbsd/386":     "x86-openbsd",
	"openbsd/amd64":   "x86_64-openbsd",
	"openbsd/arm":     "arm-openbsd",
	"openbsd/arm64":   "aarch64-openbsd",
	"openbsd/riscv64": "riscv64-openbsd",
	"windows/386":     "x86-windows-gnu",
	"windows/amd64":   "x86_64-windows-gnu",
	"windows/arm64":   "aarch64-windows-gnu",
}

func ZigTarget(goos, goarch string) (string, bool) {
	target, ok := logosZigTargets[goos+"/"+goarch]
	return target, ok
}

// StartupCgoEnabled reports the user CGO_ENABLED observed at process
// startup, before main.invoke injects the effective value into the process
// environment. Per-package cgo precedence must use this, not the live
// environment: after invoke the live value always looks explicitly set.
// It returns "" when the user set nothing; only "0" and "1" count as set.
func StartupCgoEnabled() string {
	return logosInitCGOEnabled
}

func ApplyLogosEnv(s *settings.Settings) {
	if !Logos {
		return
	}
	if s.Cgo.Opinion {
		BuildContext.CgoEnabled = s.Cgo.Enabled
	}
	CGOChanged = s.Cgo.Changed
	logosPreemptibleLoops = s.PreemptibleLoops
	logosApplyRawExperiment(s.Experiment)
	RefreshLogosPreemptible()
}

func zigCompiler(cmd, startup, kind string) string {
	if !BuildContext.CgoEnabled {
		return cmd
	}
	if startup != "" {
		return cmd
	}
	if (Goos == "android" || Goos == "ios") && configuredCompilerOnPath(cmd) {
		return cmd
	}
	if mobile := mobileCompiler(Goos, Goarch, runtime.GOOS+"/"+runtime.GOARCH, kind); mobile != "" {
		return mobile
	}
	if compilerOnPath(cmd) {
		return cmd
	}
	if _, err := pathcache.LookPath("zig"); err != nil {
		return cmd
	}
	if target, ok := ZigTarget(Goos, Goarch); ok {
		return "zig " + kind + " -target " + target
	}
	fmt.Fprintf(os.Stderr, "go: zig compiler fallback unsupported for target %s/%s; set CC explicitly\n", Goos, Goarch)
	os.Exit(2)
	return ""
}

// compilerOnPath reports whether cmd is the compiler a cgo build would
// actually run under the current PATH. The injected default may be an
// absolute path baked in at toolchain build time; an absolute path is
// present only when its own directory is on PATH, so hiding the default
// compiler from PATH still enables the zig fallback.
func compilerOnPath(cmd string) bool {
	found, err := pathcache.LookPath(cmd)
	if err != nil {
		return false
	}
	if !filepath.IsAbs(cmd) {
		return true
	}
	viaPath, err := pathcache.LookPath(filepath.Base(cmd))
	if err != nil {
		return false
	}
	want, err1 := os.Stat(found)
	got, err2 := os.Stat(viaPath)
	if err1 != nil || err2 != nil {
		return false
	}
	return os.SameFile(want, got)
}

// configuredCompilerOnPath reports whether cmd is an explicitly configured
// compiler present on PATH. Bare host fallback names (cc, c++, gcc, g++,
// clang, clang++) return false so mobile compiler discovery can still run;
// the discrimination uses the full first quoted word, not its basename, so
// an explicit path to one of those tools counts as configured.
func configuredCompilerOnPath(cmd string) bool {
	args, err := quoted.Split(cmd)
	if err != nil || len(args) == 0 {
		return false
	}
	switch args[0] {
	case "cc", "c++", "gcc", "g++", "clang", "clang++":
		return false
	}
	return compilerOnPath(args[0])
}

var androidTriples = map[string]string{
	"386":   "i686-linux-android",
	"amd64": "x86_64-linux-android",
	"arm":   "armv7a-linux-androideabi",
	"arm64": "aarch64-linux-android",
}

var appleSDKs par.Cache[string, bool]

func iosSDK(arch string) (sdk, clangArch string) {
	switch arch {
	case "amd64":
		return "iphonesimulator", "x86_64"
	case "arm64":
		return "iphoneos", "arm64"
	}
	return "", ""
}

func mobileCompiler(goos, goarch, host, kind string) string {
	tool := "clang"
	if kind == "c++" {
		tool = "clang++"
	}
	switch goos {
	case "android":
		return androidCompiler(goarch, host, tool)
	case "ios":
		sdk, arch := iosSDK(goarch)
		if (host != "darwin/amd64" && host != "darwin/arm64") || sdk == "" {
			return ""
		}
		if !appleSDKs.Do(sdk, func() bool {
			out, err := exec.Command("xcrun", "--sdk", sdk, "--show-sdk-path").Output()
			if err != nil {
				return false
			}
			info, err := os.Stat(strings.TrimSpace(string(out)))
			return err == nil && info.IsDir()
		}) {
			return ""
		}
		return "xcrun --sdk " + sdk + " " + tool + " -arch " + arch
	}
	return ""
}

func androidCompiler(goarch, host, tool string) string {
	triple := androidTriples[goarch]
	if triple == "" {
		return ""
	}
	switch host {
	case "darwin/amd64", "darwin/arm64", "linux/amd64":
	default:
		return ""
	}
	hostOS, _, _ := strings.Cut(host, "/")
	const androidAPI = "21"
	for _, key := range []string{"ANDROID_NDK_HOME", "ANDROID_NDK_ROOT"} {
		root := os.Getenv(key)
		if !filepath.IsAbs(root) {
			continue
		}
		bin := filepath.Join(root, "toolchains", "llvm", "prebuilt", hostOS+"-x86_64", "bin", triple+androidAPI+"-"+tool)
		if _, err := pathcache.LookPath(bin); err != nil {
			continue
		}
		if cmd, err := quoted.Join([]string{bin}); err == nil {
			return cmd
		}
	}
	return ""
}

func ZigCC(cc string) string {
	return zigCompiler(cc, logosInitCC, "cc")
}

func ZigCXX(cxx string) string {
	return zigCompiler(cxx, logosInitCXX, "c++")
}
