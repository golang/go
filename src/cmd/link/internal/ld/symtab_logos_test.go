// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ld

import (
	"cmd/internal/objabi"
	"cmd/internal/sys"
	"internal/platform"
	"internal/testenv"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"testing"

	"cmd/link/internal/loader"
	"cmd/link/internal/sym"
)

func TestLogosShouldPruneSyntheticDataSym(t *testing.T) {
	type tc struct {
		name          string
		pkg           string
		st            sym.SymKind
		contentHashed bool
		hasGoType     bool
		want          bool
	}
	cases := []tc{
		// Compiler- and linker-generated type/itab/func/string/map/closure records.
		{"type:*", "", sym.STYPE, false, false, true},
		{"type:main.Widget", "", sym.SRODATA, false, false, true},
		{"type:.namedata.*main.Widget", "", sym.SRODATA, true, false, true},
		{"type:.importpath.example.com/pkg.", "", sym.SRODATA, false, false, true},
		{"type:.gcmask.main.Widget", "", sym.SNOPTRBSS, false, false, true},
		{"go:itab.main.Widget,main.Runner", "", sym.SRODATA, false, false, true},
		{"go:func.*", "", sym.SPCLNTAB, false, false, true},
		{"go:funcdesc", "", sym.SGOFUNC, false, false, true},
		{"go:func.example", "", sym.SRODATA, false, false, true},
		{"go:string.*", "", sym.SGOSTRING, false, false, true},
		{"go:string.abc", "", sym.SRODATA, true, false, true},
		{"go:map.zero", "", sym.SRODATA, false, false, true},
		{"go:main.inittasks", "", sym.SNOPTRDATA, false, false, true},
		{"go:runtime.inittasks", "", sym.SNOPTRDATA, false, false, true},
		{"main.fn·f", "main", sym.SGOFUNC, false, false, true},

		// Text functions (including generated equality/hash functions) are NEVER pruned.
		{"type:.eq.main.Widget", "", sym.STEXT, false, false, false},
		{"type:.eq.SS", "", sym.STEXT, false, false, false},
		{"type:.hash.main.Widget", "", sym.STEXT, false, false, false},
		{"main.TargetFunc", "main", sym.STEXT, false, false, false},

		// Double-dot compiler-synthetic descriptors (with or without Aux GoType,
		// including inside packages whose import paths also contain `..`).
		{"main..stmp_0", "main", sym.SRODATA, false, false, true},
		{"main..stmp_typed", "main", sym.SDATA, false, true, true},
		{"runtime..stmp_42", "runtime", sym.SDATA, false, true, true},
		{"example.com/pkg..stmp_42", "example.com/pkg", sym.SNOPTRDATA, false, false, true},
		{"example.com/a..dict/pkg..stmp_42", "example.com/a..dict/pkg", sym.SNOPTRDATA, false, true, true},
		{"example.com/pkg..inittask", "example.com/pkg", sym.SNOPTRDATA, false, false, true},
		{"example.com/a..dict/pkg..inittask", "example.com/a..dict/pkg", sym.SNOPTRDATA, false, false, true},
		{"example.com/pkg.generic..dict.int", "example.com/pkg", sym.SRODATA, false, true, true},
		{"example.com/a..dict/pkg.generic..dict.int", "example.com/a..dict/pkg", sym.SRODATA, false, true, true},
		{"main.(*Box[example.com/a..dict/pkg.Item]).Run..dict", "main", sym.SRODATA, false, true, true},
		{"main..typeAssert.0", "main", sym.SDATA, false, true, true},
		{"fmt..interfaceSwitch.1", "fmt", sym.SDATA, false, true, true},
		{"runtime..interfaceSwitch.0", "runtime", sym.SDATA, false, true, true},
		{"runtime..gobytes.2", "runtime", sym.SNOPTRDATA, false, false, true},

		// Content-addressable Hashed64 / Hashed literal pools and GC bitmaps.
		{"$f64.3ff0000000000000", "", sym.SRODATA, true, false, true},
		{"$f32.3f800000", "", sym.SRODATA, true, false, true},
		{"$i32.0000002a", "", sym.SRODATA, true, false, true},
		{"$i64.000000000000002a", "", sym.SRODATA, true, false, true},
		{"$i128.0000000000000000000000000000002a", "", sym.SRODATA, true, false, true},
		{"gclocals·1234abcd", "", sym.SRODATA, true, false, true},
		{"gcargs·5678ef01", "", sym.SRODATA, true, false, true},

		// User globals whose names or package import-path segments share suffixes or
		// double-dot substrings with compiler metadata must NEVER be pruned.
		{"main.arginfo0", "main", sym.SNOPTRDATA, false, false, false},
		{"main.arginfo0", "main", sym.SRODATA, false, false, false},
		{"main.arginfo1", "main", sym.SRODATA, false, false, false},
		{"main.argliveinfo", "main", sym.SRODATA, false, false, false},
		{"main.wrapnil", "main", sym.SNOPTRDATA, false, false, false},
		{"main.stkobj", "main", sym.SDATA, false, false, false},
		{"main.opendefer", "main", sym.SBSS, false, false, false},
		{"example.com/dict.DefaultTable", "example.com/dict", sym.SRODATA, false, false, false},
		{"example.com/a..dict/pkg.Counter", "example.com/a..dict/pkg", sym.SNOPTRDATA, false, true, false},
		{"example.com/a..dict/pkg.Counter", "", sym.SNOPTRDATA, false, false, false},
		{"example.com/a..stmp_0/pkg.Counter", "example.com/a..stmp_0/pkg", sym.SNOPTRDATA, false, true, false},
		{"example.com/a..inittask/pkg.Counter", "example.com/a..inittask/pkg", sym.SNOPTRDATA, false, true, false},
		{"example.com/a..typeAssert.0/pkg.Counter", "example.com/a..typeAssert.0/pkg", sym.SDATA, false, true, false},
		{"example.com/a..interfaceSwitch.0/pkg.Counter", "example.com/a..interfaceSwitch.0/pkg", sym.SDATA, false, true, false},
		{"example.com/a..gobytes.0/pkg.Counter", "example.com/a..gobytes.0/pkg", sym.SNOPTRDATA, false, true, false},
		{objabi.PathToPrefix("example.com/sub..dict") + ".Counter", "example.com/sub..dict", sym.SNOPTRDATA, false, true, false},
		{objabi.PathToPrefix("example.com/sub..dict") + ".Counter", "", sym.SNOPTRDATA, false, true, false},
		{"example.com/map/init.Value", "example.com/map/init", sym.SRODATA, false, false, false},
		{"gclocals.UserTable", "gclocals", sym.SRODATA, false, false, false},
		{"gcargs.UserTable", "gcargs", sym.SRODATA, false, false, false},
		{"$f64.not_content_hashed", "", sym.SRODATA, false, false, false},
		{"$f64.3ff0000000000000", "", sym.SRODATA, true, true, false},
		{"$f64.3ff0000000000000", "", sym.SDATA, true, false, false},

		// Runtime, buildinfo, FIPS-140, link, and plugin markers are always preserved.
		{"main.GlobalCounter", "main", sym.SNOPTRDATA, false, true, false},
		{"runtime.buildVersion", "runtime", sym.SRODATA, false, false, false},
		{"runtime.modinfo", "runtime", sym.SRODATA, false, false, false},
		{"runtime.pclntab", "runtime", sym.SRODATA, false, false, false},
		{"runtime.data", "runtime", sym.SDATA, false, false, false},
		{"runtime..inittask", "runtime", sym.SNOPTRDATA, false, false, false},
		{"go:buildid", "", sym.SRODATA, false, false, false},
		{"go:buildinfo", "", sym.SDATA, false, false, false},
		{"go:buildinfo.ref", "", sym.SRODATA, false, false, false},
		{"go:fipsinfo", "", sym.SDATA, false, false, false},
		{"go:textfipsstart", "", sym.SRODATA, false, false, false},
		{"go:textfipsend", "", sym.SRODATA, false, false, false},
		{"go:rodatafipsstart", "", sym.SRODATA, false, false, false},
		{"go:rodatafipsend", "", sym.SRODATA, false, false, false},
		{"go:noptrdatafipsstart", "", sym.SNOPTRDATA, false, false, false},
		{"go:noptrdatafipsend", "", sym.SNOPTRDATA, false, false, false},
		{"go:datafipsstart", "", sym.SDATA, false, false, false},
		{"go:datafipsend", "", sym.SDATA, false, false, false},
		{"go:link.abihashbytes", "", sym.SRODATA, false, false, false},
		{"go:plugin.tabs", "", sym.SRODATA, false, false, false},
	}
	for _, c := range cases {
		if got := logosShouldPruneSyntheticDataSymInPkg(c.name, c.pkg, c.st, c.contentHashed, c.hasGoType); got != c.want {
			t.Errorf("logosShouldPruneSyntheticDataSymInPkg(%q, pkg=%q, %v, hashed=%v, typed=%v) = %v, want %v",
				c.name, c.pkg, c.st, c.contentHashed, c.hasGoType, got, c.want)
		}
		if got := logosShouldPruneSyntheticDataSym(c.name, c.st, c.contentHashed, c.hasGoType); got != c.want {
			t.Errorf("logosShouldPruneSyntheticDataSym(%q, %v, hashed=%v, typed=%v) = %v, want %v",
				c.name, c.st, c.contentHashed, c.hasGoType, got, c.want)
		}
	}
}

func TestLogosExtCarriersRejectsUnreachableAndHiddenSyms(t *testing.T) {
	savedCarriers := CarrierSymByType
	t.Cleanup(func() {
		CarrierSymByType = savedCarriers
	})
	CarrierSymByType = [sym.SFirstUnallocated]struct {
		Sym  loader.Sym
		Size int64
	}{}

	er := loader.ErrorReporter{}
	ldr := loader.NewLoader(0, &er)
	ctxt := &Link{
		Arch:      sys.ArchAMD64,
		HeadType:  objabi.Hlinux,
		BuildMode: BuildModeExe,
		LinkMode:  LinkExternal,
		loader:    ldr,
	}

	unreachNoptr := ldr.LookupOrCreateSym("runtime.noptrdata", 0)
	ldr.SetAttrReachable(unreachNoptr, false)

	reachData := ldr.CreateSymForUpdate("runtime.data", 0).Sym()

	staleRodata := ldr.LookupOrCreateSym("stale.rodata", 0)
	ldr.SetAttrReachable(staleRodata, false)
	CarrierSymByType[sym.SRODATA].Sym = staleRodata

	hiddenType := ldr.CreateSymForUpdate("type:*", 0).Sym()
	ldr.SetAttrNotInSymbolTable(hiddenType, true)
	CarrierSymByType[sym.STYPE].Sym = hiddenType

	preExistingGroup := ldr.LookupOrCreateSym("go:rodata.*", 0)
	ldr.SetAttrReachable(preExistingGroup, false)
	ldr.SetAttrNotInSymbolTable(preExistingGroup, true)

	ec := newLogosExtCarriers(ctxt)
	if ec.noptrdata != 0 {
		t.Fatalf("expected unreachable runtime.noptrdata to be rejected, got %d", ec.noptrdata)
	}
	if ec.data != reachData {
		t.Fatalf("expected reachable runtime.data (%d), got %d", reachData, ec.data)
	}
	if ec.rodata != 0 {
		t.Fatalf("expected unreachable CarrierSymByType[SRODATA] to be rejected, got %d", ec.rodata)
	}

	target := ldr.CreateSymForUpdate("main..stmp_0", 0).Sym()
	if got := ec.carrierFor(target, sym.STYPE); got != 0 {
		t.Fatalf("expected hidden STYPE carrier to be rejected, got %d", got)
	}

	unreachType := ldr.LookupOrCreateSym("type:unreach", 0)
	ldr.SetAttrReachable(unreachType, false)
	CarrierSymByType[sym.STYPE].Sym = unreachType
	if got := ec.carrierFor(target, sym.STYPE); got != 0 {
		t.Fatalf("expected unreachable STYPE carrier to be rejected, got %d", got)
	}

	gotRodata := ec.carrierFor(target, sym.SRODATA)
	if gotRodata == 0 {
		t.Fatal("expected SRODATA group carrier to be created")
	}
	if !ldr.AttrReachable(gotRodata) || ldr.AttrNotInSymbolTable(gotRodata) {
		t.Fatalf("expected synthesized SRODATA carrier %d to be reachable and in symtab", gotRodata)
	}
	if CarrierSymByType[sym.SRODATA].Sym != gotRodata {
		t.Fatalf("CarrierSymByType[SRODATA].Sym = %d, want %d", CarrierSymByType[sym.SRODATA].Sym, gotRodata)
	}
}

func TestLogosOmitWasmProducerSec(t *testing.T) {
	oldS, oldSym := *FlagS, *flagLogosSymstrip
	t.Cleanup(func() {
		*FlagS, *flagLogosSymstrip = oldS, oldSym
	})

	*FlagS, *flagLogosSymstrip = false, false
	if LogosOmitWasmProducerSec() {
		t.Fatal("expected false when neither -s nor -logos.symstrip is set")
	}

	*FlagS, *flagLogosSymstrip = false, true
	if !LogosOmitWasmProducerSec() {
		t.Fatal("expected true when -logos.symstrip is set")
	}

	*FlagS, *flagLogosSymstrip = true, false
	if !LogosOmitWasmProducerSec() {
		t.Fatal("expected true when -s is set")
	}
}

func TestLogosDarwinHostlinkStripArgs(t *testing.T) {
	oldS, oldDebugS := *FlagS, debug_s
	t.Cleanup(func() {
		*FlagS, debug_s = oldS, oldDebugS
	})

	darwin := &Link{HeadType: objabi.Hdarwin, BuildMode: BuildModeExe}
	linux := &Link{HeadType: objabi.Hlinux, BuildMode: BuildModeExe}
	plugin := &Link{HeadType: objabi.Hdarwin, BuildMode: BuildModePlugin}
	carchive := &Link{HeadType: objabi.Hdarwin, BuildMode: BuildModeCArchive}

	*FlagS, debug_s = false, false
	if got := logosDarwinHostlinkStripArgs(darwin); len(got) != 0 {
		t.Fatalf("unstripped darwin args = %v, want empty", got)
	}

	*FlagS, debug_s = true, false
	if got := logosDarwinHostlinkStripArgs(darwin); !slices.Equal(got, []string{"-Wl,-S"}) {
		t.Fatalf("stripped darwin args = %v, want [-Wl,-S]", got)
	}
	if got := logosDarwinHostlinkStripArgs(linux); len(got) != 0 {
		t.Fatalf("linux args = %v, want empty", got)
	}
	if got := logosDarwinHostlinkStripArgs(plugin); len(got) != 0 {
		t.Fatalf("darwin plugin args = %v, want empty", got)
	}
	if got := logosDarwinHostlinkStripArgs(carchive); len(got) != 0 {
		t.Fatalf("darwin c-archive args = %v, want empty", got)
	}
}

func TestLogosSymstripEndToEndInternalAndExternal(t *testing.T) {
	testenv.MustHaveGoBuild(t)
	if runtime.GOOS == "aix" || runtime.GOOS == "js" || runtime.GOOS == "wasip1" {
		t.Skipf("-logos.symstrip is inactive on %s", runtime.GOOS)
	}

	goTool := testenv.GoToolPath(t)
	dir := t.TempDir()
	writeFile := func(rel, content string) {
		t.Helper()
		full := filepath.Join(dir, rel)
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	runCmd := func(t *testing.T, workDir string, envExtra []string, name string, args ...string) string {
		t.Helper()
		cmd := exec.Command(name, args...)
		cmd.Dir = workDir
		if len(envExtra) > 0 {
			cmd.Env = append(os.Environ(), envExtra...)
		}
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("%s %v failed: %v\n%s", name, args, err, out)
		}
		return string(out)
	}

	t.Run("internal", func(t *testing.T) {
		appDir := filepath.Join(dir, "internalapp")
		writeFile("internalapp/go.mod", "module example.com/internalstrip\n\ngo 1.27\n")
		writeFile("internalapp/a..dict/pkg/pkg.go", `package pkg

var Counter = 5

//go:noinline
func Bump(v int) int {
	return v + Counter
}
`)
		writeFile("internalapp/main.go", `package main

import (
	"fmt"
	"reflect"

	"example.com/internalstrip/a..dict/pkg"
)

type Greeter interface {
	Greet() string
	Scale(float64) float64
}

type KeyPair struct {
	Tag string
	Seq [2]string
}

type Metric[T ~int | ~float64] struct {
	Name string
	Val  T
}

func (m Metric[T]) Greet() string           { return "m:" + m.Name }
func (m Metric[T]) Scale(x float64) float64 { return x * float64(m.Val) * 3.141592653589793 }

var (
	arginfo0  = 10
	wrapnil   = 20
	stkobj    = 6
	opendefer = 1
)

//go:noinline
func TargetFunc[T ~int | ~float64](xs []T) T {
	var acc T
	for _, x := range xs {
		acc += x
	}
	return acc
}

//go:noinline
func Dispatch(code int, v any) string {
	switch code {
	case 0:
		return "c0"
	case 1:
		return "c1"
	case 2:
		return "c2"
	case 3:
		return "c3"
	case 4:
		return "c4"
	case 5:
		return "c5"
	}
	switch x := v.(type) {
	case Greeter:
		return x.Greet()
	case fmt.Stringer:
		return x.String()
	default:
		return "other"
	}
}

func main() {
	m := map[KeyPair]int{{Tag: "k", Seq: [2]string{"a", "b"}}: pkg.Bump(arginfo0 + wrapnil + stkobj + opendefer)}
	var g Greeter = Metric[float64]{Name: "ok", Val: 1.41421356237}
	if _, ok := g.(Metric[float64]); !ok {
		panic("bad assert")
	}
	f := TargetFunc([]float64{1.25, 2.75})
	i := TargetFunc([]int{1, m[KeyPair{Tag: "k", Seq: [2]string{"a", "b"}}]})
	fmt.Printf("%s|%.2f|%d|%s\n", Dispatch(99, g), g.Scale(f), i, reflect.TypeOf(g).Name())
}
`)

		binBase := filepath.Join(appDir, "app_base.exe")
		binStrip := filepath.Join(appDir, "app_strip.exe")
		runCmd(t, appDir, []string{"CGO_ENABLED=0"}, goTool, "build", "-ldflags=-w -logos.symstrip=false", "-o", binBase, ".")
		runCmd(t, appDir, []string{"CGO_ENABLED=0"}, goTool, "build", "-ldflags=-w -logos.symstrip", "-o", binStrip, ".")

		if got := strings.TrimSpace(runCmd(t, appDir, nil, binStrip)); got != "m:ok|17.77|43|Metric[float64]" {
			t.Fatalf("unexpected stripped binary output %q", got)
		}
		if ver := runCmd(t, appDir, nil, goTool, "version", "-m", binStrip); !strings.Contains(ver, "example.com/internalstrip") {
			t.Fatalf("go version -m missing module metadata:\n%s", ver)
		}

		nmBase := runCmd(t, appDir, nil, goTool, "tool", "nm", binBase)
		nmStrip := runCmd(t, appDir, nil, goTool, "tool", "nm", binStrip)
		if len(strings.Split(strings.TrimSpace(nmStrip), "\n")) >= len(strings.Split(strings.TrimSpace(nmBase), "\n")) {
			t.Fatalf("expected stripped internal binary to have fewer symbols than baseline")
		}

		for _, wantRe := range []string{
			`(?m)\smain\.main$`,
			`(?m)\smain\.Dispatch$`,
			`(?m)\s[tT]\stype:\.eq\.`,
			`(?m)\smain\.arginfo0$`,
			`(?m)\smain\.wrapnil$`,
			`(?m)\smain\.stkobj$`,
			`(?m)\smain\.opendefer$`,
			`(?m)\sruntime\.\.inittask$`,
			`(?m)\sexample\.com/internalstrip/a\.\.dict/pkg\.Counter$`,
		} {
			if !regexp.MustCompile(wantRe).MatchString(nmStrip) {
				t.Errorf("expected preserved symbol matching %s in internal nm output", wantRe)
			}
		}
		for _, forbid := range []string{
			"type:*",
			"go:itab.",
			"go:func.*",
			"go:funcdesc",
			"go:string.*",
			"$f64.",
			"$f32.",
			"..stmp_",
			"TargetFunc..dict",
			"fmt..inittask",
			"pkg..inittask",
			"..typeAssert.",
			"..interfaceSwitch.",
			"main.Dispatch.arginfo",
		} {
			if strings.Contains(nmStrip, forbid) {
				t.Errorf("expected synthetic symbol pattern %q to be pruned from internal nm output", forbid)
			}
		}
	})

	t.Run("cgo_external", func(t *testing.T) {
		testenv.MustHaveCGO(t)
		cgoDir := filepath.Join(dir, "cgoapp")
		writeFile("cgoapp/go.mod", "module example.com/cgostrip\n\ngo 1.27\n")
		writeFile("cgoapp/main.go", `package main

/*
extern int GoCallback(int x);
static int invoke_cb(int x) {
	return GoCallback(x + 5);
}
*/
import "C"

import (
	"fmt"
	"reflect"
)

type Worker interface {
	Compute(float64) float64
}

type Scaler[T ~float64] struct {
	K T
}

func (s Scaler[T]) Compute(v float64) float64 {
	return float64(s.K)*v + 2.718281828459045
}

var (
	arginfo0  = 7
	wrapnil   = 8
	stkobj    = 9
	opendefer = 10
)

//export GoCallback
func GoCallback(x C.int) C.int {
	return x*2 + C.int(arginfo0+wrapnil+stkobj+opendefer)
}

//go:noinline
func JumpAndSwitch(k int, anyVal any) float64 {
	base := 0.0
	switch k {
	case 0:
		base = 1.1
	case 1:
		base = 2.2
	case 2:
		base = 3.3
	case 3:
		base = 4.4
	case 4:
		base = 5.5
	case 5:
		base = 6.6
	}
	switch w := anyVal.(type) {
	case Worker:
		return w.Compute(base)
	case float64:
		return w + base
	default:
		return base
	}
}

func main() {
	var w Worker = Scaler[float64]{K: 1.61803398875}
	if _, ok := w.(Scaler[float64]); !ok {
		panic("bad assert")
	}
	got := int(C.invoke_cb(10))
	val := JumpAndSwitch(3, w)
	fmt.Printf("cgo=%d|val=%.4f|type=%s\n", got, val, reflect.TypeOf(w).Name())
}
`)

		modes := []struct {
			name string
			args []string
		}{
			{"exe", nil},
		}
		if platform.BuildModeSupported(runtime.Compiler, "pie", runtime.GOOS, runtime.GOARCH) {
			modes = append(modes, struct {
				name string
				args []string
			}{"pie", []string{"-buildmode=pie"}})
		}

		for _, m := range modes {
			t.Run(m.name, func(t *testing.T) {
				binBase := filepath.Join(cgoDir, "cgo_base_"+m.name+".exe")
				binStrip := filepath.Join(cgoDir, "cgo_strip_"+m.name+".exe")
				baseArgs := append([]string{"build"}, m.args...)
				baseArgs = append(baseArgs, "-ldflags=-w -logos.symstrip=false", "-o", binBase, ".")
				stripArgs := append([]string{"build"}, m.args...)
				stripArgs = append(stripArgs, "-ldflags=-w -logos.symstrip", "-o", binStrip, ".")

				runCmd(t, cgoDir, []string{"CGO_ENABLED=1"}, goTool, baseArgs...)
				runCmd(t, cgoDir, []string{"CGO_ENABLED=1"}, goTool, stripArgs...)

				if got := strings.TrimSpace(runCmd(t, cgoDir, nil, binStrip)); got != "cgo=64|val=9.8376|type=Scaler[float64]" {
					t.Fatalf("unexpected cgo %s output %q", m.name, got)
				}
				if ver := runCmd(t, cgoDir, nil, goTool, "version", "-m", binStrip); !strings.Contains(ver, "example.com/cgostrip") {
					t.Fatalf("go version -m missing module metadata on cgo %s:\n%s", m.name, ver)
				}

				nmBase := runCmd(t, cgoDir, nil, goTool, "tool", "nm", binBase)
				nmStrip := runCmd(t, cgoDir, nil, goTool, "tool", "nm", binStrip)
				baseLines := len(strings.Split(strings.TrimSpace(nmBase), "\n"))
				stripLines := len(strings.Split(strings.TrimSpace(nmStrip), "\n"))
				if stripLines >= baseLines {
					t.Fatalf("expected cgo %s stripped symbol count (%d) < baseline (%d)", m.name, stripLines, baseLines)
				}

				for _, wantRe := range []string{
					`(?m)\s_?GoCallback$`,
					`(?m)\smain\.JumpAndSwitch$`,
					`(?m)\smain\.arginfo0$`,
					`(?m)\smain\.wrapnil$`,
					`(?m)\smain\.stkobj$`,
					`(?m)\smain\.opendefer$`,
				} {
					if !regexp.MustCompile(wantRe).MatchString(nmStrip) {
						t.Errorf("expected preserved symbol matching %s in cgo %s nm output", wantRe, m.name)
					}
				}
				for _, forbid := range []string{
					"$f64.",
					"$f32.",
					"go:func.*",
					"..typeAssert.",
					"..interfaceSwitch.",
					"main..stmp_",
					"main.JumpAndSwitch.arginfo",
					"main.JumpAndSwitch.jump",
				} {
					if strings.Contains(nmStrip, forbid) {
						t.Errorf("expected synthetic symbol pattern %q to be pruned from cgo %s nm output", forbid, m.name)
					}
				}
			})
		}
	})
}
