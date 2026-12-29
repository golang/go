// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ld

import (
	"cmd/link/internal/loader"
	"internal/testenv"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestLogosReflectOptActivationAndClassifiers(t *testing.T) {
	origOpt := *flagLogosReflectOpt
	defer func() {
		*flagLogosReflectOpt = origOpt
	}()

	er := loader.ErrorReporter{}
	ctxt := &Link{
		BuildMode: BuildModeExe,
		loader:    loader.NewLoader(0, &er),
	}
	*flagLogosReflectOpt = false
	if logosReflectOptEnabled(ctxt) {
		t.Fatal("expected plain go link default (-logos.reflectopt=false) to keep logosReflectOpt disabled")
	}
	if !logosKeepTypelinks(ctxt) {
		t.Fatal("expected logosKeepTypelinks to stay true when -logos.reflectopt is false")
	}

	*flagLogosReflectOpt = true
	if !logosReflectOptEnabled(ctxt) {
		t.Fatal("expected -logos.reflectopt to enable optimization for static exe")
	}
	if logosKeepTypelinks(ctxt) {
		t.Fatal("expected logosKeepTypelinks to be false when no typelink consumer is reachable")
	}

	tlConsumer := ctxt.loader.CreateSymForUpdate("reflect.typesByString", abiInternalVer)
	tlConsumer.SetReachable(false)
	if logosKeepTypelinks(ctxt) {
		t.Fatal("expected unreachable typelink consumer symbol not to retain typelinks")
	}
	tlConsumer.SetReachable(true)
	if !logosKeepTypelinks(ctxt) {
		t.Fatal("expected reachable reflect.typesByString to retain typelinks")
	}

	for _, blocked := range []*Link{
		{BuildMode: BuildModePlugin},
		{BuildMode: BuildModeShared},
		{BuildMode: BuildModeExe, canUsePlugins: true},
		{BuildMode: BuildModeExe, linkShared: true},
	} {
		if logosReflectOptEnabled(blocked) {
			t.Fatalf("expected %+v to disable logosReflectOpt", blocked)
		}
	}

	if !logosIsAnyReflectSym("reflect.ValueOf") || !logosIsAnyReflectSym("internal/reflectlite.TypeOf") {
		t.Fatal("expected reflect and reflectlite symbols to be recognized")
	}
	if logosIsAnyReflectSym("runtime.convT") {
		t.Fatal("did not expect runtime.convT to count as reflect package symbol")
	}
	if !logosIsMethodSigInspectorSym("reflect.(*rtype).Method") ||
		!logosIsMethodSigInspectorSym("reflect.Value.Method") ||
		!logosIsMethodSigInspectorSym("reflect.StructOf") {
		t.Fatal("expected method signature inspector symbols to be recognized")
	}
	if logosIsMethodSigInspectorSym("reflect.TypeOf") {
		t.Fatal("did not expect reflect.TypeOf to trigger full method signature retention")
	}
	if !logosIsPtrElemChildIfaceSym("internal/reflectlite.Value.assignTo") ||
		logosIsPtrElemChildIfaceSym("internal/reflectlite.TypeOf") ||
		logosIsFullChildIfaceSym("internal/reflectlite.Value.assignTo") {
		t.Fatal("expected internal/reflectlite.Value.assignTo to activate only pointer-element ChildIface tier")
	}
	if !logosIsFullChildIfaceSym("reflect.valueInterface") ||
		!logosIsFullChildIfaceSym("reflect.TypeAssert[io.Reader]") ||
		logosIsFullChildIfaceSym("reflect.DeepEqual") {
		t.Fatal("unexpected full ChildIface symbol classification")
	}
}

func TestLogosReflectOptEndToEndPruningAndSize(t *testing.T) {
	testenv.MustHaveGoBuild(t)

	logosBin := filepath.Join(testenv.GOROOT(t), "bin", "logos")
	if _, err := os.Stat(logosBin); err != nil {
		t.Skipf("logos driver not present at %s: %v", logosBin, err)
	}

	const indexedMethodProg = `package main

import "reflect"

type HeavyService struct {
	ID      int64  ` + "`json:\"id\" db:\"service_id\"`" + `
	Title   string ` + "`json:\"title\"`" + `
	Enabled bool
}

var sink [32]int

//go:noinline
func (h HeavyService) UnusedHeavyReportA() string {
	var buf [256]byte
	for i := range buf {
		buf[i] = byte((int(h.ID) + i*13) & 0x7f)
	}
	sink[0] = int(buf[17])
	return h.Title + ":" + string(buf[:32])
}

//go:noinline
func (h HeavyService) UnusedHeavyReportB() int64 {
	acc := h.ID
	for i := 1; i <= 64; i++ {
		acc = acc*31 + int64(i^len(h.Title))
	}
	sink[1] = int(acc)
	return acc
}

//go:noinline
func (h HeavyService) ChosenPing() int64 {
	return h.ID + 99
}

func main() {
	svc := HeavyService{ID: 7, Title: "alpha", Enabled: true}
	if reflect.TypeFor[HeavyService]().Name() != "HeavyService" {
		panic("bad Name")
	}
	if reflect.TypeFor[HeavyService]().String() != "main.HeavyService" {
		panic("bad String")
	}
	if !reflect.TypeOf(svc).Comparable() || reflect.TypeOf(svc).NumField() != 3 {
		panic("bad Comparable/NumField")
	}
	if reflect.TypeFor[HeavyService]().Field(0).Tag.Get("db") != "service_id" {
		panic("bad StructTag.Get")
	}
	if reflect.ValueOf(svc).Field(0).Int() != 7 || reflect.ValueOf(svc).FieldByName("Title").String() != "alpha" {
		panic("bad Value.Field/FieldByName")
	}
	if reflect.ValueOf(svc).IsZero() || !reflect.ValueOf(HeavyService{}).IsZero() {
		panic("bad IsZero")
	}
	if !reflect.DeepEqual(svc, HeavyService{ID: 7, Title: "alpha", Enabled: true}) {
		panic("bad DeepEqual")
	}
	res := reflect.ValueOf(svc).Method(0).Interface().(func() int64)()
	m := reflect.TypeFor[HeavyService]().Method(0)
	res2 := m.Func.Call([]reflect.Value{reflect.ValueOf(svc)})[0].Int()
	res3 := reflect.TypeFor[HeavyService]().Method(0).Func.Call([]reflect.Value{reflect.ValueOf(svc)})[0].Int()
	if res != 106 || res2 != 106 || res3 != 106 {
		panic("bad Method(0)")
	}
	println("ok", res)
}
`

	const pureFoldProg = `package main

import "reflect"

type Config struct {
	Port int64  ` + "`json:\"port\" env:\"APP_PORT\"`" + `
	Host string ` + "`json:\"host\"`" + `
}

func main() {
	cfg := Config{Port: 8080, Host: "localhost"}
	t := reflect.TypeFor[Config]()
	v := reflect.ValueOf(cfg)
	alloc := reflect.New(t).Interface().(*Config)
	alloc.Port = reflect.ValueOf(cfg).Field(0).Int()
	alloc.Host = reflect.ValueOf(cfg).FieldByName("Host").String()
	if t.Name() != "Config" || !v.Type().Comparable() || v.NumField() != 2 {
		panic("bad type meta")
	}
	if t.Field(0).Tag.Get("env") != "APP_PORT" {
		panic("bad tag")
	}
	if reflect.ValueOf(*alloc).IsZero() || !reflect.DeepEqual(*alloc, cfg) {
		panic("bad value check")
	}
	println("folded", alloc.Host, alloc.Port)
}
`

	// Edge-case semantics suite covering statement-position folding, go/defer
	// calls, inlined user helpers with TypeFor, defined pointer type assertions,
	// blank-field DeepEqual, unhashable map-literal panics, interface-field
	// Value.NumMethod, and dynamic typelink consumers (reflect.PointerTo / SliceOf).
	const semanticsProg = `package main

import (
	"io"
	"math"
	"reflect"
	"sync"
	"unsafe"
)

type DefinedPtr *int

type BlankFloat struct {
	_ float64
	X int
}

type Holder struct {
	R io.Reader
}

var helperSteps int

func pickHelperType(flag bool) reflect.Type {
	helperSteps++
	if flag {
		return reflect.TypeFor[int]()
	}
	return reflect.TypeFor[string]()
}

func mustPanic(label string, fn func()) {
	defer func() {
		if recover() == nil {
			panic("expected panic in " + label)
		}
	}()
	fn()
}

func stmtAndGoDefer(x, y int) {
	reflect.DeepEqual(x, y)
	reflect.TypeOf(0).Kind()
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		defer reflect.DeepEqual(x, y)
		reflect.TypeFor[Holder]().Name()
	}()
	wg.Wait()
}

//go:noinline
func dynType(t reflect.Type) reflect.Type {
	return t
}

func main() {
	stmtAndGoDefer(1, 1)

	// Inlined user helper calling reflect.TypeFor conditionally must preserve
	// side effects and dynamic branch selection.
	if got := pickHelperType(false).Name(); got != "string" || helperSteps != 1 {
		panic("bad inlined helper: " + got)
	}

	// Defined pointer type assertion on reflect.New must still panic (*int != DefinedPtr).
	mustPanic("defined-ptr-assert", func() {
		_ = reflect.New(reflect.TypeFor[int]()).Interface().(DefinedPtr)
	})

	// Blank struct field holding NaN must make reflect.DeepEqual(b, b) false.
	var bf BlankFloat
	*(*float64)(unsafe.Pointer(&bf)) = math.NaN()
	bf.X = 42
	if reflect.DeepEqual(bf, bf) {
		panic("expected DeepEqual on NaN blank field to be false")
	}

	// Non-empty map literal with unhashable interface key must still panic.
	mustPanic("unhashable-map-key", func() {
		var key any = []int{1}
		_ = reflect.TypeOf(map[any]int{key: 1}).Name()
	})

	// Interface-typed struct field Value.NumMethod must return the interface's method count (1).
	var h Holder
	if n := reflect.ValueOf(h).Field(0).NumMethod(); n != 1 {
		panic("expected io.Reader field NumMethod == 1")
	}

	// Dynamic reflect.PointerTo and reflect.SliceOf must retain typelinks so
	// they resolve precompiled *Holder and []Holder descriptors when linked.
	pt := reflect.PointerTo(dynType(reflect.TypeFor[Holder]()))
	st := reflect.SliceOf(dynType(reflect.TypeFor[Holder]()))
	if pt != reflect.TypeFor[*Holder]() || st != reflect.TypeFor[[]Holder]() {
		panic("PointerTo/SliceOf mismatch without typelinks")
	}

	println("semantics-ok")
}
`

	env := append(os.Environ(), "GOPROXY=off", "GOTOOLCHAIN=local", "GOROOT="+testenv.GOROOT(t))

	buildAndInspect := func(name, src, logosToml, wantOut string, extraArgs ...string) (strippedSize int64, nmOut string) {
		dir := filepath.Join(t.TempDir(), name)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module example.com/reflectsize\n\ngo 1.27\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "main.go"), []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
		if logosToml != "" {
			if err := os.WriteFile(filepath.Join(dir, "logos.toml"), []byte(logosToml), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		fullExe := filepath.Join(dir, name+".full.exe")
		buildArgs := append([]string{"build"}, extraArgs...)
		buildArgs = append(buildArgs, "-o", fullExe, ".")
		cmd := exec.Command(logosBin, buildArgs...)
		cmd.Dir = dir
		cmd.Env = env
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("logos build (%s) failed: %v\n%s", name, err, out)
		}
		nmCmd := exec.Command(logosBin, "tool", "nm", "-size", fullExe)
		nmCmd.Env = env
		nmBytes, err := nmCmd.CombinedOutput()
		if err != nil {
			t.Fatalf("logos tool nm (%s) failed: %v\n%s", name, err, nmBytes)
		}

		stripExe := filepath.Join(dir, name+".strip.exe")
		sArgs := append([]string{"build"}, extraArgs...)
		sArgs = append(sArgs, "-ldflags=-s -w", "-o", stripExe, ".")
		scmd := exec.Command(logosBin, sArgs...)
		scmd.Dir = dir
		scmd.Env = env
		if out, err := scmd.CombinedOutput(); err != nil {
			t.Fatalf("logos stripped build (%s) failed: %v\n%s", name, err, out)
		}
		run := exec.Command(stripExe)
		out, err := run.CombinedOutput()
		if err != nil || strings.TrimSpace(string(out)) != wantOut {
			t.Fatalf("run %s failed: err=%v out=%q", name, err, out)
		}
		st, err := os.Stat(stripExe)
		if err != nil {
			t.Fatal(err)
		}
		sz := st.Size()
		_ = os.Remove(fullExe)
		_ = os.Remove(stripExe)
		return sz, string(nmBytes)
	}

	noOptSize, noOptNM := buildAndInspect("indexed_noopt", indexedMethodProg, "[build]\nreflect_opt = false\n", "ok 106")
	optSize, optNM := buildAndInspect("indexed_opt", indexedMethodProg, "", "ok 106")

	t.Logf("indexed reflect.Value.Method(0) + Type.Method(0) stripped size: reflect_opt=false -> %d bytes, reflect_opt=true -> %d bytes (saved %d bytes / %.1f KiB)",
		noOptSize, optSize, noOptSize-optSize, float64(noOptSize-optSize)/1024.0)

	if optSize >= noOptSize {
		t.Fatalf("expected reflect_opt=true (%d bytes) < reflect_opt=false (%d bytes)", optSize, noOptSize)
	}
	if !strings.Contains(noOptNM, "main.HeavyService.UnusedHeavyReportA") {
		t.Fatal("expected reflect_opt=false baseline to retain UnusedHeavyReportA in text symbols")
	}
	if strings.Contains(optNM, "main.HeavyService.UnusedHeavyReportA") || strings.Contains(optNM, "main.HeavyService.UnusedHeavyReportB") {
		t.Fatal("expected reflect_opt=true to prune UnusedHeavyReportA and UnusedHeavyReportB text symbols")
	}
	if !strings.Contains(optNM, "main.HeavyService.ChosenPing") {
		t.Fatal("expected reflect_opt=true to retain ChosenPing text symbol")
	}

	foldNoOptSize, foldNoOptNM := buildAndInspect("fold_noopt", pureFoldProg, "[build]\nreflect_opt = false\n", "folded localhost 8080")
	foldOptSize, foldOptNM := buildAndInspect("fold_opt", pureFoldProg, "", "folded localhost 8080")

	t.Logf("pure static reflect folding stripped size: reflect_opt=false -> %d bytes, reflect_opt=true -> %d bytes (saved %d bytes / %.1f KiB)",
		foldNoOptSize, foldOptSize, foldNoOptSize-foldOptSize, float64(foldNoOptSize-foldOptSize)/1024.0)

	if foldOptSize >= foldNoOptSize {
		t.Fatalf("expected pure-folded reflect_opt=true (%d bytes) < reflect_opt=false (%d bytes)", foldOptSize, foldNoOptSize)
	}
	// reflect.ValueOf is small enough to inline even in the unoptimized
	// baseline; IsZero is the out-of-line dynamic-reflection sentinel.
	if !strings.Contains(foldNoOptNM, "reflect.DeepEqual") || !strings.Contains(foldNoOptNM, "reflect.Value.IsZero") {
		t.Fatal("expected reflect_opt=false baseline to link reflect.DeepEqual and reflect.Value.IsZero")
	}
	if strings.Contains(foldOptNM, "reflect.DeepEqual") || strings.Contains(foldOptNM, "reflect.ValueOf") || strings.Contains(foldOptNM, "reflect.Value.IsZero") {
		t.Fatal("expected reflect_opt=true to eliminate reflect.DeepEqual, reflect.ValueOf, and reflect.Value.IsZero")
	}

	// Verify typelink consumers are completely unreachable when static queries fold.
	if strings.Contains(foldOptNM, "reflect.typesByString") || strings.Contains(foldOptNM, "runtime.reflect_compiledTypelinks") {
		t.Fatal("expected typelink consumers to be absent when all reflect queries fold")
	}

	// Verify -d=logosreflectopt=-1 disables compile-time folding (retaining reflect.DeepEqual).
	_, negFlagNM := buildAndInspect("fold_negflag", pureFoldProg, "[build]\nreflect_opt = false\n", "folded localhost 8080", "-gcflags=all=-d=logosreflectopt=-1")
	if !strings.Contains(negFlagNM, "reflect.DeepEqual") {
		t.Fatal("expected -d=logosreflectopt=-1 to keep compile-time reflect folding disabled")
	}

	// Verify all edge-case runtime semantics and dynamic typelink retention.
	_, semNM := buildAndInspect("semantics_opt", semanticsProg, "", "semantics-ok")
	if !strings.Contains(semNM, "reflect.typesByString") {
		t.Fatal("expected reflect.typesByString to be reachable when reflect.PointerTo/SliceOf are used")
	}

	// Verify Tier-1 pointer-element ChildIface pruning on errors.As + sort.Slice:
	// LiveTargetErr passed as &liveTarget (**LiveTargetErr) to errors.As keeps
	// Error(), while DeadNestedErr stored only as a struct field of a boxed/sorted
	// Holder struct has its heavy Error() method pruned.
	const reflectliteTierProg = `package main

import (
	"errors"
	"sort"
)

type DeadNestedErr struct {
	Code int
}

var deadSink int

//go:noinline
func (e *DeadNestedErr) Error() string {
	acc := e.Code
	for i := 1; i <= 64; i++ {
		acc = acc*33 + i
	}
	deadSink = acc
	return "dead-nested-err"
}

type LiveTargetErr struct {
	Msg string
}

//go:noinline
func (e *LiveTargetErr) Error() string {
	return e.Msg
}

type Holder struct {
	Order int
	Dead  *DeadNestedErr
}

//go:noinline
func boxAny(v any) any { return v }

func main() {
	items := []Holder{{Order: 2}, {Order: 1}}
	sort.Slice(items, func(i, j int) bool { return items[i].Order < items[j].Order })
	_ = boxAny(items[0])

	var err error = &LiveTargetErr{Msg: "boom"}
	var target *LiveTargetErr
	if !errors.As(err, &target) || target.Error() != "boom" || items[0].Order != 1 {
		panic("errors.As or sort.Slice failed")
	}
	println("lite-ok")
}
`
	liteNoOptSize, liteNoOptNM := buildAndInspect("lite_noopt", reflectliteTierProg, "[build]\nreflect_opt = false\n", "lite-ok")
	liteOptSize, liteOptNM := buildAndInspect("lite_opt", reflectliteTierProg, "", "lite-ok")
	t.Logf("reflectlite ChildIface tier stripped size: reflect_opt=false -> %d bytes, reflect_opt=true -> %d bytes (saved %d bytes)",
		liteNoOptSize, liteOptSize, liteNoOptSize-liteOptSize)
	if !strings.Contains(liteNoOptNM, "main.(*DeadNestedErr).Error") {
		t.Fatal("expected reflect_opt=false baseline to retain DeadNestedErr.Error via blunt ChildIface cascade")
	}
	if strings.Contains(liteOptNM, "main.(*DeadNestedErr).Error") {
		t.Fatal("expected reflect_opt=true pointer-element tier to prune DeadNestedErr.Error")
	}
	if !strings.Contains(liteOptNM, "main.(*LiveTargetErr).Error") {
		t.Fatal("expected reflect_opt=true to retain LiveTargetErr.Error")
	}

	// Verify deeper static reflection folding: ValueOf(&cfg).Elem() + CanSet +
	// SetInt/SetString/SetBool/Set, FieldByName 2-tuple + StructTag.Lookup 2-tuple,
	// FieldByIndex, SliceOf/ArrayOf/MapOf/ChanOf, AssignableTo/ConvertibleTo, and
	// OverflowInt/OverflowUint/OverflowFloat eliminate all reflect.* symbols and typelinks.
	const deepStaticProg = `package main

import "reflect"

type BaseMeta struct {
	Version int64 ` + "`env:\"APP_VER\"`" + `
}

type AppConfig struct {
	BaseMeta
	Port    int64  ` + "`json:\"port\" env:\"APP_PORT\"`" + `
	Host    string ` + "`json:\"host\"`" + `
	Enabled bool
	Tag     string
}

func main() {
	var cfg AppConfig
	v := reflect.ValueOf(&cfg).Elem()
	if !v.CanAddr() || !v.CanSet() || reflect.ValueOf(cfg).CanSet() {
		panic("bad CanAddr/CanSet")
	}
	v.FieldByName("Version").SetInt(3)
	v.FieldByName("Port").SetInt(9090)
	v.FieldByName("Host").SetString("0.0.0.0")
	v.FieldByName("Enabled").SetBool(true)
	reflect.Indirect(reflect.ValueOf(&cfg)).FieldByName("Tag").Set(reflect.ValueOf("v2"))

	t := reflect.TypeFor[AppConfig]()
	fPort, okPort := t.FieldByName("Port")
	if !okPort || fPort.Name != "Port" {
		panic("bad FieldByName Port")
	}
	envName, hasEnv := fPort.Tag.Lookup("env")
	_, hasMissingTag := fPort.Tag.Lookup("missing")
	if !hasEnv || envName != "APP_PORT" || hasMissingTag {
		panic("bad Tag.Lookup")
	}
	fVerName, okVer := t.FieldByName("Version")
	fVer := t.FieldByIndex([]int{0, 0})
	if !okVer || len(fVerName.Index) != 2 || fVer.Name != "Version" || len(fVer.Index) != 1 || fVer.Index[0] != 0 {
		panic("bad FieldByIndex")
	}
	if _, okNone := t.FieldByName("NoSuchField"); okNone {
		panic("unexpected NoSuchField")
	}

	slT := reflect.SliceOf(t)
	arT := reflect.ArrayOf(4, reflect.TypeFor[int32]())
	mpT := reflect.MapOf(reflect.TypeFor[string](), t)
	chT := reflect.ChanOf(reflect.RecvDir, reflect.TypeFor[int]())
	if slT.Kind() != reflect.Slice || arT.Len() != 4 || mpT.Key().Kind() != reflect.String || chT.ChanDir() != reflect.RecvDir {
		panic("bad composite constructors")
	}
	if !reflect.TypeFor[chan int]().AssignableTo(chT) || !reflect.TypeFor[int32]().ConvertibleTo(reflect.TypeFor[string]()) {
		panic("bad AssignableTo/ConvertibleTo")
	}
	if !reflect.TypeFor[int8]().OverflowInt(200) || reflect.TypeFor[uint8]().OverflowUint(200) || reflect.TypeFor[float32]().OverflowFloat(1.5) {
		panic("bad Overflow*")
	}
	println("deep-ok", cfg.Version, cfg.Host, cfg.Port, cfg.Enabled, cfg.Tag)
}
`
	deepNoOptSize, deepNoOptNM := buildAndInspect("deep_noopt", deepStaticProg, "[build]\nreflect_opt = false\n", "deep-ok 3 0.0.0.0 9090 true v2")
	deepOptSize, deepOptNM := buildAndInspect("deep_opt", deepStaticProg, "", "deep-ok 3 0.0.0.0 9090 true v2")
	t.Logf("deep static reflect folding stripped size: reflect_opt=false -> %d bytes, reflect_opt=true -> %d bytes (saved %d bytes / %.1f KiB)",
		deepNoOptSize, deepOptSize, deepNoOptSize-deepOptSize, float64(deepNoOptSize-deepOptSize)/1024.0)
	if deepOptSize >= deepNoOptSize {
		t.Fatalf("expected deep_opt (%d bytes) < deep_noopt (%d bytes)", deepOptSize, deepNoOptSize)
	}
	if !strings.Contains(deepNoOptNM, "reflect.SliceOf") || !strings.Contains(deepNoOptNM, "reflect.MapOf") {
		t.Fatal("expected deep_noopt baseline to link reflect.SliceOf and reflect.MapOf")
	}
	if strings.Contains(deepOptNM, "reflect.SliceOf") ||
		strings.Contains(deepOptNM, "reflect.ArrayOf") ||
		strings.Contains(deepOptNM, "reflect.MapOf") ||
		strings.Contains(deepOptNM, "reflect.ChanOf") ||
		strings.Contains(deepOptNM, "reflect.typesByString") ||
		strings.Contains(deepOptNM, "reflect.Value.SetInt") {
		t.Fatal("expected deep_opt to eliminate composite constructors, SetInt, and typelink consumers")
	}
}
