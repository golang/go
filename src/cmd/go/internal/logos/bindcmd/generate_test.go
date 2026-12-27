// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package bindcmd

import (
	"fmt"
	"internal/testenv"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestGeneratedBridgeLiveWireExecution(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping live CGo bridge wire test in -short mode")
	}
	testenv.MustHaveCGO(t)

	root := t.TempDir()
	sdkDir := filepath.Join(root, "sdk")
	writeTestFiles(t, sdkDir, map[string]string{
		"go.mod":     "module example.com/live\n\ngo 1.27\n",
		"logos.toml": "[build]\ncgo = \"forbid\"\n",
		"live.lgo": `package live

import (
	"context"
	"errors"
	"iter"
	"sync/atomic"
)

type Ready struct{}

type MaybeNode Node?

type Lease struct{}

type Node struct {
	Lease    *Lease
	Children []MaybeNode
}

func LoadGraph(cyclic bool) MaybeNode {
	root := Node{Lease: &Lease{}}
	if cyclic {
		root.Children = make([]MaybeNode, 1)
		root.Children[0] = root
	} else {
		child := Node{Lease: &Lease{}}
		root.Children = append(root.Children, child)
	}
	return root
}

type Pair struct {
	Label  string
	Values []int32
	Scores map[string]uint16
	Raw    []byte
}

type Failure struct {
	Code int32
	Msg  string
}

type Outcome interface {
	Ready | Failure
}

type Vault struct {
	total    atomic.Int64
	failNext bool
}

func OpenVault(initial int64, failOnClose bool) *Vault {
	v := &Vault{failNext: failOnClose}
	v.total.Store(initial)
	return v
}

func MaybeVault(present bool, initial int64) *Vault? {
	if !present {
		return nil
	}
	return OpenVault(initial, false)
}

func (v *Vault) Add(delta int64) int64 {
	return v.total.Add(delta)
}

func (v *Vault) Close() error {
	if v.failNext {
		return errors.New("close failed")
	}
	return nil
}

type Scalars struct {
	B   bool
	I8  int8
	I16 int16
	I32 int32
	I64 int64
	I   int
	U8  uint8
	U16 uint16
	U32 uint32
	U64 uint64
	U   uint
	F32 float32
	F64 float64
}

func EchoScalars(s Scalars) (Scalars, error) {
	if !s.B {
		return Scalars{}, errors.New("disabled")
	}
	return s, nil
}

func RoundTripPair(p Pair, bonus int64?) Pair {
	out := p
	if b := bonus ?? 0; b != 0 {
		out.Values = append(out.Values, int32(b))
	}
	return out
}

func FlipOutcome(in Outcome?) Outcome? {
	if in == nil {
		return nil
	}
	switch v := in.(type) {
	case Ready:
		_ = v
		return Outcome(Failure{Code: 7, Msg: "flipped"})
	case Failure:
		return Outcome(Ready{})
	}
	return nil
}

func WaitCancel(ctx context.Context) (string, error) {
	<-ctx.Done()
	return "", ctx.Err()
}

func Numbers(n int) iter.Seq[int64] {
	for i := range n {
		yield int64(i * 10)
	}
}

func FallibleStream(ctx context.Context, failAt int, blockAfter int) iter.Seq2[int32, error] {
	for i := 0; ; i++ {
		if blockAfter >= 0 && i >= blockAfter {
			<-ctx.Done()
			return
		}
		if i == failAt {
			yield 0, errors.New("stream boom")
			return
		}
		yield int32(i+1), nil
	}
}

func TriggerPanic(msg string) string {
	panic(msg)
}
`,
	})

	withTestToolchain(t, sdkDir)
	hostSlice := sliceSpec{name: "host", goos: runtime.GOOS, goarch: runtime.GOARCH}
	loaded, err := loadSlice(t.Context(), ".", hostSlice)
	if err != nil {
		t.Fatalf("loadSlice: %v", err)
	}
	plan, err := compilePlan(&config{
		output: filepath.Join(root, "out"),
		target: targetIOS,
		format: "swift-package",
		slices: []sliceSpec{hostSlice},
	}, loaded)
	if err != nil {
		t.Fatalf("compilePlan: %v", err)
	}

	if strings.Contains(string(plan.bridge), `"fmt"`) || strings.Contains(string(plan.bridge), `"reflect"`) {
		t.Fatalf("generated bridge unexpectedly imports fmt or reflect:\n%s", plan.bridge)
	}
	if plan.schemaAPI() != "Live" {
		t.Fatalf("unexpected APIName %q", plan.schemaAPI())
	}

	schema, err := buildSchema(loaded)
	if err != nil {
		t.Fatalf("buildSchema: %v", err)
	}
	opIDs := map[string]int{}
	for _, op := range schema.AllOps {
		key := op.GoName
		if op.Recv != nil {
			key = op.Recv.Name + "." + op.GoName
		}
		opIDs[key] = op.ID
	}

	bridgeDir := filepath.Join(root, "bridge")
	workData, err := workFileData(bridgeDir, plan.roots)
	if err != nil {
		t.Fatalf("workFileData: %v", err)
	}

	cHarness := fmt.Sprintf(`package main

/*
#include <stdint.h>
#include <stdlib.h>

extern void *%[1]s_Call(int32_t op, int64_t token, void *inPtr, int32_t inLen, int32_t *outLen);
extern void %[1]s_Free(void *ptr);

static void *invoke_abi(int32_t op, int64_t token, void *inPtr, int32_t inLen, int32_t *outLen) {
	return %[1]s_Call(op, token, inPtr, inLen, outLen);
}

static void release_abi(void *ptr) {
	%[1]s_Free(ptr);
}
*/
import "C"
import "unsafe"

func invokeOverCABI(op int32, token int64, payload []byte) []byte {
	var inPtr unsafe.Pointer
	if len(payload) > 0 {
		inPtr = C.CBytes(payload)
		defer C.free(inPtr)
	}
	var outLen C.int32_t
	outPtr := C.invoke_abi(C.int32_t(op), C.int64_t(token), inPtr, C.int32_t(len(payload)), &outLen)
	defer C.release_abi(outPtr)
	if outPtr == nil || outLen <= 0 {
		return nil
	}
	return C.GoBytes(outPtr, C.int(outLen))
}
`, plan.symPrefix)

	wireTest := fmt.Sprintf(`package main

import (
	"bytes"
	"math"
	"strings"
	"sync"
	"testing"
	"time"
)

const (
	opEchoScalars    = %d
	opFallibleStream = %d
	opFlipOutcome    = %d
	opLoadGraph      = %d
	opMaybeVault     = %d
	opNumbers        = %d
	opOpenVault      = %d
	opRoundTripPair  = %d
	opTriggerPanic   = %d
	opWaitCancel     = %d
	opVaultAdd       = %d
)

func mustOK(t *testing.T, reply []byte) *_logosReader {
	t.Helper()
	r := &_logosReader{b: reply}
	tag := r.get(1)
	if tag != 0 {
		msg := string(r.take(r.count()))
		t.Fatalf("unexpected non-OK tag %%d: %%s", tag, msg)
	}
	return r
}

func mustErr(t *testing.T, reply []byte) string {
	t.Helper()
	r := &_logosReader{b: reply}
	tag := r.get(1)
	if tag != 1 {
		t.Fatalf("expected error tag 1, got %%d", tag)
	}
	msg := string(r.take(r.count()))
	r.end()
	return msg
}

func TestCABIWireProtocol(t *testing.T) {
	// 1. Scalars including negative ints and custom NaN bit pattern.
	u64s := func(v int64) uint64 { return uint64(v) }
	nanBits := uint64(0x7ff8000000123456)
	nanVal := math.Float64frombits(nanBits)
	w := &_logosWriter{}
	w.put(1, 1)
	w.put(u64s(-12), 1)
	w.put(u64s(-3000), 2)
	w.put(u64s(-70000), 4)
	w.put(u64s(math.MinInt64), 8)
	w.put(u64s(-99), 8)
	w.put(250, 1)
	w.put(65000, 2)
	w.put(4000000000, 4)
	w.put(math.MaxUint64, 8)
	w.put(42, 8)
	w.put(uint64(math.Float32bits(-1.5)), 4)
	w.put(nanBits, 8)
	r := mustOK(t, invokeOverCABI(opEchoScalars, 0, w.b))
	if !bytes.Equal(r.take(len(w.b)), w.b) {
		t.Fatalf("EchoScalars wire round-trip mismatch")
	}
	r.end()
	_ = nanVal

	// 2. Structs, slices, maps, []byte, and OptStruct Some/None.
	pw := &_logosWriter{}
	pw.count(4)
	pw.b = append(pw.b, "demo"...)
	pw.count(2)
	pw.put(10, 4)
	pw.put(u64s(-20), 4)
	pw.count(1)
	pw.count(2)
	pw.b = append(pw.b, "ok"...)
	pw.put(512, 2)
	pw.count(3)
	pw.b = append(pw.b, 1, 2, 3)
	// bonus: Some(99)
	pw.put(1, 1)
	pw.put(99, 8)

	pr := mustOK(t, invokeOverCABI(opRoundTripPair, 0, pw.b))
	if gotLabel := string(pr.take(pr.count())); gotLabel != "demo" {
		t.Fatalf("label = %%q, want demo", gotLabel)
	}
	if n := pr.count(); n != 3 {
		t.Fatalf("values len = %%d, want 3", n)
	}
	_ = pr.get(4)
	_ = pr.get(4)
	if third := int32(pr.get(4)); third != 99 {
		t.Fatalf("third value = %%d, want 99", third)
	}
	if mapLen := pr.count(); mapLen != 1 {
		t.Fatalf("map len = %%d, want 1", mapLen)
	}
	_ = pr.take(pr.count())
	if score := uint16(pr.get(2)); score != 512 {
		t.Fatalf("score = %%d, want 512", score)
	}
	if raw := pr.take(pr.count()); !bytes.Equal(raw, []byte{1, 2, 3}) {
		t.Fatalf("raw = %%v, want [1 2 3]", raw)
	}
	pr.end()

	// 3. Closed union + unit struct Ready{} + OptNil nil/non-nil.
	if rNil := mustOK(t, invokeOverCABI(opFlipOutcome, 0, []byte{0})); rNil.get(1) != 0 {
		t.Fatal("expected nil Outcome? to stay nil")
	}
	uw := &_logosWriter{b: []byte{1}}
	uw.count(0) // variant 0: Ready{} (0-byte unit struct)
	ur := mustOK(t, invokeOverCABI(opFlipOutcome, 0, uw.b))
	if ur.get(1) != 1 || ur.count() != 1 {
		t.Fatal("expected Some(Failure) variant 1")
	}
	if code := int32(ur.get(4)); code != 7 {
		t.Fatalf("Failure.Code = %%d, want 7", code)
	}
	if msg := string(ur.take(ur.count())); msg != "flipped" {
		t.Fatalf("Failure.Msg = %%q, want flipped", msg)
	}
	ur.end()

	// 4. Nilable handle (*Vault?) + stateful handle methods + concurrent calls + Close() error + use-after-close.
	mw := &_logosWriter{}
	mw.put(0, 1)
	mw.put(0, 8)
	mr := mustOK(t, invokeOverCABI(opMaybeVault, 0, mw.b))
	if mr.get(1) != 0 {
		t.Fatal("expected MaybeVault(false) == nil")
	}
	mr.end()

	vw := &_logosWriter{}
	vw.put(100, 8)
	vw.put(1, 1) // failOnClose = true
	vr := mustOK(t, invokeOverCABI(opOpenVault, 0, vw.b))
	handleID := int64(vr.get(8))
	vr.end()

	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			aw := &_logosWriter{}
			aw.put(uint64(handleID), 8)
			aw.put(5, 8)
			ar := mustOK(t, invokeOverCABI(opVaultAdd, 0, aw.b))
			_ = ar.get(8)
			ar.end()
		}()
	}
	wg.Wait()

	aw := &_logosWriter{}
	aw.put(uint64(handleID), 8)
	aw.put(0, 8)
	ar := mustOK(t, invokeOverCABI(opVaultAdd, 0, aw.b))
	if total := int64(ar.get(8)); total != 140 {
		t.Fatalf("concurrent Vault total = %%d, want 140", total)
	}
	ar.end()

	if errMsg := mustErr(t, invokeOverCABI(-5, handleID, nil)); errMsg != "close failed" {
		t.Fatalf("Close() error = %%q, want 'close failed'", errMsg)
	}
	// Second close is idempotent.
	mustOK(t, invokeOverCABI(-5, handleID, nil)).end()
	// Use after close surfaces an error frame instead of crashing.
	if errMsg := mustErr(t, invokeOverCABI(opVaultAdd, 0, aw.b)); !strings.Contains(errMsg, "Vault handle is closed") {
		t.Fatalf("use-after-close msg = %%q, want 'Vault handle is closed'", errMsg)
	}

	// 5. Cancellable context.Context call.
	tokR := mustOK(t, invokeOverCABI(-4, 0, nil))
	token := int64(tokR.get(8))
	tokR.end()
	go func() {
		time.Sleep(20 * time.Millisecond)
		invokeOverCABI(-1, token, nil)
	}()
	if errMsg := mustErr(t, invokeOverCABI(opWaitCancel, token, nil)); !strings.Contains(errMsg, "canceled") {
		t.Fatalf("WaitCancel err = %%q, want context canceled", errMsg)
	}
	mustOK(t, invokeOverCABI(-6, token, nil)).end()

	// 6. Pull-backed infallible stream (iter.Seq[int64]).
	nw := &_logosWriter{}
	nw.put(3, 8)
	nr := mustOK(t, invokeOverCABI(opNumbers, 0, nw.b))
	seqHandle := int64(nr.get(8))
	nr.end()
	for idx, want := range []int64{0, 10, 20} {
		itemR := mustOK(t, invokeOverCABI(-2, seqHandle, nil))
		if got := int64(itemR.get(8)); got != want {
			t.Fatalf("Numbers[%%d] = %%d, want %%d", idx, got, want)
		}
		itemR.end()
	}
	if eof := invokeOverCABI(-2, seqHandle, nil); len(eof) != 1 || eof[0] != 2 {
		t.Fatalf("expected EOF frame [2], got %%v", eof)
	}
	mustOK(t, invokeOverCABI(-3, seqHandle, nil)).end()

	// 7. Fallible stream yielding item then error.
	fw := &_logosWriter{}
	fw.put(1, 8)            // failAt = 1
	fw.put(u64s(-1), 8)   // blockAfter = -1
	fr := mustOK(t, invokeOverCABI(opFallibleStream, 0, fw.b))
	fHandle := int64(fr.get(8))
	fr.end()
	firstItem := mustOK(t, invokeOverCABI(-2, fHandle, nil))
	if v := int32(firstItem.get(4)); v != 1 {
		t.Fatalf("first fallible item = %%d, want 1", v)
	}
	if errMsg := mustErr(t, invokeOverCABI(-2, fHandle, nil)); errMsg != "stream boom" {
		t.Fatalf("fallible stream error = %%q, want 'stream boom'", errMsg)
	}
	mustOK(t, invokeOverCABI(-3, fHandle, nil)).end()

	// 8. Mid-stream cancellation while blocked on <-ctx.Done() must unblock next() promptly.
	bw := &_logosWriter{}
	bw.put(99, 8) // failAt = 99
	bw.put(0, 8)  // block immediately on pull
	br := mustOK(t, invokeOverCABI(opFallibleStream, 0, bw.b))
	bHandle := int64(br.get(8))
	br.end()
	done := make(chan []byte, 1)
	go func() {
		done <- invokeOverCABI(-2, bHandle, nil)
	}()
	time.Sleep(20 * time.Millisecond)
	mustOK(t, invokeOverCABI(-3, bHandle, nil)).end()
	select {
	case reply := <-done:
		if len(reply) != 1 || reply[0] != 2 {
			t.Fatalf("blocked pull after stop = %%v, want [2]", reply)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("stream stop deadlocked while pull was in flight")
	}

	// 9. Cyclic recursive option results fail as bridge errors; acyclic results still encode.
	graphW := &_logosWriter{}
	graphW.put(0, 1)
	mustOK(t, invokeOverCABI(opLoadGraph, 0, graphW.b))

	_logosMu.Lock()
	handlesBeforeCyclic := len(_logosHandles)
	_logosMu.Unlock()
	cyclicW := &_logosWriter{}
	cyclicW.put(1, 1)
	if errMsg := mustErr(t, invokeOverCABI(opLoadGraph, 0, cyclicW.b)); !strings.Contains(errMsg, "wire nesting exceeds limit") {
		t.Fatalf("cyclic LoadGraph error = %%q, want wire nesting limit", errMsg)
	}
	_logosMu.Lock()
	handlesAfterCyclic := len(_logosHandles)
	_logosMu.Unlock()
	if handlesAfterCyclic != handlesBeforeCyclic {
		t.Fatalf("cyclic LoadGraph handles = %%d before and %%d after, want rollback", handlesBeforeCyclic, handlesAfterCyclic)
	}

	// 10. Panic recovery without fmt/reflect.
	panW := &_logosWriter{}
	panW.count(4)
	panW.b = append(panW.b, "ouch"...)
	if errMsg := mustErr(t, invokeOverCABI(opTriggerPanic, 0, panW.b)); errMsg != "panic: ouch" {
		t.Fatalf("panic recovery = %%q, want 'panic: ouch'", errMsg)
	}
}

func TestZeroSizedHandlesDoNotShareEntry(t *testing.T) {
	type zeroLease struct{}
	closes := 0
	closer := func() error {
		closes++
		return nil
	}
	first := _logosPutHandle(new(zeroLease), closer, false)
	second := _logosPutHandle(new(zeroLease), closer, false)
	if first == second {
		t.Fatalf("zero-sized handle IDs = %%d and %%d, want distinct entries", first, second)
	}
	_logosCloseHandle(first)
	if closes != 1 {
		t.Fatalf("closer runs after first zero-sized close = %%d, want 1", closes)
	}
	_logosCloseHandle(second)
	if closes != 2 {
		t.Fatalf("closer runs after second zero-sized close = %%d, want 2", closes)
	}
}

func TestAliasedHandlesShareEntry(t *testing.T) {
	type aliasedTarget struct {
		closes int
	}
	target := &aliasedTarget{}
	closer := func() error {
		target.closes++
		return nil
	}
	first := _logosPutHandle(target, closer, true)
	second := _logosPutHandle(target, closer, true)
	if first == 0 {
		t.Fatalf("first aliased handle ID = %%d, want non-zero", first)
	}
	if second != first {
		t.Fatalf("aliased handle IDs = %%d and %%d, want equal (shared entry)", first, second)
	}

	_logosCloseHandle(first)
	if target.closes != 0 {
		t.Fatalf("closer runs after closing first alias = %%d, want 0", target.closes)
	}
	got := _logosGetHandle[aliasedTarget](first, "aliasedTarget")
	if got != target {
		t.Fatalf("aliased handle after first close = %%v, want same pointer %%v", got, target)
	}

	_logosCloseHandle(second)
	if target.closes != 1 {
		t.Fatalf("closer runs after closing second alias = %%d, want 1", target.closes)
	}

	_logosCloseHandle(second)
	if target.closes != 1 {
		t.Fatalf("closer runs after further close = %%d, want 1", target.closes)
	}
}

`,
		opIDs["EchoScalars"],
		opIDs["FallibleStream"],
		opIDs["FlipOutcome"],
		opIDs["LoadGraph"],
		opIDs["MaybeVault"],
		opIDs["Numbers"],
		opIDs["OpenVault"],
		opIDs["RoundTripPair"],
		opIDs["TriggerPanic"],
		opIDs["WaitCancel"],
		opIDs["Vault.Add"],
	)

	if err := os.WriteFile(filepath.Join(root, "go.work"), workData, 0o644); err != nil {
		t.Fatal(err)
	}
	writeTestFiles(t, bridgeDir, map[string]string{
		"go.mod":       "module example.com/live/logosbindbridge\n\ngo 1.27\n",
		"bridge.go":    string(plan.bridge),
		"c_harness.go": cHarness,
		"wire_test.go": wireTest,
	})

	goTool := testenv.GoToolPath(t)
	cmd := exec.CommandContext(t.Context(), goTool, "test", "-race", "-count=1", ".")
	cmd.Args[0] = "logos"
	cmd.Dir = bridgeDir
	cmd.Env = append(os.Environ(),
		"GOWORK="+filepath.Join(root, "go.work"),
		"CGO_ENABLED=1",
		"GOPROXY=off",
		"GOTOOLCHAIN=local",
		"GOENV=off",
	)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("live CGo bridge wire test failed: %v\n%s", err, out)
	}
}

func (p *preparedPlan) schemaAPI() string {
	const marker = "public enum "
	s := string(p.swift)
	_, rest, ok := strings.Cut(s, marker)
	if !ok {
		return ""
	}
	name, _, _ := strings.Cut(rest, " ")
	return name
}

func TestGeneratedKotlinSwiftAndCSyntax(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping codegen test in -short mode")
	}
	dir := t.TempDir()
	writeTestFiles(t, dir, map[string]string{
		"go.mod":     "module example.com/demo\n\ngo 1.27\n",
		"logos.toml": "[build]\ncgo = \"forbid\"\n",
		"demo.lgo": `package demo

import (
	"context"
	"iter"
)

type Demo struct {
	Self string
}

type Ready struct{}

type Box struct {
	Owner *Session
}

type Outcome interface {
	Ready | Demo | Box
}

type Session struct {
	id int
}

func OpenSession(self string) (*Session, error) {
	_ = self
	return &Session{id: 1}, nil
}

func OpenDeferred(ctx context.Context) (*Session, error) {
	_ = ctx
	return &Session{id: 1}, nil
}

func (s *Session) Deinit() {}

func (s *Session) Ping(ctx context.Context, payload Outcome) error {
	_ = ctx
	_ = payload
	return nil
}

func (s *Session) Close() error { return nil }

func Ticks() iter.Seq[Ready] {
	yield Ready{}
}

func Events() iter.Seq2[Outcome, error] {
	yield Outcome(Ready{}), nil
}
`,
	})

	withTestToolchain(t, dir)
	hostSlice := sliceSpec{name: "host", goos: runtime.GOOS, goarch: runtime.GOARCH}
	loaded, err := loadSlice(t.Context(), ".", hostSlice)
	if err != nil {
		t.Fatalf("loadSlice: %v", err)
	}

	androidPlan, err := compilePlan(&config{
		output:  filepath.Join(dir, "out.aar"),
		target:  targetAndroid,
		format:  "aar",
		slices:  []sliceSpec{hostSlice},
		javaPkg: "com.my_org.in.demo",
	}, loaded)
	if err != nil {
		t.Fatalf("compilePlan(android): %v", err)
	}

	kt := string(androidPlan.kotlin)
	for _, want := range []string{
		"package com.my_org.`in`.demo",
		"class LogosGoException(message: String) : Exception(message)",
		"class Ready {",
		"data class Demo(val `self`: String)",
		"sealed interface Outcome {",
		"data class Ready(val value: com.my_org.`in`.demo.Ready) : Outcome",
		"class Session internal constructor(handle: Long) : AutoCloseable {",
		"java.util.concurrent.atomic.AtomicLong(handle)",
		"object DemoBindings {",
		"suspend fun `ping`",
		"fun `ticks`(): Flow<Ready>",
		"fun `events`(): Flow<Outcome>",
		"tryResume",
		"_logosCloseHandles",
	} {
		if !strings.Contains(kt, want) {
			t.Errorf("Kotlin output missing %q:\n%s", want, kt)
		}
	}
	if strings.Contains(kt, "Cleaner") {
		t.Errorf("Kotlin output must not use API 33+ java.lang.ref.Cleaner:\n%s", kt)
	}

	jniC := string(androidPlan.jniShim)
	wantJNIFn := "Java_com_my_1org_in_demo__1LogosNative_call"
	if !strings.Contains(jniC, wantJNIFn) {
		t.Fatalf("JNI shim missing %q:\n%s", wantJNIFn, jniC)
	}

	iosPlan, err := compilePlan(&config{
		output:   filepath.Join(dir, "DemoPkg"),
		target:   targetIOS,
		format:   "swift-package",
		slices:   []sliceSpec{hostSlice},
		swiftMod: "DemoKit",
	}, loaded)
	if err != nil {
		t.Fatalf("compilePlan(ios): %v", err)
	}

	sw := string(iosPlan.swift)
	for _, want := range []string{
		"import LogosDemoKitFFI",
		"public struct LogosGoError: Error, LocalizedError, CustomStringConvertible, Sendable, Equatable",
		"public struct Ready: Sendable, Equatable {\n    public init() {}\n}",
		"public struct Demo: Sendable, Equatable {",
		"public init(`self` _selfVal: String)",
		"public struct Box: Sendable {",
		"public indirect enum Outcome: Sendable {",
		"public final class Session: @unchecked Sendable {",
		"public func close() throws {",
		"public func deinit_() throws {",
		"public func ping(`payload`: Outcome) async throws",
		"public enum DemoBindings {",
		"public static func openSession(`self` _selfArg: String) throws -> Session",
		"public static func ticks() -> LogosStream<Ready>",
		"public static func events() -> LogosThrowingStream<Outcome>",
		"public static func openDeferred() async throws -> Session",
		"public struct LogosThrowingStream",
		"public struct LogosStream",
		"_ = try? _decode(_payload)",
		"private final class _LogosReader: @unchecked Sendable {",
	} {
		// Parameter labels without keywords are not backticked, so normalize check for payload/self.
		check := strings.ReplaceAll(want, "`payload`", "payload")
		if !strings.Contains(sw, check) {
			t.Errorf("Swift output missing %q:\n%s", check, sw)
		}
	}
	if got := strings.Count(sw, "if raw.first == 0 {\n                    var _payload = Array(raw.dropFirst())"); got != 2 {
		t.Errorf("Swift canceled streams decode and wipe discarded successful replies in %d iterators, want 2", got)
	}
	if strings.Contains(sw, "Array(raw.dropFirst())") && strings.Contains(sw, "_decode(Array(raw.dropFirst()))") {
		t.Errorf("Swift stream runtime passes un-wiped Array(raw.dropFirst()) directly to _decode:\n%s", sw)
	}
	for _, forbidden := range []string{"try try ", "try! try! ", "public struct Box: Sendable, Equatable", "public indirect enum Outcome: Sendable, Equatable", "try!", "Task.detached", "_logosThrowingStream", "_logosInfallibleStream"} {
		if strings.Contains(sw, forbidden) {
			t.Errorf("Swift output contains invalid construct %q:\n%s", forbidden, sw)
		}
	}

	// Verify distinct import paths with identical short package names get distinct C ABI symbols.
	otherLoaded := *loaded
	otherLoaded.importPath = "example.org/other/demo"
	otherPlan, err := compilePlan(&config{
		output: filepath.Join(dir, "OtherPkg"),
		target: targetIOS,
		format: "swift-package",
		slices: []sliceSpec{hostSlice},
	}, &otherLoaded)
	if err != nil {
		t.Fatalf("compilePlan(other): %v", err)
	}
	if iosPlan.symPrefix == otherPlan.symPrefix {
		t.Fatalf("duplicate C symbol prefix %q across distinct packages", iosPlan.symPrefix)
	}

	// Syntax-check generated C header and JNI C shim if a C compiler is available.
	if cc, err := exec.LookPath("cc"); err == nil {
		cDir := t.TempDir()
		headerPath := filepath.Join(cDir, iosPlan.cModule+".h")
		jniStub := `typedef void* jobject;
typedef void* jbyteArray;
typedef int jint;
typedef int jsize;
typedef long long jlong;
typedef signed char jbyte;
typedef unsigned char jboolean;
#define JNIEXPORT
#define JNICALL
#define JNI_ABORT 2
struct JNINativeInterface {
	jsize (*GetArrayLength)(const struct JNINativeInterface**, jbyteArray);
	jbyte* (*GetByteArrayElements)(const struct JNINativeInterface**, jbyteArray, jboolean*);
	void (*ReleaseByteArrayElements)(const struct JNINativeInterface**, jbyteArray, jbyte*, jint);
	jbyteArray (*NewByteArray)(const struct JNINativeInterface**, jsize);
	void (*SetByteArrayRegion)(const struct JNINativeInterface**, jbyteArray, jsize, jsize, const jbyte*);
};
typedef const struct JNINativeInterface* JNIEnv;
`
		jniPath := filepath.Join(cDir, "jni_shim.c")
		if err := os.WriteFile(headerPath, iosPlan.cHeader, 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(cDir, "jni.h"), []byte(jniStub), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(jniPath, androidPlan.jniShim, 0o644); err != nil {
			t.Fatal(err)
		}

		for _, args := range [][]string{
			{"-fsyntax-only", "-Wall", "-Wextra", "-Werror", headerPath},
			{"-fsyntax-only", "-Wall", "-Wextra", "-Werror", "-I", cDir, jniPath},
		} {
			cmd := exec.CommandContext(t.Context(), cc, args...)
			if out, err := cmd.CombinedOutput(); err != nil {
				t.Fatalf("cc %v failed: %v\n%s", args, err, out)
			}
		}
	}
}
