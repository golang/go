// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

type sval struct {
	kind   uint8
	value  string
	domain []string
}

type entry struct{ a, b, c sval }
type blankStruct struct{ _, x int }
type genericBox[T any] struct {
	tag uint8
	val T
}

var testGlobal = "before"
var sideEffectCount int

func cstr(v string) sval             { return sval{kind: 1, value: v} }
func dstr(v string) sval             { return sval{kind: 2, value: v} }
func readPtr(p *int) sval            { return sval{kind: uint8(*p), value: "ptr"} }
func readGlobal() sval               { return sval{kind: 1, value: testGlobal} }
func idStr(v string) string          { return v }
func ignoreParam(_ int) sval         { return sval{kind: 1, value: "ignored"} }
func mkBlank(p *int) blankStruct     { return blankStruct{*p, 7} }
func mkArr(x, y int) [4]int          { return [4]int{1: x, 3: y} }
func mkBox[T any](v T) genericBox[T] { return genericBox[T]{tag: 3, val: v} }

//go:noinline
func mutatePtr(p *int) sval {
	*p = 99
	return sval{kind: 1, value: "mut"}
}

//go:noinline
func mutateGlobal() sval {
	testGlobal = "after"
	return sval{kind: 2, value: testGlobal}
}

//go:noinline
func panicSecond() sval { panic("second") }

//go:noinline
func bumpSideEffect() int {
	sideEffectCount++
	return sideEffectCount
}

func closureMutateParam(v string) sval {
	return sval{
		value:  idStr(v),
		domain: func() []string { v = "mutated"; return []string{v} }(),
	}
}

func mustPanicBeforeSecond(name string, f func()) {
	defer func() {
		if r := recover(); r == nil {
			panic(name + ": expected panic")
		} else if s, ok := r.(string); ok && s == "second" {
			panic(name + ": second call panicked first")
		}
	}()
	f()
}

func main() {
	s := "dyn"
	e := &entry{a: cstr("enc"), b: dstr(s), c: cstr("form")}
	if e.a.kind != 1 || e.a.value != "enc" || e.b.kind != 2 || e.b.value != "dyn" || e.c.kind != 1 || e.c.value != "form" {
		panic("unexpected entry")
	}

	// Pointer and global read/mutate aliasing order.
	x := 5
	em := &entry{a: readPtr(&x), b: mutatePtr(&x)}
	if em.a.kind != 5 || em.b.kind != 1 || x != 99 {
		panic("pointer read reordered across mutation")
	}
	eg := &entry{a: readGlobal(), b: mutateGlobal()}
	if eg.a.value != "before" || eg.b.value != "after" {
		panic("global read reordered across mutation")
	}

	// Nil dereference and blank-field dereference must panic before sibling call.
	mustPanicBeforeSecond("readPtr", func() {
		var p *int
		_ = &entry{a: readPtr(p), b: panicSecond()}
	})
	mustPanicBeforeSecond("mkBlank", func() {
		var p *int
		_ = &struct {
			b blankStruct
			s sval
		}{b: mkBlank(p), s: panicSecond()}
	})

	// Closure-mutated parameter (cm1) and unused-arg side effect.
	cm1 := &entry{a: closureMutateParam("orig")}
	if cm1.a.value != "orig" || len(cm1.a.domain) != 1 || cm1.a.domain[0] != "mutated" {
		panic("closureMutateParam wrong")
	}
	ei := &entry{a: ignoreParam(bumpSideEffect())}
	if sideEffectCount != 1 || ei.a.value != "ignored" {
		panic("side effect dropped")
	}

	// Keyed array literal and generic constructor.
	ab := &struct{ a [4]int }{a: mkArr(10, 20)}
	if ab.a != [4]int{0, 10, 0, 20} {
		panic("unexpected arrBox")
	}
	wg := &struct{ g genericBox[string] }{g: mkBox("gen")}
	if wg.g.tag != 3 || wg.g.val != "gen" {
		panic("generic constructor wrong")
	}
}
