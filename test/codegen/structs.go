// asmcheck

//go:build !goexperiment.cgocheck2

// Copyright 2018 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package codegen

// This file contains code generation tests related to the handling of
// struct types.

// ------------- //
//    Zeroing    //
// ------------- //

type Z1 struct {
	a, b, c int
}

func Zero1(t *Z1) { // Issue #18370
	// amd64:`MOVUPS X[0-9]+, \(.*\)` `MOVQ X15, 16\(.*\)`
	*t = Z1{}
}

type Z2 struct {
	a, b, c *int
}

func Zero2(t *Z2) {
	// amd64:`MOVUPS X[0-9]+, \(.*\)` `MOVQ X15, 16\(.*\)`
	// amd64:`.*runtime[.]gcWriteBarrier.*\(SB\)`
	*t = Z2{}
}

// ------------------ //
//    Initializing    //
// ------------------ //

type I1 struct {
	a, b, c, d int
}

func Init1(p *I1) { // Issue #18872
	// amd64:`MOVQ [$]1` `MOVQ [$]2` `MOVQ [$]3` `MOVQ [$]4`
	*p = I1{1, 2, 3, 4}
}

type inlVal struct {
	kind     uint8
	value    string
	domain   []string
	excluded []string
}

func mkInlVal(k uint8, v string) inlVal {
	return inlVal{kind: k, value: v}
}

type inlEntry struct {
	a, b, c inlVal
}

func InitInlConst() *inlEntry { // Issue #81649
	// amd64:-`MOVUPS X15`
	return &inlEntry{
		a: mkInlVal(1, "enc"),
		b: mkInlVal(2, "interp"),
		c: mkInlVal(1, "form"),
	}
}

func InitInlDyn(a, b, c string) *inlEntry { // Issue #81649
	// amd64:-`MOVUPS X15` -`runtime[.]gcWriteBarrier1`
	return &inlEntry{
		a: mkInlVal(1, a),
		b: mkInlVal(2, b),
		c: mkInlVal(1, c),
	}
}
