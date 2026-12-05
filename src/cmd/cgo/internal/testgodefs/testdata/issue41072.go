// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build ignore

package main

/*
#cgo CFLAGS: -D_ISSUE41072_D1 -I${SRCDIR}
#cgo CPPFLAGS: -D_ISSUE41072_D2=42
#cgo cgo CFLAGS: -D_ISSUE41072_COND=1
#cgo !cgo CFLAGS: -D_ISSUE41072_COND=99

#include "issue41072.h"

#ifdef _ISSUE41072_D1
struct issue41072 {
	int a;
	int b;
};
#endif
*/
import "C"

type Issue41072 C.struct_issue41072

const (
	Issue41072Const  = C._ISSUE41072_D2
	Issue41072Cond   = C._ISSUE41072_COND
	Issue41072Header = C.ISSUE41072_HEADER_VAL
)
