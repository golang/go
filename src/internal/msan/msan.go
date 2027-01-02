// Copyright 2024 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build msan

package msan

import (
	"unsafe"
)

const Enabled = true

//go:linknamestd Read runtime.msanread
func Read(addr unsafe.Pointer, sz uintptr)

//go:linknamestd Write runtime.msanwrite
func Write(addr unsafe.Pointer, sz uintptr)

//go:linknamestd Malloc runtime.msanmalloc
func Malloc(addr unsafe.Pointer, sz uintptr)

//go:linknamestd Free runtime.msanfree
func Free(addr unsafe.Pointer, sz uintptr)

//go:linknamestd Move runtime.msanmove
func Move(dst, src unsafe.Pointer, sz uintptr)
