// Copyright 2015 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build race

package race

import (
	"internal/abi"
	"unsafe"
)

const Enabled = true

// Functions below pushed from runtime.

//go:linknamestd Acquire
func Acquire(addr unsafe.Pointer)

//go:linknamestd Release
func Release(addr unsafe.Pointer)

//go:linknamestd ReleaseMerge
func ReleaseMerge(addr unsafe.Pointer)

//go:linknamestd Disable
func Disable()

//go:linknamestd Enable
func Enable()

//go:linknamestd Read
func Read(addr unsafe.Pointer)

//go:linknamestd ReadPC
func ReadPC(addr unsafe.Pointer, callerpc, pc uintptr)

//go:linknamestd ReadObjectPC
func ReadObjectPC(t *abi.Type, addr unsafe.Pointer, callerpc, pc uintptr)

//go:linknamestd Write
func Write(addr unsafe.Pointer)

//go:linknamestd WritePC
func WritePC(addr unsafe.Pointer, callerpc, pc uintptr)

//go:linknamestd WriteObjectPC
func WriteObjectPC(t *abi.Type, addr unsafe.Pointer, callerpc, pc uintptr)

//go:linknamestd ReadRange
func ReadRange(addr unsafe.Pointer, len int)

//go:linknamestd WriteRange
func WriteRange(addr unsafe.Pointer, len int)

//go:linknamestd Errors
func Errors() int
