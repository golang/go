// run -goexperiment runtimesecret

//go:build goexperiment.runtimefreegc && linux && (amd64 || arm64)

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test that an object allocated in secret mode is fully zeroed when
// it is freed, even if the compiler-inserted freegc released an earlier
// object in the same size class while in secret mode.

package main

import (
	"runtime"
	"runtime/secret"
	"time"
	"unsafe"
	"weak"
)

const secretByte = 0xa5

// Both lengths are in the 48-byte size class. They are variables so
// that the slices below are heap allocated.
var smallLen, fullLen = 33, 48

func main() {
	var addr uintptr
	var p weak.Pointer[byte]
	secret.Do(func() {
		// s has a secret special for 33 bytes. Growing s
		// frees its old backing store with freegc.
		s := make([]byte, smallLen)
		s = append(s, 0)
		_ = s

		t := make([]byte, fullLen)
		for i := range t {
			t[i] = secretByte
		}
		addr = uintptr(unsafe.Pointer(&t[0]))
		p = weak.Make(&t[0])
	})

	deadline := time.Now().Add(10 * time.Second)
	for p.Value() != nil {
		if time.Now().After(deadline) {
			panic("object was not collected")
		}
		runtime.GC()
	}
	runtime.GC()

	for i := range fullLen {
		if b := *(*byte)(unsafe.Pointer(addr + uintptr(i))); b == secretByte {
			panic("secret data found after the object was freed")
		}
	}
}
