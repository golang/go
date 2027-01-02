// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
"fmt"
"os"
)

//go:noinline
func writeLE16(dst *[2]byte, word uint64, dynShift uint) {
	dst[0] = byte(word >> dynShift)
	dst[1] = byte(word >> 7)
}

//go:noinline
func writeBE16(dst *[2]byte, word uint64, dynShift uint) {
	dst[0] = byte(word >> 7)
	dst[1] = byte(word >> dynShift)
}

//go:noinline
func writeLE32(dst *[4]byte, word uint64, dynShift uint) {
	dst[0] = byte(word >> dynShift)
	dst[1] = byte(word >> 7)
	dst[2] = byte(word >> 15)
	dst[3] = byte(word >> 23)
}

//go:noinline
func writeLE64(dst *[8]byte, word uint64, dynShift uint) {
	dst[0] = byte(word >> dynShift)
	dst[1] = byte(word >> 7)
	dst[2] = byte(word >> 15)
	dst[3] = byte(word >> 23)
	dst[4] = byte(word >> 31)
	dst[5] = byte(word >> 39)
	dst[6] = byte(word >> 47)
	dst[7] = byte(word >> 55)
}

var (
	testWord  = uint64(0xfedcba9876543280)
	testShift = uint(1)
)

func main() {
	TestCombineStoresShiftSentinel()
}

func TestCombineStoresShiftSentinel() {
	w, s := testWord, testShift
	fail := false

	var le16 [2]byte
	writeLE16(&le16, w, s)
	if want := [2]byte{0x40, 0x65}; le16 != want {
		fmt.Printf("FAIL: writeLE16: got %x, want %x\n", le16, want)
		fail = true
	}

	var be16 [2]byte
	writeBE16(&be16, w, s)
	if want := [2]byte{0x65, 0x40}; be16 != want {
		fmt.Printf("FAIL: writeBE16: got %x, want %x\n", be16, want)
		fail = true
	}

	var le32 [4]byte
	writeLE32(&le32, w, s)
	if want := [4]byte{0x40, 0x65, 0xa8, 0xec}; le32 != want {
		fmt.Printf("FAIL: writeLE32: got %x, want %x\n", le32, want)
		fail = true
	}

	var le64 [8]byte
	writeLE64(&le64, w, s)
	if want := [8]byte{0x40, 0x65, 0xa8, 0xec, 0x30, 0x75, 0xb9, 0xfd}; le64 != want {
		fmt.Printf("FAIL: writeLE64: got %x, want %x\n", le64, want)
		fail = true
	}
	if fail {
		os.Exit(1)
	}
}