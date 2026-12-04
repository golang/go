// Copyright 2025 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"fmt"
	"internal/cpu"
)

func init() {
	register("CheckAVX", CheckAVX)
}

func CheckAVX() {
	// Report the detected feature first, since checkAVX crashes with
	// SIGILL if AVX isn't actually available.
	fmt.Println("HasAVX:", cpu.X86.HasAVX)
	checkAVX()
	fmt.Println("OK")
}

func checkAVX()
