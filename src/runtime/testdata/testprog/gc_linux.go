// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"runtime"
	"runtime/debug"
	"syscall"
)

func init() {
	register("GCSpanQueueOutOfMemory", GCSpanQueueOutOfMemory)
}

// This is a regression test for https://go.dev/issue/82667, where the GC
// sometimes crashed instead of throwing when it ran out of memory.
func GCSpanQueueOutOfMemory() {
	const limit = 128 << 20
	lim := &syscall.Rlimit{Cur: limit, Max: limit}
	if err := syscall.Setrlimit(syscall.RLIMIT_DATA, lim); err != nil {
		println("setrlimit:", err.Error())
		return
	}
	debug.SetMemoryLimit(limit * 3 / 4)

	// Allocate four times the limit.
	var alloc [][]byte
	for range 512 {
		alloc = append(alloc, make([]byte, 1<<20))
	}
	runtime.KeepAlive(alloc)
	println("OK")
}
