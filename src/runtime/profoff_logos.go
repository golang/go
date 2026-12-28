// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package runtime

import "unsafe"

// No-op stubs for unreachable LoGOs arena/region and runtime profiler backends
// on WebAssembly (cmd/link/internal/ld/profoff_logos.go).

//go:nosplit
func arenaOffReject(_ unsafe.Pointer, _ string) {}

//go:nosplit
func arenaOffP(_ *p) {}

//go:nosplit
func arenaOffG(_ *g) {}

//go:nosplit
func arenaOffUnwind(_ *g, _ uintptr) {}

//go:nosplit
func arenaOffScan(_ *g, _ *gcWork, _ *stackScanState) int64 { return 0 }

//go:nosplit
func profOffVoid() {}

//go:nosplit
func profOffMalloc(_ *m, _ unsafe.Pointer, _ uintptr) {}

//go:nosplit
func profOffFree(_ *bucket) {}

//go:nosplit
func profOffEvent(_ int64, _ int) {}

//go:nosplit
func profOffGoroutine(_ *g, _ []uintptr, _ func()) {}

//go:nosplit
func profOffG(_ *g) {}
