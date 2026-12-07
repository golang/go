// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build goexperiment.runtimecgopurego && unix && !tsan

package cgo

//go:nosplit
//go:norace
func tsanAcquire() {}

//go:nosplit
//go:norace
func tsanRelease() {}

//go:nosplit
//go:norace
func tsanAcquireNoG() {}

//go:nosplit
//go:norace
func tsanReleaseNoG() {}

//go:nosplit
//go:norace
func tsanAcquireMode(noG bool) {}

//go:nosplit
//go:norace
func tsanReleaseMode(noG bool) {}

//go:norace
func tsanAcquireLock() {}

//go:norace
func tsanReleaseUnlock() {}
