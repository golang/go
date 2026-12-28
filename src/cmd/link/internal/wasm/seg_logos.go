// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package wasm

import (
	"flag"
	"math"

	"cmd/link/internal/ld"
)

var (
	flagLogosWasmSegOverhead = flag.Int("logos.wasm-seg-overhead", 10, "minimum zero-run byte length required to split a WebAssembly active data segment")
	flagLogosWasmPackData    = flag.Bool("logos.wasm-pack-data", true, "pack WebAssembly .gopclntab, .types, and .noptrdata sections in 64 KiB raw DEFLATE blocks")
)

func logosWasmSegmentOverhead() int32 {
	n := *flagLogosWasmSegOverhead
	if n < 1 || n > math.MaxInt32 {
		ld.Errorf("invalid -logos.wasm-seg-overhead value %d (must be between 1 and %d)", n, math.MaxInt32)
		return 10
	}
	return int32(n)
}

func logosWasmPackDataEnabled() bool {
	return *flagLogosWasmPackData
}
