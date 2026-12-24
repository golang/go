// asmcheck

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package codegen

import (
	"encoding/binary"
	"unsafe"
)

// From issue #77720: cmd/compile: field access on struct-returning method copies entire struct

type moveLoadBig struct {
	typ   int8
	index int64
	str   string
	pkgID string
}

type moveLoadHandle[T any] struct {
	value *T
}

func (h moveLoadHandle[T]) Value() T { return *h.value }

type moveLoadS struct {
	h moveLoadHandle[moveLoadBig]
}

func moveLoadFieldViaValue(s moveLoadS) int8 {
	// amd64:-`MOVUPS`
	// amd64:`MOVBLZX`
	return s.h.Value().typ
}

func moveLoadFieldViaValueInline(ss []moveLoadS, i int) int8 {
	// amd64:-`MOVUPS`
	// amd64:`MOVBLZX`
	return ss[i&7].h.Value().typ
}

// From issue #81839: the loads that make up a wider read of a copy have to
// be forwarded to the source either all together or not at all. Forwarding
// only some of them splits the read between the copy and the source, and
// the parts can no longer be recombined into one load.

func moveLoadCombine(k [4]byte) uint32 {
	// decomposeAddr breaks the copy into q into byte loads from k, so
	// the combined load is attributed to this line.
	// amd64/v1:`BSWAPL` -`MOVB` -`OR`
	// amd64/v2:`BSWAPL` -`MOVB` -`OR`
	// amd64/v3:`MOVBEL`
	// arm64:`REVW` -`MOVBU` -`ORR`
	q := k
	return binary.BigEndian.Uint32(q[:])
}

type moveLoadBytes struct{ data [16]byte }

// Neither forwarding loads through a Move nor decomposing it may
// introduce misaligned loads from the source.
func moveLoadUnaligned(src *moveLoadBytes) (uint64, uint64) {
	var dst [2]uint64
	// riscv64:-`MOV [0-9]*\(X[0-9]+\),`
	*(*moveLoadBytes)(unsafe.Pointer(&dst)) = *src
	// riscv64:-`MOV [0-9]*\(X[0-9]+\),`
	return dst[0], dst[1]
}

// Decomposing a Move must not introduce misaligned stores to the destination.
func moveStoreUnaligned(dst *moveLoadBytes, first, second uint64) {
	src := [2]uint64{first, second}
	// riscv64:-`MOV X[0-9]+, [0-9]*\(X[0-9]+\)`
	*dst = *(*moveLoadBytes)(unsafe.Pointer(&src))
}
