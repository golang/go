// compile

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package p

import (
	"encoding/binary"
	"math/bits"
	"unsafe"
)

type hdr struct{ a, b, c uint32 }

var (
	g   = hdr{3, 0, 1}
	g16 uint16
	g32 uint32
	g64 uint64
)

func (d *hdr) toBytes() []byte {
	b := make([]byte, 12)
	binary.LittleEndian.PutUint32(b[0:4], d.a-1)
	binary.LittleEndian.PutUint32(b[4:8], d.b)
	binary.LittleEndian.PutUint32(b[8:12], d.c)
	return b
}

func F() []byte    { return g.toBytes() }
func L32() uint32  { return bits.ReverseBytes32(g32) }
func L64() uint64  { return bits.ReverseBytes64(g64) }
func S32(x uint32) { g32 = bits.ReverseBytes32(x) }
func S64(x uint64) { g64 = bits.ReverseBytes64(x) }
func L16() uint16  { return binary.LittleEndian.Uint16((*[2]byte)(unsafe.Pointer(&g16))[:]) }
func S16(x uint16) { binary.LittleEndian.PutUint16((*[2]byte)(unsafe.Pointer(&g16))[:], x) }
