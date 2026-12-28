// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build wasm

package runtime

import "unsafe"

const (
	wasmPackChunkSize = 65536
	wasmPackMaxChunks = 128
	wasmPackNumSects  = 3
)

type wasmSectPackEntry struct {
	baseAddr  uint32
	origLen   uint32
	compStart uint32
	numChunks uint32
	chunkLens [wasmPackMaxChunks]uint16
}

// wasmSectPacks includes a pointer field so cmd/compile places it in runtime.data
// (sym.SDATA) rather than runtime.noptrdata, allowing runtime.noptrdata itself to
// be compressed and unpacked in place at rt0_go startup alongside .gopclntab and .types.
var wasmSectPacks = struct {
	magic     uint32
	sects     [wasmPackNumSects]wasmSectPackEntry
	clOrder   [19]uint8
	lenExtra  [29]uint8
	distExtra [30]uint8
	_pad      [2]uint8
	lenBase   [29]uint16
	distBase  [30]uint16
	_         [1]uint16
	anchor    *byte
}{
	magic:     0x4c475033,
	clOrder:   [19]uint8{16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15},
	lenExtra:  [29]uint8{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0},
	distExtra: [30]uint8{0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13},
	lenBase:   [29]uint16{3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258},
	distBase:  [30]uint16{1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577},
}

// Zero-initialized scratch buffers reside in .noptrbss (0 bytes in .wasm file)
// and avoid Go stack frame usage inside nosplit startup initialization.
var (
	wasmUnpackBuf [wasmPackChunkSize]byte
	wasmLitCnt    [16]uint16
	wasmLitSym    [288]uint16
	wasmDistCnt   [16]uint16
	wasmDistSym   [32]uint16
	wasmClCnt     [16]uint16
	wasmClSym     [19]uint16
	wasmCodeLens  [320]uint8
)

//go:nosplit
func wasmPtrReadU8(base uintptr, off uint32) uint8 {
	return *(*uint8)(unsafe.Pointer(base + uintptr(off)))
}

//go:nosplit
func wasmPtrWriteU8(base uintptr, off uint32, v uint8) {
	*(*uint8)(unsafe.Pointer(base + uintptr(off))) = v
}

//go:nosplit
func wasmPtrReadU16(base uintptr, idx uint32) uint16 {
	return *(*uint16)(unsafe.Pointer(base + uintptr(idx)*2))
}

//go:nosplit
func wasmPtrWriteU16(base uintptr, idx uint32, v uint16) {
	*(*uint16)(unsafe.Pointer(base + uintptr(idx)*2)) = v
}

// wasmUnpackData unpacks compressed metadata sections (.gopclntab, .types, and
// .noptrdata) in place at the entry of runtime.rt0_go before runtime.check or
// schedinit inspects any metadata.
//
//go:nosplit
func wasmUnpackData() {
	if wasmSectPacks.magic == 0 {
		return
	}
	wasmSectPacks.magic = 0
	sectsBase := uintptr(unsafe.Pointer(&wasmSectPacks.sects[0]))
	entrySize := unsafe.Sizeof(wasmSectPackEntry{})
	for s := uintptr(0); s < wasmPackNumSects; s++ {
		ep := (*wasmSectPackEntry)(unsafe.Pointer(sectsBase + s*entrySize))
		if ep.numChunks == 0 || ep.origLen == 0 {
			continue
		}
		wasmUnpackSection(ep)
	}
}

//go:nosplit
func wasmUnpackSection(ep *wasmSectPackEntry) {
	base := uintptr(ep.baseAddr)
	origLen := ep.origLen
	compPos := ep.compStart
	dstPos := uint32(0)
	nChunks := ep.numChunks
	lensBase := uintptr(unsafe.Pointer(&ep.chunkLens[0]))
	bufBase := uintptr(unsafe.Pointer(&wasmUnpackBuf[0]))

	for k := uint32(0); k < nChunks; k++ {
		rawLen := uint32(wasmPackChunkSize)
		if origLen-dstPos < rawLen {
			rawLen = origLen - dstPos
		}
		cLen := uint32(wasmPtrReadU16(lensBase, k))
		if cLen == 0 {
			if compPos != dstPos {
				for i := uint32(0); i < rawLen; i++ {
					wasmPtrWriteU8(base, dstPos+i, wasmPtrReadU8(base, compPos+i))
				}
			}
			compPos += rawLen
			dstPos += rawLen
			continue
		}
		for i := uint32(0); i < cLen; i++ {
			wasmPtrWriteU8(bufBase, i, wasmPtrReadU8(base, compPos+i))
		}
		wasmInflateChunk(bufBase, cLen, base+uintptr(dstPos), rawLen)
		compPos += cLen
		dstPos += rawLen
	}
}

//go:nosplit
func wasmBuildHuff(cntBase, symBase, lensBase uintptr, n uint32) {
	for i := uint32(0); i < 16; i++ {
		wasmPtrWriteU16(cntBase, i, 0)
	}
	for i := uint32(0); i < n; i++ {
		l := uint32(wasmPtrReadU8(lensBase, i))
		if l > 0 && l < 16 {
			wasmPtrWriteU16(cntBase, l, wasmPtrReadU16(cntBase, l)+1)
		}
	}
	var offs [16]uint16
	offBase := uintptr(unsafe.Pointer(&offs[0]))
	sum := uint16(0)
	wasmPtrWriteU16(offBase, 0, 0)
	for l := uint32(1); l < 16; l++ {
		wasmPtrWriteU16(offBase, l, sum)
		sum += wasmPtrReadU16(cntBase, l)
	}
	for i := uint32(0); i < n; i++ {
		l := uint32(wasmPtrReadU8(lensBase, i))
		if l > 0 && l < 16 {
			pos := uint32(wasmPtrReadU16(offBase, l))
			wasmPtrWriteU16(symBase, pos, uint16(i))
			wasmPtrWriteU16(offBase, l, uint16(pos+1))
		}
	}
}

//go:nosplit
func wasmInflateChunk(srcBase uintptr, srcLen uint32, dstBase uintptr, dstCap uint32) {
	si := uint32(0)
	di := uint32(0)
	bitbuf := uint32(0)
	nbits := uint32(0)

	litCntBase := uintptr(unsafe.Pointer(&wasmLitCnt[0]))
	litSymBase := uintptr(unsafe.Pointer(&wasmLitSym[0]))
	distCntBase := uintptr(unsafe.Pointer(&wasmDistCnt[0]))
	distSymBase := uintptr(unsafe.Pointer(&wasmDistSym[0]))
	clCntBase := uintptr(unsafe.Pointer(&wasmClCnt[0]))
	clSymBase := uintptr(unsafe.Pointer(&wasmClSym[0]))
	lensBase := uintptr(unsafe.Pointer(&wasmCodeLens[0]))
	clOrderBase := uintptr(unsafe.Pointer(&wasmSectPacks.clOrder[0]))
	lenBasePtr := uintptr(unsafe.Pointer(&wasmSectPacks.lenBase[0]))
	lenExtraPtr := uintptr(unsafe.Pointer(&wasmSectPacks.lenExtra[0]))
	distBasePtr := uintptr(unsafe.Pointer(&wasmSectPacks.distBase[0]))
	distExtraPtr := uintptr(unsafe.Pointer(&wasmSectPacks.distExtra[0]))

	for {
		for nbits < 3 && si < srcLen {
			bitbuf |= uint32(wasmPtrReadU8(srcBase, si)) << nbits
			si++
			nbits += 8
		}
		bfinal := bitbuf & 1
		btype := (bitbuf >> 1) & 3
		bitbuf >>= 3
		nbits -= 3

		if btype == 0 {
			drop := nbits & 7
			bitbuf >>= drop
			nbits -= drop
			for nbits < 32 && si < srcLen {
				bitbuf |= uint32(wasmPtrReadU8(srcBase, si)) << nbits
				si++
				nbits += 8
			}
			blen := bitbuf & 0xffff
			bitbuf = 0
			nbits = 0
			for i := uint32(0); i < blen; i++ {
				wasmPtrWriteU8(dstBase, di, wasmPtrReadU8(srcBase, si))
				di++
				si++
			}
			if bfinal != 0 {
				return
			}
			continue
		}

		if btype == 1 {
			for i := uint32(0); i < 144; i++ {
				wasmPtrWriteU8(lensBase, i, 8)
			}
			for i := uint32(144); i < 256; i++ {
				wasmPtrWriteU8(lensBase, i, 9)
			}
			for i := uint32(256); i < 280; i++ {
				wasmPtrWriteU8(lensBase, i, 7)
			}
			for i := uint32(280); i < 288; i++ {
				wasmPtrWriteU8(lensBase, i, 8)
			}
			wasmBuildHuff(litCntBase, litSymBase, lensBase, 288)
			for i := uint32(0); i < 32; i++ {
				wasmPtrWriteU8(lensBase, i, 5)
			}
			wasmBuildHuff(distCntBase, distSymBase, lensBase, 32)
		} else {
			for nbits < 14 && si < srcLen {
				bitbuf |= uint32(wasmPtrReadU8(srcBase, si)) << nbits
				si++
				nbits += 8
			}
			hlit := (bitbuf & 0x1f) + 257
			hdist := ((bitbuf >> 5) & 0x1f) + 1
			hclen := ((bitbuf >> 10) & 0x0f) + 4
			bitbuf >>= 14
			nbits -= 14

			for i := uint32(0); i < 19; i++ {
				wasmPtrWriteU8(lensBase, i, 0)
			}
			for i := uint32(0); i < hclen; i++ {
				if nbits < 3 && si < srcLen {
					bitbuf |= uint32(wasmPtrReadU8(srcBase, si)) << nbits
					si++
					nbits += 8
				}
				ord := uint32(wasmPtrReadU8(clOrderBase, i))
				wasmPtrWriteU8(lensBase, ord, uint8(bitbuf&7))
				bitbuf >>= 3
				nbits -= 3
			}
			wasmBuildHuff(clCntBase, clSymBase, lensBase, 19)

			total := hlit + hdist
			idx := uint32(0)
			for idx < total {
				code := uint32(0)
				first := uint32(0)
				hidx := uint32(0)
				sym := uint32(0)
				for l := uint32(1); l <= 15; l++ {
					if nbits == 0 && si < srcLen {
						bitbuf = uint32(wasmPtrReadU8(srcBase, si))
						si++
						nbits = 8
					}
					code |= bitbuf & 1
					bitbuf >>= 1
					nbits--
					cnt := uint32(wasmPtrReadU16(clCntBase, l))
					if code < first+cnt {
						sym = uint32(wasmPtrReadU16(clSymBase, hidx+(code-first)))
						break
					}
					hidx += cnt
					first = (first + cnt) << 1
					code <<= 1
				}
				if sym < 16 {
					wasmPtrWriteU8(lensBase, idx, uint8(sym))
					idx++
				} else if sym == 16 {
					if nbits < 2 && si < srcLen {
						bitbuf |= uint32(wasmPtrReadU8(srcBase, si)) << nbits
						si++
						nbits += 8
					}
					rep := (bitbuf & 3) + 3
					bitbuf >>= 2
					nbits -= 2
					prev := wasmPtrReadU8(lensBase, idx-1)
					for r := uint32(0); r < rep; r++ {
						wasmPtrWriteU8(lensBase, idx, prev)
						idx++
					}
				} else if sym == 17 {
					if nbits < 3 && si < srcLen {
						bitbuf |= uint32(wasmPtrReadU8(srcBase, si)) << nbits
						si++
						nbits += 8
					}
					rep := (bitbuf & 7) + 3
					bitbuf >>= 3
					nbits -= 3
					for r := uint32(0); r < rep; r++ {
						wasmPtrWriteU8(lensBase, idx, 0)
						idx++
					}
				} else {
					if nbits < 7 && si < srcLen {
						bitbuf |= uint32(wasmPtrReadU8(srcBase, si)) << nbits
						si++
						nbits += 8
					}
					rep := (bitbuf & 0x7f) + 11
					bitbuf >>= 7
					nbits -= 7
					for r := uint32(0); r < rep; r++ {
						wasmPtrWriteU8(lensBase, idx, 0)
						idx++
					}
				}
			}
			wasmBuildHuff(litCntBase, litSymBase, lensBase, hlit)
			wasmBuildHuff(distCntBase, distSymBase, lensBase+uintptr(hlit), hdist)
		}

		for {
			code := uint32(0)
			first := uint32(0)
			hidx := uint32(0)
			sym := uint32(256)
			for l := uint32(1); l <= 15; l++ {
				if nbits == 0 && si < srcLen {
					bitbuf = uint32(wasmPtrReadU8(srcBase, si))
					si++
					nbits = 8
				}
				code |= bitbuf & 1
				bitbuf >>= 1
				nbits--
				cnt := uint32(wasmPtrReadU16(litCntBase, l))
				if code < first+cnt {
					sym = uint32(wasmPtrReadU16(litSymBase, hidx+(code-first)))
					break
				}
				hidx += cnt
				first = (first + cnt) << 1
				code <<= 1
			}
			if sym < 256 {
				wasmPtrWriteU8(dstBase, di, uint8(sym))
				di++
				continue
			}
			if sym == 256 {
				break
			}
			li := sym - 257
			mlen := uint32(wasmPtrReadU16(lenBasePtr, li))
			lex := uint32(wasmPtrReadU8(lenExtraPtr, li))
			if lex > 0 {
				for nbits < lex && si < srcLen {
					bitbuf |= uint32(wasmPtrReadU8(srcBase, si)) << nbits
					si++
					nbits += 8
				}
				mlen += bitbuf & ((uint32(1) << lex) - 1)
				bitbuf >>= lex
				nbits -= lex
			}

			dcode := uint32(0)
			dfirst := uint32(0)
			dhidx := uint32(0)
			dsym := uint32(0)
			for l := uint32(1); l <= 15; l++ {
				if nbits == 0 && si < srcLen {
					bitbuf = uint32(wasmPtrReadU8(srcBase, si))
					si++
					nbits = 8
				}
				dcode |= bitbuf & 1
				bitbuf >>= 1
				nbits--
				cnt := uint32(wasmPtrReadU16(distCntBase, l))
				if dcode < dfirst+cnt {
					dsym = uint32(wasmPtrReadU16(distSymBase, dhidx+(dcode-dfirst)))
					break
				}
				dhidx += cnt
				dfirst = (dfirst + cnt) << 1
				dcode <<= 1
			}
			dist := uint32(wasmPtrReadU16(distBasePtr, dsym))
			dex := uint32(wasmPtrReadU8(distExtraPtr, dsym))
			if dex > 0 {
				for nbits < dex && si < srcLen {
					bitbuf |= uint32(wasmPtrReadU8(srcBase, si)) << nbits
					si++
					nbits += 8
				}
				dist += bitbuf & ((uint32(1) << dex) - 1)
				bitbuf >>= dex
				nbits -= dex
			}

			for i := uint32(0); i < mlen; i++ {
				wasmPtrWriteU8(dstBase, di, wasmPtrReadU8(dstBase, di-dist))
				di++
			}
		}

		if bfinal != 0 {
			return
		}
	}
}
