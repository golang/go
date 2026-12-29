// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package wasm

import (
	"bytes"
	"compress/flate"
	"encoding/binary"
	"io"
	"runtime"
	"sync"
	"sync/atomic"

	"cmd/link/internal/ld"
	"cmd/link/internal/loader"
)

const (
	wasmPackChunkSize = 65536
	wasmPackMaxChunks = 128
	wasmPackNumSects  = 3
	wasmPackEntrySize = 16 + 2*wasmPackMaxChunks // 272 bytes
)

type wasmPackWorker struct {
	zw      *flate.Writer
	zr      io.ReadCloser
	compBuf bytes.Buffer
	srcRdr  bytes.Reader
	stdOut  [wasmPackChunkSize]byte
	mirOut  [wasmPackChunkSize]byte
	litCnt  [16]uint16
	distCnt [16]uint16
	clCnt   [16]uint16
	litSym  [288]uint16
	distSym [32]uint16
	clSym   [19]uint16
	lens    [320]uint8
}

var wasmPackWorkerPool = sync.Pool{
	New: func() any {
		return new(wasmPackWorker)
	},
}

func acquireWasmPackWorker() *wasmPackWorker {
	return wasmPackWorkerPool.Get().(*wasmPackWorker)
}

func releaseWasmPackWorker(w *wasmPackWorker) {
	w.compBuf.Reset()
	w.srcRdr.Reset(nil)
	wasmPackWorkerPool.Put(w)
}

func (w *wasmPackWorker) deflateBest(raw []byte) []byte {
	w.compBuf.Reset()
	if w.zw == nil {
		zw, err := flate.NewWriter(&w.compBuf, flate.BestCompression)
		if err != nil {
			return nil
		}
		w.zw = zw
	} else {
		w.zw.Reset(&w.compBuf)
	}
	if _, err := w.zw.Write(raw); err != nil {
		return nil
	}
	if err := w.zw.Close(); err != nil {
		return nil
	}
	return w.compBuf.Bytes()
}

func (w *wasmPackWorker) verifyInflate(comp, expected []byte) bool {
	expLen := len(expected)
	if expLen > wasmPackChunkSize {
		return verifyRuntimeInflateFallback(comp, expected)
	}
	w.srcRdr.Reset(comp)
	if w.zr == nil {
		w.zr = flate.NewReader(&w.srcRdr)
	} else if rst, ok := w.zr.(flate.Resetter); ok {
		if err := rst.Reset(&w.srcRdr, nil); err != nil {
			return false
		}
	} else {
		w.zr = flate.NewReader(&w.srcRdr)
	}
	if expLen > 0 {
		n, err := io.ReadFull(w.zr, w.stdOut[:expLen])
		if n != expLen || (err != nil && err != io.ErrUnexpectedEOF) {
			_ = w.zr.Close()
			return false
		}
	}
	var extra [1]byte
	nExtra, errEOF := w.zr.Read(extra[:])
	closeErr := w.zr.Close()
	if nExtra != 0 || errEOF != io.EOF || closeErr != nil {
		return false
	}
	if !bytes.Equal(w.stdOut[:expLen], expected) {
		return false
	}

	gotMir, ok := runtimeInflateMirrorScratch(
		w.mirOut[:0],
		comp,
		expLen,
		&w.litCnt,
		&w.distCnt,
		&w.clCnt,
		&w.litSym,
		&w.distSym,
		&w.clSym,
		&w.lens,
	)
	return ok && bytes.Equal(gotMir, expected)
}

func (w *wasmPackWorker) compressAndVerifyChunk(raw []byte) []byte {
	comp := w.deflateBest(raw)
	if len(comp) == 0 || len(comp)+32 >= len(raw) || len(comp) > 0xffff {
		return nil
	}
	if !w.verifyInflate(comp, raw) {
		return nil
	}
	return bytes.Clone(comp)
}

// packWasmSectionBytes compresses a single section buffer in 64 KiB raw DEFLATE
// chunks across bounded worker goroutines and verifies full in-place startup
// unpacking before returning the packed image.
func packWasmSectionBytes(orig []byte) (packed []byte, origLen, compStart, nChunks int, chunkLens []uint16, ok bool) {
	origLen = len(orig)
	for origLen > 0 && orig[origLen-1] == 0 {
		origLen--
	}
	if origLen < 512 {
		return nil, 0, 0, 0, nil, false
	}
	nChunks = (origLen + wasmPackChunkSize - 1) / wasmPackChunkSize
	if nChunks > wasmPackMaxChunks {
		return nil, 0, 0, 0, nil, false
	}

	chunks := make([][]byte, nChunks)
	chunkLens = make([]uint16, nChunks)

	workers := min(nChunks, max(1, runtime.GOMAXPROCS(0)))
	if workers == 1 {
		w := acquireWasmPackWorker()
		for k := 0; k < nChunks; k++ {
			start := k * wasmPackChunkSize
			end := min(start+wasmPackChunkSize, origLen)
			raw := orig[start:end]
			if comp := w.compressAndVerifyChunk(raw); comp != nil {
				chunks[k] = comp
				chunkLens[k] = uint16(len(comp))
			} else {
				chunks[k] = raw
			}
		}
		releaseWasmPackWorker(w)
	} else {
		var next atomic.Int32
		var wg sync.WaitGroup
		wg.Add(workers)
		for range workers {
			go func() {
				defer wg.Done()
				w := acquireWasmPackWorker()
				defer releaseWasmPackWorker(w)
				for {
					k := int(next.Add(1) - 1)
					if k >= nChunks {
						return
					}
					start := k * wasmPackChunkSize
					end := min(start+wasmPackChunkSize, origLen)
					raw := orig[start:end]
					if comp := w.compressAndVerifyChunk(raw); comp != nil {
						chunks[k] = comp
						chunkLens[k] = uint16(len(comp))
					} else {
						chunks[k] = raw
					}
				}
			}()
		}
		wg.Wait()
	}

	totalEnc := 0
	anyCompressed := false
	for k := 0; k < nChunks; k++ {
		totalEnc += len(chunks[k])
		if chunkLens[k] != 0 {
			anyCompressed = true
		}
	}
	if !anyCompressed || totalEnc+256 >= origLen {
		return nil, 0, 0, 0, nil, false
	}

	compStart = origLen - totalEnc
	packed = make([]byte, len(orig))
	pos := compStart
	for _, ch := range chunks {
		pos += copy(packed[pos:], ch)
	}
	if pos != origLen {
		return nil, 0, 0, 0, nil, false
	}
	if !simulateInPlaceUnpack(packed, orig, origLen, compStart, chunkLens) {
		return nil, 0, 0, 0, nil, false
	}
	return packed, origLen, compStart, nChunks, chunkLens, true
}

// packWasmDataSects losslessly compresses .gopclntab, .types, and .noptrdata in
// 64 KiB raw DEFLATE blocks packed at the high end of each section's
// linear-memory range, leaving leading zero gaps omitted from the Wasm Data
// section and verifying bit-for-bit in-place startup unpacking at link time.
func packWasmDataSects(ctxt *ld.Link, ldr *loader.Loader) {
	if !logosWasmPackDataEnabled() {
		return
	}
	packSym := ldr.Lookup("runtime.wasmSectPacks", 0)
	if packSym == 0 || !ldr.AttrReachable(packSym) {
		return
	}
	packSect := ldr.SymSect(packSym)
	if packSect == nil {
		return
	}
	packSectIdx := -1
	for i := range dataSects {
		if dataSects[i].sect == packSect {
			packSectIdx = i
			break
		}
	}
	if packSectIdx < 0 {
		return
	}
	packOff := int(ldr.SymValue(packSym) - int64(packSect.Vaddr))
	needBytes := 4 + wasmPackNumSects*wasmPackEntrySize
	if packOff < 0 || packOff+needBytes > len(dataSects[packSectIdx].data) {
		return
	}
	if binary.LittleEndian.Uint32(dataSects[packSectIdx].data[packOff:packOff+4]) != 0x4c475033 {
		return
	}

	targetSyms := [wasmPackNumSects]string{
		"runtime.pclntab",
		"runtime.types",
		"runtime.noptrdata",
	}

	packSectCopy := bytes.Clone(dataSects[packSectIdx].data)
	modified := false

	for slot, symName := range targetSyms {
		ts := ldr.Lookup(symName, 0)
		if ts == 0 {
			continue
		}
		tsect := ldr.SymSect(ts)
		if tsect == nil {
			continue
		}
		dsIdx := -1
		for i := range dataSects {
			if dataSects[i].sect == tsect {
				dsIdx = i
				break
			}
		}
		if dsIdx < 0 || dsIdx == packSectIdx {
			continue
		}

		packed, origLen, compStart, nChunks, chunkLens, ok := packWasmSectionBytes(dataSects[dsIdx].data)
		if !ok {
			continue
		}

		dataSects[dsIdx].data = packed
		entryOff := packOff + 4 + slot*wasmPackEntrySize
		binary.LittleEndian.PutUint32(packSectCopy[entryOff+0:], uint32(tsect.Vaddr))
		binary.LittleEndian.PutUint32(packSectCopy[entryOff+4:], uint32(origLen))
		binary.LittleEndian.PutUint32(packSectCopy[entryOff+8:], uint32(compStart))
		binary.LittleEndian.PutUint32(packSectCopy[entryOff+12:], uint32(nChunks))
		for k, cl := range chunkLens {
			binary.LittleEndian.PutUint16(packSectCopy[entryOff+16+k*2:], cl)
		}
		modified = true
	}

	if modified {
		dataSects[packSectIdx].data = packSectCopy
	}
}

func deflateRawBest(raw []byte) []byte {
	w := acquireWasmPackWorker()
	defer releaseWasmPackWorker(w)
	comp := w.deflateBest(raw)
	if comp == nil {
		return nil
	}
	return bytes.Clone(comp)
}

func verifyRuntimeInflateFallback(comp, expected []byte) bool {
	zr := flate.NewReader(bytes.NewReader(comp))
	got, err := io.ReadAll(zr)
	_ = zr.Close()
	if err != nil || !bytes.Equal(got, expected) {
		return false
	}
	got2, ok := runtimeInflateMirror(comp, len(expected))
	return ok && bytes.Equal(got2, expected)
}

func verifyRuntimeInflate(comp, expected []byte) bool {
	w := acquireWasmPackWorker()
	defer releaseWasmPackWorker(w)
	return w.verifyInflate(comp, expected)
}

func simulateInPlaceUnpack(packed, orig []byte, origLen, compStart int, chunkLens []uint16) bool {
	sim := bytes.Clone(packed)
	w := acquireWasmPackWorker()
	defer releaseWasmPackWorker(w)

	compPos := compStart
	dstPos := 0
	for _, cl := range chunkLens {
		rawLen := wasmPackChunkSize
		if origLen-dstPos < rawLen {
			rawLen = origLen - dstPos
		}
		if compPos < dstPos {
			return false
		}
		if cl == 0 {
			if compPos != dstPos {
				copy(sim[dstPos:dstPos+rawLen], sim[compPos:compPos+rawLen])
			}
			compPos += rawLen
			dstPos += rawLen
			continue
		}
		cLen := int(cl)
		if cLen > len(w.stdOut) || compPos+cLen > len(sim) {
			return false
		}
		copy(w.stdOut[:cLen], sim[compPos:compPos+cLen])
		out, ok := runtimeInflateMirrorScratch(
			sim[dstPos:dstPos:dstPos+rawLen],
			w.stdOut[:cLen],
			rawLen,
			&w.litCnt,
			&w.distCnt,
			&w.clCnt,
			&w.litSym,
			&w.distSym,
			&w.clSym,
			&w.lens,
		)
		if !ok || len(out) != rawLen {
			return false
		}
		compPos += cLen
		dstPos += rawLen
	}
	return bytes.Equal(sim, orig)
}

var (
	mirrorClOrder   = [19]uint8{16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15}
	mirrorLenBase   = [29]uint16{3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258}
	mirrorLenExtra  = [29]uint8{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0}
	mirrorDistBase  = [30]uint16{1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577}
	mirrorDistExtra = [30]uint8{0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13}
)

func mirrorBuildHuff(cnt []uint16, sym []uint16, lens []uint8, n int) {
	clear(cnt[:16])
	for i := 0; i < n; i++ {
		if l := lens[i]; l > 0 && l < 16 {
			cnt[l]++
		}
	}
	var offs [16]uint16
	sum := uint16(0)
	for l := 1; l < 16; l++ {
		offs[l] = sum
		sum += cnt[l]
	}
	for i := 0; i < n; i++ {
		if l := lens[i]; l > 0 && l < 16 {
			sym[offs[l]] = uint16(i)
			offs[l]++
		}
	}
}

// runtimeInflateMirror executes the exact bit-buffer and Huffman state machine
// used by runtime.wasmInflateChunk so any edge case (such as stored-block
// bitbuf byte draining) is verified before emission.
func runtimeInflateMirror(src []byte, dstCap int) ([]byte, bool) {
	var litCnt, distCnt, clCnt [16]uint16
	var litSym [288]uint16
	var distSym [32]uint16
	var clSym [19]uint16
	var lens [320]uint8
	dst := make([]byte, 0, dstCap)
	return runtimeInflateMirrorScratch(dst, src, dstCap, &litCnt, &distCnt, &clCnt, &litSym, &distSym, &clSym, &lens)
}

func runtimeInflateMirrorScratch(
	dst []byte,
	src []byte,
	dstCap int,
	litCnt, distCnt, clCnt *[16]uint16,
	litSym *[288]uint16,
	distSym *[32]uint16,
	clSym *[19]uint16,
	lens *[320]uint8,
) ([]byte, bool) {
	dst = dst[:0]
	si := 0
	srcLen := len(src)
	bitbuf := uint32(0)
	nbits := uint32(0)

	for {
		for nbits < 3 && si < srcLen {
			bitbuf |= uint32(src[si]) << nbits
			si++
			nbits += 8
		}
		if nbits < 3 {
			return nil, false
		}
		bfinal := bitbuf & 1
		btype := (bitbuf >> 1) & 3
		bitbuf >>= 3
		nbits -= 3

		if btype == 3 {
			return nil, false
		}
		if btype == 0 {
			drop := nbits & 7
			bitbuf >>= drop
			nbits -= drop
			for nbits < 32 && si < srcLen {
				bitbuf |= uint32(src[si]) << nbits
				si++
				nbits += 8
			}
			if nbits != 32 {
				return nil, false
			}
			blen := int(bitbuf & 0xffff)
			nlen := int((bitbuf >> 16) & 0xffff)
			if blen^0xffff != nlen || si+blen > srcLen || len(dst)+blen > dstCap {
				return nil, false
			}
			bitbuf = 0
			nbits = 0
			dst = append(dst, src[si:si+blen]...)
			si += blen
			if bfinal != 0 {
				return dst, true
			}
			continue
		}

		if btype == 1 {
			for i := 0; i < 144; i++ {
				lens[i] = 8
			}
			for i := 144; i < 256; i++ {
				lens[i] = 9
			}
			for i := 256; i < 280; i++ {
				lens[i] = 7
			}
			for i := 280; i < 288; i++ {
				lens[i] = 8
			}
			mirrorBuildHuff(litCnt[:], litSym[:], lens[:], 288)
			for i := 0; i < 32; i++ {
				lens[i] = 5
			}
			mirrorBuildHuff(distCnt[:], distSym[:], lens[:], 32)
		} else {
			for nbits < 14 && si < srcLen {
				bitbuf |= uint32(src[si]) << nbits
				si++
				nbits += 8
			}
			if nbits < 14 {
				return nil, false
			}
			hlit := int(bitbuf&0x1f) + 257
			hdist := int((bitbuf>>5)&0x1f) + 1
			hclen := int((bitbuf>>10)&0x0f) + 4
			bitbuf >>= 14
			nbits -= 14

			clear(lens[:19])
			for i := 0; i < hclen; i++ {
				if nbits < 3 && si < srcLen {
					bitbuf |= uint32(src[si]) << nbits
					si++
					nbits += 8
				}
				if nbits < 3 {
					return nil, false
				}
				lens[mirrorClOrder[i]] = uint8(bitbuf & 7)
				bitbuf >>= 3
				nbits -= 3
			}
			mirrorBuildHuff(clCnt[:], clSym[:], lens[:], 19)

			total := hlit + hdist
			if total > len(lens) {
				return nil, false
			}
			idx := 0
			for idx < total {
				code, first, hidx := uint32(0), uint32(0), uint32(0)
				sym := -1
				for l := 1; l <= 15; l++ {
					if nbits == 0 && si < srcLen {
						bitbuf = uint32(src[si])
						si++
						nbits = 8
					}
					if nbits == 0 {
						return nil, false
					}
					code |= bitbuf & 1
					bitbuf >>= 1
					nbits--
					cnt := uint32(clCnt[l])
					if code < first+cnt {
						sym = int(clSym[hidx+(code-first)])
						break
					}
					hidx += cnt
					first = (first + cnt) << 1
					code <<= 1
				}
				if sym < 0 {
					return nil, false
				}
				if sym < 16 {
					lens[idx] = uint8(sym)
					idx++
				} else if sym == 16 {
					if nbits < 2 && si < srcLen {
						bitbuf |= uint32(src[si]) << nbits
						si++
						nbits += 8
					}
					if idx == 0 || nbits < 2 {
						return nil, false
					}
					rep := int(bitbuf&3) + 3
					bitbuf >>= 2
					nbits -= 2
					prev := lens[idx-1]
					if idx+rep > total {
						return nil, false
					}
					for r := 0; r < rep; r++ {
						lens[idx] = prev
						idx++
					}
				} else if sym == 17 {
					if nbits < 3 && si < srcLen {
						bitbuf |= uint32(src[si]) << nbits
						si++
						nbits += 8
					}
					if nbits < 3 {
						return nil, false
					}
					rep := int(bitbuf&7) + 3
					bitbuf >>= 3
					nbits -= 3
					if idx+rep > total {
						return nil, false
					}
					for r := 0; r < rep; r++ {
						lens[idx] = 0
						idx++
					}
				} else {
					if nbits < 7 && si < srcLen {
						bitbuf |= uint32(src[si]) << nbits
						si++
						nbits += 8
					}
					if nbits < 7 {
						return nil, false
					}
					rep := int(bitbuf&0x7f) + 11
					bitbuf >>= 7
					nbits -= 7
					if idx+rep > total {
						return nil, false
					}
					for r := 0; r < rep; r++ {
						lens[idx] = 0
						idx++
					}
				}
			}
			mirrorBuildHuff(litCnt[:], litSym[:], lens[:], hlit)
			mirrorBuildHuff(distCnt[:], distSym[:], lens[hlit:], hdist)
		}

		for {
			code, first, hidx := uint32(0), uint32(0), uint32(0)
			sym := -1
			for l := 1; l <= 15; l++ {
				if nbits == 0 && si < srcLen {
					bitbuf = uint32(src[si])
					si++
					nbits = 8
				}
				if nbits == 0 {
					return nil, false
				}
				code |= bitbuf & 1
				bitbuf >>= 1
				nbits--
				cnt := uint32(litCnt[l])
				if code < first+cnt {
					sym = int(litSym[hidx+(code-first)])
					break
				}
				hidx += cnt
				first = (first + cnt) << 1
				code <<= 1
			}
			if sym < 0 {
				return nil, false
			}
			if sym < 256 {
				if len(dst) >= dstCap {
					return nil, false
				}
				dst = append(dst, byte(sym))
				continue
			}
			if sym == 256 {
				break
			}
			li := sym - 257
			if li >= len(mirrorLenBase) {
				return nil, false
			}
			mlen := int(mirrorLenBase[li])
			lex := uint32(mirrorLenExtra[li])
			if lex > 0 {
				for nbits < lex && si < srcLen {
					bitbuf |= uint32(src[si]) << nbits
					si++
					nbits += 8
				}
				if nbits < lex {
					return nil, false
				}
				mlen += int(bitbuf & ((uint32(1) << lex) - 1))
				bitbuf >>= lex
				nbits -= lex
			}

			dcode, dfirst, dhidx := uint32(0), uint32(0), uint32(0)
			dsym := -1
			for l := 1; l <= 15; l++ {
				if nbits == 0 && si < srcLen {
					bitbuf = uint32(src[si])
					si++
					nbits = 8
				}
				if nbits == 0 {
					return nil, false
				}
				dcode |= bitbuf & 1
				bitbuf >>= 1
				nbits--
				cnt := uint32(distCnt[l])
				if dcode < dfirst+cnt {
					dsym = int(distSym[dhidx+(dcode-dfirst)])
					break
				}
				dhidx += cnt
				dfirst = (dfirst + cnt) << 1
				dcode <<= 1
			}
			if dsym < 0 || dsym >= len(mirrorDistBase) {
				return nil, false
			}
			dist := int(mirrorDistBase[dsym])
			dex := uint32(mirrorDistExtra[dsym])
			if dex > 0 {
				for nbits < dex && si < srcLen {
					bitbuf |= uint32(src[si]) << nbits
					si++
					nbits += 8
				}
				if nbits < dex {
					return nil, false
				}
				dist += int(bitbuf & ((uint32(1) << dex) - 1))
				bitbuf >>= dex
				nbits -= dex
			}
			if dist <= 0 || dist > len(dst) || len(dst)+mlen > dstCap {
				return nil, false
			}
			for i := 0; i < mlen; i++ {
				dst = append(dst, dst[len(dst)-dist])
			}
		}

		if bfinal != 0 {
			return dst, true
		}
	}
}
