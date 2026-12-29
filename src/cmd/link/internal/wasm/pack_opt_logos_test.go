// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package wasm

import (
	"bytes"
	"cmd/internal/objabi"
	"encoding/binary"
	"runtime"
	"slices"
	"testing"
)

func makeTestMetadataSection(size int) []byte {
	buf := make([]byte, size)
	patterns := []string{
		"runtime.mallocgc\x00",
		"encoding/json.(*decodeState).object\x00",
		"net/http.(*Transport).roundTrip\x00",
		"reflect.(*rtype).MethodByName\x00",
		"/usr/local/logos/src/runtime/proc.go\x00",
	}
	pos := 0
	idx := uint32(0)
	for pos+64 < size {
		binary.LittleEndian.PutUint32(buf[pos:], 0x1000+idx*16)
		binary.LittleEndian.PutUint32(buf[pos+4:], idx*8)
		pos += 16
		p := patterns[int(idx)%len(patterns)]
		pos += copy(buf[pos:], p)
		idx++
	}
	return buf
}

func makeTestWasmBody() ([]byte, []nonZeroReloc) {
	var b bytes.Buffer
	b.Write([]byte{0x02, 0x04, I64, 0x02, I32}) // 2 local decl groups
	var rels []nonZeroReloc
	for i := 0; i < 40; i++ {
		b.Write([]byte{0x23, 0x00, 0x20, 0x01, 0x37, 0x03, 0x00})
		b.Write(wasmCallPrefix)
		rels = append(rels, nonZeroReloc{off: int32(b.Len()), typ: objabi.R_ADDR, sym: 1})
		b.Write(wasmStoreCall)
		rels = append(rels, nonZeroReloc{off: int32(b.Len()), typ: objabi.R_CALL, sym: 2})
		b.Write(wasmNoresSuffix)
	}
	b.Write([]byte{0x41, 0x00, 0x0b})
	return b.Bytes(), rels
}

func TestSanitizeWasmFuncNameMatchesRegexp(t *testing.T) {
	samples := []string{
		"",
		"runtime.mallocgc",
		"main.TargetFunc_42.abi0",
		"encoding/json.(*decodeState).object·fm",
		"main.generic[go.shape.int_0,example.com/pkg.Pair[string]]",
		"go:buildid",
		"type:.eq.[2]interface {}",
		"unicode·αβγ·함수·🚀",
		string([]byte{'b', 'a', 'd', 0xff, 0xfe, 'x', '.', 'y'}),
	}
	// Also test every single byte value 0x00..0xff individually.
	for b := 0; b < 256; b++ {
		samples = append(samples, "p."+string([]byte{byte(b)})+".q")
	}
	for _, s := range samples {
		got := sanitizeWasmFuncName(s)
		want := nameRegexp.ReplaceAllString(s, "_")
		if got != want {
			t.Fatalf("sanitizeWasmFuncName(%q) = %q, want %q", s, got, want)
		}
	}
}

func TestPackWasmSectionBytesDeterministicAndUnpacks(t *testing.T) {
	// Include compressible chunks, an incompressible pseudo-random chunk, and trailing zeros.
	orig := makeTestMetadataSection(5*wasmPackChunkSize + 12345)
	// Overwrite chunk 2 with high-entropy LCG bytes so mixed compressed/uncompressed chunks are exercised.
	x := uint64(0x9e3779b97f4a7c15)
	incomp := orig[2*wasmPackChunkSize : 3*wasmPackChunkSize]
	for i := range incomp {
		x ^= x << 13
		x ^= x >> 7
		x ^= x << 17
		incomp[i] = byte(x)
	}
	orig = append(orig, make([]byte, 4096)...) // trailing zero padding

	prevProcs := runtime.GOMAXPROCS(1)
	packed1, origLen1, compStart1, nChunks1, lens1, ok1 := packWasmSectionBytes(orig)
	runtime.GOMAXPROCS(4)
	packed4, origLen4, compStart4, nChunks4, lens4, ok4 := packWasmSectionBytes(orig)
	runtime.GOMAXPROCS(prevProcs)

	if !ok1 || !ok4 {
		t.Fatalf("packWasmSectionBytes failed: ok1=%v ok4=%v", ok1, ok4)
	}
	if origLen1 != origLen4 || compStart1 != compStart4 || nChunks1 != nChunks4 {
		t.Fatalf("metadata mismatch between GOMAXPROCS=1 and 4: (%d,%d,%d) vs (%d,%d,%d)",
			origLen1, compStart1, nChunks1, origLen4, compStart4, nChunks4)
	}
	if !slices.Equal(lens1, lens4) {
		t.Fatalf("chunkLens mismatch: %v vs %v", lens1, lens4)
	}
	if !bytes.Equal(packed1, packed4) {
		t.Fatal("packed bytes differ between single-worker and multi-worker runs")
	}
	if lens1[2] != 0 {
		t.Fatalf("expected incompressible chunk 2 to remain raw (chunkLen=0), got %d", lens1[2])
	}
	if !bytes.Equal(packed1[:compStart1], make([]byte, compStart1)) {
		t.Fatal("leading gap before compStart must be all zeros")
	}
	if !simulateInPlaceUnpack(packed1, orig, origLen1, compStart1, lens1) {
		t.Fatal("simulateInPlaceUnpack failed on packed image")
	}

	// Verify verifyRuntimeInflate rejects truncated or trailing-garbage streams.
	validComp := deflateRawBest(orig[:4096])
	if !verifyRuntimeInflate(validComp, orig[:4096]) {
		t.Fatal("verifyRuntimeInflate rejected valid stream")
	}
	if verifyRuntimeInflate(validComp[:len(validComp)-1], orig[:4096]) {
		t.Fatal("verifyRuntimeInflate accepted truncated stream")
	}
	if verifyRuntimeInflate(validComp, orig[:4095]) {
		t.Fatal("verifyRuntimeInflate accepted length-mismatched expected output")
	}
}

func TestParseWasmInstStartsIntoScratchReuseAndUnsortedRelocs(t *testing.T) {
	P, rels := makeTestWasmBody()
	wantBitmap, wantStarts := parseWasmInstStarts(P, rels)
	if wantBitmap == nil || len(wantStarts) == 0 {
		t.Fatal("parseWasmInstStarts failed on valid synthetic body")
	}

	// Reverse relocation slice order and reuse dirty scratch buffers across calls.
	revRels := slices.Clone(rels)
	slices.Reverse(revRels)
	isStartBuf := make([]bool, len(P)+64)
	for i := range isStartBuf {
		isStartBuf[i] = true
	}
	startsBuf := []int32{999, 888, 777}

	gotBitmap, gotStarts, ok := parseWasmInstStartsInto(P, revRels, isStartBuf, startsBuf)
	if !ok {
		t.Fatal("parseWasmInstStartsInto failed on unsorted relocs")
	}
	if !slices.Equal(gotBitmap, wantBitmap) {
		t.Fatal("instruction start bitmap mismatch")
	}
	if !slices.Equal(gotStarts, wantStarts) {
		t.Fatal("instruction start offsets mismatch")
	}
	for idx, off := range gotStarts {
		gotIdx, found := slices.BinarySearch(gotStarts, off)
		if !found || gotIdx != idx {
			t.Fatalf("BinarySearch(%d) = (%d, %v), want (%d, true)", off, gotIdx, found, idx)
		}
	}
}

func BenchmarkPackWasmSection1MiB(b *testing.B) {
	orig := makeTestMetadataSection(16 * wasmPackChunkSize)
	b.ReportAllocs()
	b.SetBytes(int64(len(orig)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _, _, _, _, ok := packWasmSectionBytes(orig)
		if !ok {
			b.Fatal("packWasmSectionBytes failed")
		}
	}
}

func BenchmarkParseInstStartsAndSearch1000Funcs(b *testing.B) {
	P, rels := makeTestWasmBody()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		var isStart []bool
		var starts []int32
		var ok bool
		for fn := 0; fn < 1000; fn++ {
			isStart, starts, ok = parseWasmInstStartsInto(P, rels, isStart, starts)
			if !ok {
				b.Fatal("parse failed")
			}
			_, found := slices.BinarySearch(starts, starts[len(starts)/2])
			if !found {
				b.Fatal("search failed")
			}
			_ = sanitizeWasmFuncName("encoding/json.(*decodeState).object·fm")
		}
	}
}
