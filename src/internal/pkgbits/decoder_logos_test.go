// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package pkgbits

import (
	"encoding/binary"
	"fmt"
	"internal/testenv"
	"strings"
	"testing"
)

func TestDecoderOffsets(t *testing.T) {
	for _, v := range []Version{V0, V5} {
		pw := NewPkgEncoder(v, 0)
		pw.elems[SectionString] = []string{"", strings.Repeat("a", 257), ""}
		pw.elems[SectionBody] = []string{"b", "", "end"}
		var data strings.Builder
		fp := pw.DumpTo(&data)
		pr := NewPkgDecoder("p", data.String())
		if pr.Fingerprint() != fp || pr.TotalElems() != 6 || pr.SyncMarkers() != v.Has(Flags) {
			t.Fatalf("version %d: incorrect fingerprint, element count or sync flag", v)
		}
		for k, elems := range pw.elems {
			if got := pr.NumElems(SectionKind(k)); got != len(elems) {
				t.Errorf("version %d, section %d: got %d elements, want %d", v, k, got, len(elems))
			}
			for i, want := range elems {
				if got := pr.DataIdx(SectionKind(k), RelElemIdx(i)); got != want {
					t.Errorf("version %d, section %d, element %d: got %q, want %q", v, k, i, got, want)
				}
			}
		}
	}
}

func TestDecoderRejectsInvalidTable(t *testing.T) {
	pw := NewPkgEncoder(V5, -1)
	pw.StringIdx("x")
	var data strings.Builder
	pw.DumpTo(&data)
	input := data.String()
	// Version, flags, then the cumulative section counts.
	const header = 4 * (2 + numRelocs)
	oversized := []byte(input)
	binary.LittleEndian.PutUint32(oversized[header-4:], 1<<12)
	nonMonotonic := []byte(input)
	binary.LittleEndian.PutUint32(nonMonotonic[8:], 2)
	binary.LittleEndian.PutUint32(nonMonotonic[12:], 1)
	for name, bad := range map[string]string{
		"short header":         input[:header-1],
		"short table":          input[:header+3],
		"missing byte":         input[:len(input)-1],
		"oversized count":      string(oversized),
		"non-monotonic counts": string(nonMonotonic),
	} {
		t.Run(name, func(t *testing.T) {
			defer func() {
				if recover() == nil {
					t.Fatal("accepted malformed export data")
				}
			}()
			NewPkgDecoder("p", bad)
		})
	}
}

func TestAbsIdxBounds(t *testing.T) {
	pw := NewPkgEncoder(V5, -1)
	pw.StringIdx("x")
	pw.elems[SectionMeta] = []string{"a", "b"}
	var data strings.Builder
	pw.DumpTo(&data)
	pr := NewPkgDecoder("p", data.String())
	for i := range 2 {
		if got := pr.AbsIdx(SectionMeta, RelElemIdx(i)); got != i+1 {
			t.Errorf("AbsIdx(SectionMeta, %d) = %d, want %d", i, got, i+1)
		}
	}
	// The diagnostic lists cumulative counts in their on-disk order.
	var ends [numRelocs]uint32
	var total uint32
	for k, elems := range pw.elems {
		total += uint32(len(elems))
		ends[k] = total
	}
	// Adding the section start to MaxInt32 would wrap on a 32-bit host.
	for _, idx := range []RelElemIdx{-1, 2, 1<<31 - 1} {
		t.Run(fmt.Sprint(idx), func(t *testing.T) {
			defer func() {
				want := fmt.Sprintf("%v:%v is out of bounds; %v", SectionMeta, idx, ends)
				got, ok := recover().(error)
				if !ok || got.Error() != want {
					t.Errorf("panic = %v, want %q", got, want)
				}
			}()
			pr.AbsIdx(SectionMeta, idx)
		})
	}
}

func TestNewPkgDecoderAllocs(t *testing.T) {
	testenv.SkipIfOptimizationOff(t)
	pw := makeBenchPkgEncoder()
	var data strings.Builder
	pw.DumpTo(&data)
	input := data.String()
	var pr PkgDecoder
	allocs := testing.AllocsPerRun(100, func() { pr = NewPkgDecoder("p", input) })
	if allocs != 0 {
		t.Errorf("decoding %d offsets allocated %v times, want 0", pr.TotalElems(), allocs)
	}
}

func BenchmarkPkgDecoder(b *testing.B) {
	pw := makeBenchPkgEncoder()
	var data strings.Builder
	pw.DumpTo(&data)
	input := data.String()
	b.Run("Open", func(b *testing.B) {
		for b.Loop() {
			NewPkgDecoder("p", input)
		}
	})
	b.Run("OpenAndScan", func(b *testing.B) {
		for b.Loop() {
			pr := NewPkgDecoder("p", input)
			for k := SectionKind(0); k < numRelocs; k++ {
				for i := range pr.NumElems(k) {
					pr.DataIdx(k, RelElemIdx(i))
				}
			}
		}
	})
	b.Run("Lookup", func(b *testing.B) {
		pr := NewPkgDecoder("p", input)
		for b.Loop() {
			pr.DataIdx(SectionBody, 1)
		}
	})
}
