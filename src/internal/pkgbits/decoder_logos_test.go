// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package pkgbits

import (
	"encoding/binary"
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
	pr := NewPkgDecoder("p", input)
	t.Run("negative section index", func(t *testing.T) {
		defer func() {
			if recover() == nil {
				t.Fatal("accepted negative relative element index")
			}
		}()
		pr.AbsIdx(SectionMeta, -1)
	})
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
