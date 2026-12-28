// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package pkgbits

import (
	"internal/testenv"
	"strings"
	"testing"
)

func TestEncoderFlush(t *testing.T) {
	relocs := []RefTableEntry{{SectionType, 300}, {SectionString, 0}}
	for _, tc := range []struct {
		name   string
		frames int
		relocs []RefTableEntry
		body   string
		header []byte
	}{
		{"empty", -1, nil, "", []byte{0}},
		{"plain", -1, relocs, "body", []byte{2, byte(SectionType), 0xac, 2, byte(SectionString), 0}},
		// The relocation header must never record stack frames, even when
		// the encoder records them for the rest of the element.
		{"sync", 2, relocs, "body", []byte{
			byte(SyncRelocs), 0, byte(SyncUint64), 0, 2,
			byte(SyncReloc), 0, byte(SyncUint64), 0, byte(SectionType), byte(SyncUint64), 0, 0xac, 2,
			byte(SyncReloc), 0, byte(SyncUint64), 0, byte(SectionString), byte(SyncUint64), 0, 0,
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			pw := NewPkgEncoder(V5, tc.frames)
			pw.NewEncoderRaw(SectionBody).Flush()
			w := pw.NewEncoderRaw(SectionBody)
			w.Relocs = tc.relocs
			w.Data.WriteString("skip" + tc.body)
			w.Data.Next(4)
			if idx := w.Flush(); idx != 1 || w.Data.Len() != 0 {
				t.Fatalf("Flush returned %d with %d bytes left", idx, w.Data.Len())
			}
			w.Data.WriteString("overwrite")
			if got, want := pw.elems[SectionBody][1], string(tc.header)+tc.body; got != want {
				t.Fatalf("flushed bytes = %x, want %x", got, want)
			}
			defer func() {
				if recover() == nil {
					t.Fatal("second Flush succeeded")
				}
			}()
			w.Flush()
		})
	}
}

func TestEncoderFlushAllocs(t *testing.T) {
	testenv.SkipIfOptimizationOff(t)
	pw := NewPkgEncoder(V5, -1)
	body := strings.Repeat("x", 4096)
	w := pw.NewEncoderRaw(SectionBody)
	w.Data.Grow(len(body))
	allocs := testing.AllocsPerRun(100, func() {
		// Reuse only the payload storage and the package slot.
		w.encodingRelocHeader = false
		w.Data.WriteString(body)
		w.Flush()
	})
	// The relocation header and the final string.
	if allocs > 2 {
		t.Errorf("flushing one element allocated %v times, want at most 2", allocs)
	}
}

func BenchmarkEncoderFlush(b *testing.B) {
	for _, tc := range []struct {
		name   string
		size   int
		relocs int
	}{
		{"Small", 16, 0},
		{"Large", 64 << 10, 0},
		{"Relocs", 1024, 64},
	} {
		b.Run(tc.name, func(b *testing.B) {
			pw := NewPkgEncoder(V5, -1)
			body := strings.Repeat("x", tc.size)
			relocs := make([]RefTableEntry, tc.relocs)
			for i := range relocs {
				relocs[i] = RefTableEntry{SectionType, RelElemIdx(300 + i)}
			}
			b.ReportAllocs()
			for b.Loop() {
				pw.elems[SectionBody] = pw.elems[SectionBody][:0]
				w := pw.NewEncoderRaw(SectionBody)
				w.Data.WriteString(body)
				w.Relocs = relocs
				w.Flush()
			}
		})
	}
}
