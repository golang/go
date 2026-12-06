// Copyright 2016 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package profile

import (
	"slices"
	"testing"
)

func TestPackedEncoding(t *testing.T) {

	type testcase struct {
		uint64s []uint64
		int64s  []int64
		encoded []byte
	}
	for i, tc := range []testcase{
		{
			[]uint64{0, 1, 10, 100, 1000, 10000},
			[]int64{1000, 0, 1000},
			[]byte{10, 8, 0, 1, 10, 100, 232, 7, 144, 78, 18, 5, 232, 7, 0, 232, 7},
		},
		{
			[]uint64{10000},
			nil,
			[]byte{8, 144, 78},
		},
		{
			nil,
			[]int64{-10000},
			[]byte{16, 240, 177, 255, 255, 255, 255, 255, 255, 255, 1},
		},
	} {
		source := &packedInts{tc.uint64s, tc.int64s}
		if got, want := marshal(source), tc.encoded; !slices.Equal(got, want) {
			t.Errorf("failed encode %d, got %v, want %v", i, got, want)
		}

		dest := new(packedInts)
		if err := unmarshal(tc.encoded, dest); err != nil {
			t.Errorf("failed decode %d: %v", i, err)
			continue
		}
		if got, want := dest.uint64s, tc.uint64s; !slices.Equal(got, want) {
			t.Errorf("failed decode uint64s %d, got %v, want %v", i, got, want)
		}
		if got, want := dest.int64s, tc.int64s; !slices.Equal(got, want) {
			t.Errorf("failed decode int64s %d, got %v, want %v", i, got, want)
		}
	}
}

type packedInts struct {
	uint64s []uint64
	int64s  []int64
}

func (u *packedInts) decoder() []decoder {
	return []decoder{
		nil,
		func(b *buffer, m message) error { return decodeUint64s(b, &m.(*packedInts).uint64s) },
		func(b *buffer, m message) error { return decodeInt64s(b, &m.(*packedInts).int64s) },
	}
}

func (u *packedInts) encode(b *buffer) {
	encodeUint64s(b, 1, u.uint64s)
	encodeInt64s(b, 2, u.int64s)
}

func TestDecodeLargeFieldNumber(t *testing.T) {
	// Unknown field numbers that exceed 32-bit signed int must be skipped
	// without panicking (negative int conversion) or aliasing smaller fields.
	// This specifically exercises 32-bit int truncation bugs on 32-bit
	// platforms (such as 386 and arm).
	for _, tc := range []struct {
		name     string
		fieldNum uint64
		wireType uint64
		payload  []byte
	}{
		{
			name:     "sign_bit_set",
			fieldNum: uint64(1) << 31,
			wireType: 0,
			payload:  []byte{0},
		},
		{
			name:     "aliases_field_1_if_truncated",
			fieldNum: (uint64(1) << 32) + 1,
			wireType: 2,
			payload:  []byte{1, 42},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var b buffer
			encodeVarint(&b, tc.fieldNum<<3|tc.wireType)
			b.data = append(b.data, tc.payload...)

			dest := new(packedInts)
			if err := unmarshal(b.data, dest); err != nil {
				t.Fatalf("unmarshal(%s) error = %v", tc.name, err)
			}
			if len(dest.uint64s) != 0 || len(dest.int64s) != 0 {
				t.Fatalf("unmarshal(%s) aliased known field: got uint64s=%v int64s=%v", tc.name, dest.uint64s, dest.int64s)
			}
		})
	}
}
