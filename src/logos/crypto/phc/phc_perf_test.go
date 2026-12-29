// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package phc_test

import (
	"bytes"
	"encoding/base64"
	"errors"
	"testing"

	"logos/crypto/phc"
)

const (
	benchArgon2id = "$argon2id$v=19$m=65536,t=2,p=1$gZiV/M1gPc22ElAH/Jh1Hw$CWOrkoo7oJBQ/iyh7uJ0LO2aLEfrHwTWllSAxT0zRno"
	benchScrypt   = "$scrypt$v=1$ln=15,r=8,p=1$c2FsdHNhbHQ$dGVzdHBhc3M"
)

func referenceParseBinary(field string) ([]byte, string) {
	if len(field) == 0 {
		return nil, "must not be empty"
	}
	raw, err := base64.RawStdEncoding.DecodeString(field)
	if err != nil {
		return nil, "bad base64"
	}
	if base64.RawStdEncoding.EncodeToString(raw) != field {
		return nil, "non-canonical base64"
	}
	return raw, ""
}

func TestParseBinaryDifferentialAgainstStdBase64(t *testing.T) {
	var candidates []string
	for b := range 256 {
		if b == '$' || b == '=' {
			continue
		}
		candidates = append(candidates, string(byte(b)))
	}
	alphabet := []byte{'A', 'B', 'C', 'Q', 'g', 'w', '0', '9', '+', '/', '\r', '\n', '-', '_', ' ', 0x00, 0x80, 0xff}
	for _, a := range alphabet {
		for _, b := range alphabet {
			candidates = append(candidates, string([]byte{a, b}))
			for _, c := range []byte{'A', 'B', '\n', '!'} {
				candidates = append(candidates, string([]byte{a, b, c}))
				for _, d := range []byte{'A', '\r', '\n', '?'} {
					candidates = append(candidates, string([]byte{a, b, c, d}))
				}
			}
		}
	}
	base := "X1NhbHQAAAAAAAAAAAAAAA"
	for pos := 0; pos <= len(base); pos++ {
		candidates = append(candidates, base[:pos]+"\n"+base[pos:])
		candidates = append(candidates, base[:pos]+"\r\n"+base[pos:])
		candidates = append(candidates, base[:pos]+"!"+base[pos:])
	}

	for _, field := range candidates {
		wantRaw, wantReason := referenceParseBinary(field)
		h, err := phc.Parse("$scrypt$v=1$" + field)
		if wantReason == "" {
			if err != nil {
				t.Fatalf("Parse(field=%q) unexpected error %v, want raw %x", field, err, wantRaw)
			}
			if !bytes.Equal(h.Salt, wantRaw) {
				t.Fatalf("Parse(field=%q) salt = %x, want %x", field, h.Salt, wantRaw)
			}
			if got := h.String(); got != "$scrypt$v=1$"+field {
				t.Fatalf("String(Parse(field=%q)) = %q", field, got)
			}
			continue
		}
		if err == nil {
			t.Fatalf("Parse(field=%q) = %+v, want error %q", field, h, wantReason)
		}
		perr, ok := errors.AsType[*phc.Error](err)
		if !ok {
			t.Fatalf("Parse(field=%q) error %T is not *phc.Error", field, err)
		}
		if perr.Field != "salt" || perr.Offset != len("$scrypt$v=1$") || perr.Reason != wantReason {
			t.Fatalf("Parse(field=%q) error = %+v, want Field=salt Offset=%d Reason=%q", field, perr, len("$scrypt$v=1$"), wantReason)
		}
	}
}

func TestParseDecimalBoundaries(t *testing.T) {
	good := []struct {
		in   string
		want uint64
	}{
		{"0", 0},
		{"1", 1},
		{"9", 9},
		{"10", 10},
		{"65536", 65536},
		{"18446744073709551614", 18446744073709551614},
		{"18446744073709551615", 18446744073709551615},
	}
	for _, tc := range good {
		h, err := phc.Parse("$argon2id$v=" + tc.in)
		if err != nil {
			t.Fatalf("Parse(v=%q) = %v", tc.in, err)
		}
		if !h.HasVersion || h.Version != tc.want {
			t.Fatalf("Parse(v=%q) version = %d, want %d", tc.in, h.Version, tc.want)
		}
	}
	bad := []string{
		"",
		"00",
		"01",
		"18446744073709551616",
		"18446744073709551619",
		"18446744073709551620",
		"99999999999999999999",
		"184467440737095516150",
		"12a",
		"/1",
		":1",
	}
	for _, in := range bad {
		if _, err := phc.Parse("$argon2id$v=" + in); err == nil {
			t.Fatalf("Parse(v=%q) succeeded, want error", in)
		}
	}
}

func TestFormatMultiChunkBase64Boundaries(t *testing.T) {
	for n := 1; n <= 130; n++ {
		raw := make([]byte, n)
		for i := range raw {
			raw[i] = byte(i*37 + n)
		}
		enc := base64.RawStdEncoding.EncodeToString(raw)
		in := "$argon2id$v=19$m=65536,t=2,p=1$" + enc + "$" + enc
		h, err := phc.Parse(in)
		if err != nil {
			t.Fatalf("n=%d: Parse failed: %v", n, err)
		}
		if !bytes.Equal(h.Salt, raw) || !bytes.Equal(h.Hash, raw) {
			t.Fatalf("n=%d: decoded bytes mismatch", n)
		}
		if got := h.String(); got != in {
			t.Fatalf("n=%d: String() = %q, want %q", n, got, in)
		}
	}
}

func BenchmarkParseArgon2id(b *testing.B) {
	b.ReportAllocs()
	for b.Loop() {
		h, err := phc.Parse(benchArgon2id)
		if err != nil || len(h.Hash) != 32 {
			b.Fatalf("Parse failed: %v", err)
		}
	}
}

func BenchmarkParseScrypt(b *testing.B) {
	b.ReportAllocs()
	for b.Loop() {
		h, err := phc.Parse(benchScrypt)
		if err != nil || len(h.Hash) != 8 {
			b.Fatalf("Parse failed: %v", err)
		}
	}
}

func BenchmarkFormatArgon2id(b *testing.B) {
	h, err := phc.Parse(benchArgon2id)
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		s := h.String()
		if len(s) != len(benchArgon2id) {
			b.Fatalf("len = %d", len(s))
		}
	}
}

func BenchmarkUint(b *testing.B) {
	h, err := phc.Parse(benchArgon2id)
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		m, err := h.Uint("m")
		if err != nil || m != 65536 {
			b.Fatalf("Uint(m) = %d, %v", m, err)
		}
		tVal, err := h.Uint("t")
		if err != nil || tVal != 2 {
			b.Fatalf("Uint(t) = %d, %v", tVal, err)
		}
		p, err := h.Uint("p")
		if err != nil || p != 1 {
			b.Fatalf("Uint(p) = %d, %v", p, err)
		}
	}
}
