// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ascii_test

import (
	"logos/ascii"
	"strings"
	"testing"
)

var (
	benchBoolSink bool
	benchIntSink  int
)

func scalarEqualFoldOracle(a, b string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := 0; i < len(a); i++ {
		if asciiLowerOracle(a[i]) != asciiLowerOracle(b[i]) {
			return false
		}
	}
	return true
}

func scalarCompareFoldOracle(a, b string) int {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	for i := 0; i < n; i++ {
		la := asciiLowerOracle(a[i])
		lb := asciiLowerOracle(b[i])
		if la < lb {
			return -1
		}
		if la > lb {
			return 1
		}
	}
	if len(a) < len(b) {
		return -1
	}
	if len(a) > len(b) {
		return 1
	}
	return 0
}

func TestEqualFoldSWARLanesExhaustive(t *testing.T) {
	neighbors := []byte{0x00, 0x20, 0x40, 0x5a, 0x60, 0x7a, 0x7f, 0x80, 0xc1, 0xe1, 0xff}
	var bufA, bufB [8]byte
	for lane := 0; lane < 8; lane++ {
		fill := neighbors[lane%len(neighbors)]
		for k := 0; k < 8; k++ {
			bufA[k] = fill
			bufB[k] = fill
		}
		for a := 0; a < 256; a++ {
			bufA[lane] = byte(a)
			for b := 0; b < 256; b++ {
				bufB[lane] = byte(b)
				sa := string(bufA[:])
				sb := string(bufB[:])
				la := asciiLowerOracle(byte(a))
				lb := asciiLowerOracle(byte(b))
				wantEq := la == lb
				if got := ascii.EqualFold(sa, sb); got != wantEq {
					t.Fatalf("EqualFold lane %d (%#02x, %#02x) = %v, want %v", lane, a, b, got, wantEq)
				}
				if got := ascii.HasPrefixFold(sa+"tail", sb); got != wantEq {
					t.Fatalf("HasPrefixFold lane %d (%#02x, %#02x) = %v, want %v", lane, a, b, got, wantEq)
				}
				wantCmp := 0
				if la < lb {
					wantCmp = -1
				} else if la > lb {
					wantCmp = 1
				}
				if got := ascii.CompareFold(sa, sb); got != wantCmp {
					t.Fatalf("CompareFold lane %d (%#02x, %#02x) = %d, want %d", lane, a, b, got, wantCmp)
				}
			}
		}
	}
}

func TestSWARLengthsAndMismatchOffsets(t *testing.T) {
	const baseA = "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789-_@\x80\xe1\xffEnd"
	const baseB = "aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789-_@\x80\xe1\xffend"
	for n := 0; n <= len(baseA); n++ {
		a := baseA[:n]
		b := baseB[:n]
		if !ascii.EqualFold(a, b) {
			t.Fatalf("EqualFold len %d = false, want true", n)
		}
		if !ascii.HasPrefixFold(baseA, b) {
			t.Fatalf("HasPrefixFold len %d = false, want true", n)
		}
		if got := ascii.CompareFold(a, b); got != 0 {
			t.Fatalf("CompareFold len %d = %d, want 0", n, got)
		}
		for pos := 0; pos < n; pos++ {
			for _, bad := range []byte{b[pos] ^ 0x01, b[pos] ^ 0x20, 0x00, 0x7f, 0x80, 0xff} {
				mut := []byte(b)
				mut[pos] = bad
				mb := string(mut)
				wantEq := scalarEqualFoldOracle(a, mb)
				if got := ascii.EqualFold(a, mb); got != wantEq {
					t.Fatalf("EqualFold len=%d pos=%d bad=%#02x got %v, want %v", n, pos, bad, got, wantEq)
				}
				if got := ascii.HasPrefixFold(baseA, mb); got != wantEq {
					t.Fatalf("HasPrefixFold len=%d pos=%d bad=%#02x got %v, want %v", n, pos, bad, got, wantEq)
				}
				wantCmp := scalarCompareFoldOracle(a, mb)
				if got := ascii.CompareFold(a, mb); got != wantCmp {
					t.Fatalf("CompareFold len=%d pos=%d bad=%#02x got %d, want %d", n, pos, bad, got, wantCmp)
				}
			}
		}
	}
}

func TestAllocsSWARLong(t *testing.T) {
	a := strings.Repeat("Content-Type: Application/Json; ", 3) + "Tail!"
	b := strings.Repeat("content-type: application/json; ", 3) + "tail!"
	if n := testing.AllocsPerRun(100, func() {
		benchBoolSink = ascii.EqualFold(a, b)
		benchBoolSink = ascii.HasPrefixFold(a, b[:27])
		benchIntSink = ascii.CompareFold(a, b)
	}); n != 0 {
		t.Fatalf("SWAR fold functions allocated %v times, want 0", n)
	}
}

func BenchmarkEqualFoldShort8(b *testing.B) {
	s1, s2 := "Content-", "content-"
	b.SetBytes(int64(len(s1)))
	for b.Loop() {
		benchBoolSink = ascii.EqualFold(s1, s2)
	}
}

func BenchmarkEqualFoldHeader24(b *testing.B) {
	s1 := "Access-Control-Allow-Ori"
	s2 := "access-control-allow-ori"
	b.SetBytes(int64(len(s1)))
	for b.Loop() {
		benchBoolSink = ascii.EqualFold(s1, s2)
	}
}

func BenchmarkEqualFoldLong128(b *testing.B) {
	s1 := "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Application/Octet-Stream!!"
	s2 := "mozilla/5.0 (x11; linux x86_64) applewebkit/537.36 (khtml, like gecko) chrome/131.0.0.0 safari/537.36 application/octet-stream!!"
	b.SetBytes(int64(len(s1)))
	for b.Loop() {
		benchBoolSink = ascii.EqualFold(s1, s2)
	}
}

func BenchmarkHasPrefixFold32(b *testing.B) {
	s := "Application/Vnd.Api+Json; charset=utf-8"
	p := "application/vnd.api+json; charse"
	b.SetBytes(int64(len(p)))
	for b.Loop() {
		benchBoolSink = ascii.HasPrefixFold(s, p)
	}
}

func BenchmarkCompareFold64(b *testing.B) {
	s1 := "x-amz-server-side-encryption-customer-algorithm-aes256-header-a!"
	s2 := "X-Amz-Server-Side-Encryption-Customer-Algorithm-AES256-Header-B!"
	b.SetBytes(int64(len(s1)))
	for b.Loop() {
		benchIntSink = ascii.CompareFold(s1, s2)
	}
}
