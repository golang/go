// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package base64_test

import (
	"bytes"
	"errors"
	"strings"
	"testing"

	b64 "logos/encoding/base64"
)

func scalarDecodeOracle(e b64.Encoding, urlMode, rawMode bool, dst, src []byte) (int, error) {
	val := func(c byte) (byte, bool) {
		switch {
		case c >= 'A' && c <= 'Z':
			return c - 'A', true
		case c >= 'a' && c <= 'z':
			return c - 'a' + 26, true
		case c >= '0' && c <= '9':
			return c - '0' + 52, true
		case c == '+' && !urlMode:
			return 62, true
		case c == '/' && !urlMode:
			return 63, true
		case c == '-' && urlMode:
			return 62, true
		case c == '_' && urlMode:
			return 63, true
		}
		return 0, false
	}
	n, i := 0, 0
	for {
		var v [4]byte
		sig, pads, padAt := 0, 0, -1
		var gerr error
		for sig+pads < 4 && i < len(src) {
			c := src[i]
			if c == '\r' || c == '\n' {
				i++
				continue
			}
			if c == '=' {
				if rawMode || sig < 2 {
					gerr = b64.CorruptInputError(i)
					break
				}
				if padAt < 0 {
					padAt = i
				}
				pads++
				i++
				continue
			}
			d, ok := val(c)
			if !ok || pads > 0 {
				gerr = b64.CorruptInputError(i)
				break
			}
			v[sig] = d
			sig++
			i++
		}
		if gerr != nil {
			return n, gerr
		}
		if sig+pads == 0 {
			return n, nil
		}
		if sig+pads < 4 {
			if !rawMode {
				return n, b64.CorruptInputError(len(src))
			}
			switch sig {
			case 2:
				if v[1]&0x0f != 0 {
					return n, b64.CorruptInputError(len(src))
				}
				dst[n] = v[0]<<2 | v[1]>>4
				return n + 1, nil
			case 3:
				if v[2]&0x03 != 0 {
					return n, b64.CorruptInputError(len(src))
				}
				dst[n] = v[0]<<2 | v[1]>>4
				dst[n+1] = v[1]<<4 | v[2]>>2
				return n + 2, nil
			default:
				return n, b64.CorruptInputError(len(src))
			}
		}
		switch pads {
		case 0:
			dst[n] = v[0]<<2 | v[1]>>4
			dst[n+1] = v[1]<<4 | v[2]>>2
			dst[n+2] = v[2]<<6 | v[3]
			n += 3
		case 1:
			if sig != 3 || v[2]&0x03 != 0 {
				return n, b64.CorruptInputError(padAt)
			}
			dst[n] = v[0]<<2 | v[1]>>4
			dst[n+1] = v[1]<<4 | v[2]>>2
			n += 2
			for i < len(src) {
				if src[i] != '\r' && src[i] != '\n' {
					return n, b64.CorruptInputError(i)
				}
				i++
			}
			return n, nil
		case 2:
			if sig != 2 || v[1]&0x0f != 0 {
				return n, b64.CorruptInputError(padAt)
			}
			dst[n] = v[0]<<2 | v[1]>>4
			n++
			for i < len(src) {
				if src[i] != '\r' && src[i] != '\n' {
					return n, b64.CorruptInputError(i)
				}
				i++
			}
			return n, nil
		default:
			return n, b64.CorruptInputError(padAt)
		}
	}
}

func TestFastPathBoundaryAndCorruptionOffsets(t *testing.T) {
	injections := []byte{0x00, '\t', ' ', '.', '=', '+', '/', '-', '_', '\r', '\n', 0x80, 0xff}
	for _, c := range codecPairs() {
		urlMode := c.name == "url" || c.name == "rawurl"
		rawMode := c.name == "rawstd" || c.name == "rawurl"
		for n := 0; n <= 72; n++ {
			src := patternBytes(n)
			enc := c.mine.EncodeToString(src)
			if want := c.std.EncodeToString(src); enc != want {
				t.Fatalf("%s EncodeToString len=%d got %q, want %q", c.name, n, enc, want)
			}
			gotStr, errStr := c.mine.DecodeString(enc)
			if errStr != nil || !bytes.Equal(gotStr, src) {
				t.Fatalf("%s DecodeString len=%d got %v, err=%v", c.name, n, gotStr, errStr)
			}
			for pos := 0; pos < len(enc); pos++ {
				for _, inj := range injections {
					mut := []byte(enc)
					mut[pos] = inj
					ms := string(mut)
					wantStd, werr := c.std.Strict().DecodeString(ms)
					odst := make([]byte, c.mine.DecodedLen(len(mut)))
					wantN, oerr := scalarDecodeOracle(c.mine, urlMode, rawMode, odst, mut)
					dst := make([]byte, c.mine.DecodedLen(len(mut)))
					gotN, err := c.mine.Decode(dst, mut)
					gotS, errS := c.mine.DecodeString(ms)
					if (err != nil) != (werr != nil) || (errS != nil) != (werr != nil) || (err != nil) != (oerr != nil) {
						t.Fatalf("%s len=%d pos=%d inj=%#02x: mine=%v str=%v oracle=%v std=%v", c.name, n, pos, inj, err, errS, oerr, werr)
					}
					if gotN != wantN || len(gotS) != wantN || !bytes.Equal(dst[:gotN], odst[:wantN]) || !bytes.Equal(gotS, odst[:wantN]) {
						t.Fatalf("%s len=%d pos=%d inj=%#02x prefix mismatch gotN=%d wantN=%d", c.name, n, pos, inj, gotN, wantN)
					}
					if werr == nil {
						if !bytes.Equal(dst[:gotN], wantStd) {
							t.Fatalf("%s len=%d pos=%d inj=%#02x stdlib bytes mismatch", c.name, n, pos, inj)
						}
						continue
					}
					var wantOff, gotOff, gotOffS b64.CorruptInputError
					if !errors.As(oerr, &wantOff) || !errors.As(err, &gotOff) || !errors.As(errS, &gotOffS) {
						t.Fatalf("%s len=%d pos=%d inj=%#02x bad error types", c.name, n, pos, inj)
					}
					if gotOff != wantOff || gotOffS != wantOff {
						t.Fatalf("%s len=%d pos=%d inj=%#02x offset Decode=%d DecodeString=%d, want %d",
							c.name, n, pos, inj, gotOff, gotOffS, wantOff)
					}
				}
			}
		}
	}
}

func TestMIMEWrappedFastPathRecovery(t *testing.T) {
	src := patternBytes(300)
	raw := b64.Std.EncodeToString(src)
	var wrapped strings.Builder
	for i := 0; i < len(raw); i += 76 {
		end := min(i+76, len(raw))
		wrapped.WriteString(raw[i:end])
		wrapped.WriteString("\r\n")
	}
	s := wrapped.String()
	got, err := b64.Std.DecodeString(s)
	if err != nil || !bytes.Equal(got, src) {
		t.Fatalf("MIME wrapped DecodeString = len %d, err %v", len(got), err)
	}
}

func TestShortDestinationPanicsAcrossFastLoops(t *testing.T) {
	for _, srcLen := range []int{3, 6, 12, 15, 24, 27} {
		src := patternBytes(srcLen)
		enc := []byte(b64.Std.EncodeToString(src))
		for short := 0; short < srcLen; short++ {
			func() {
				defer func() {
					if recover() == nil {
						t.Fatalf("Decode srcLen=%d dstLen=%d did not panic", srcLen, short)
					}
				}()
				dst := make([]byte, short)
				_, _ = b64.Std.Decode(dst, enc)
			}()
		}
	}
}

func TestDecodeStringSingleAllocLarge(t *testing.T) {
	enc := b64.Std.EncodeToString(patternBytes(2048))
	allocs := testing.AllocsPerRun(100, func() {
		out, err := b64.Std.DecodeString(enc)
		if err != nil || len(out) != 2048 {
			t.Fatalf("DecodeString = %d, %v", len(out), err)
		}
		sinkOut = out
	})
	if allocs != 1 {
		t.Fatalf("DecodeString(2048B) allocated %v times, want 1", allocs)
	}
}

func BenchmarkEncode64(b *testing.B) {
	src := patternBytes(64)
	dst := make([]byte, b64.Std.EncodedLen(len(src)))
	b.SetBytes(int64(len(src)))
	for b.Loop() {
		sinkOut = b64.Std.Encode(dst, src)
	}
}

func BenchmarkEncode1024(b *testing.B) {
	src := patternBytes(1024)
	dst := make([]byte, b64.Std.EncodedLen(len(src)))
	b.SetBytes(int64(len(src)))
	for b.Loop() {
		sinkOut = b64.Std.Encode(dst, src)
	}
}

func BenchmarkDecode64(b *testing.B) {
	src := patternBytes(64)
	enc := []byte(b64.Std.EncodeToString(src))
	dst := make([]byte, b64.Std.DecodedLen(len(enc)))
	b.SetBytes(int64(len(src)))
	for b.Loop() {
		sinkN, sinkErr = b64.Std.Decode(dst, enc)
	}
}

func BenchmarkDecode1024(b *testing.B) {
	src := patternBytes(1024)
	enc := []byte(b64.Std.EncodeToString(src))
	dst := make([]byte, b64.Std.DecodedLen(len(enc)))
	b.SetBytes(int64(len(src)))
	for b.Loop() {
		sinkN, sinkErr = b64.Std.Decode(dst, enc)
	}
}

func BenchmarkDecodeString2048(b *testing.B) {
	src := patternBytes(2048)
	enc := b64.Std.EncodeToString(src)
	b.SetBytes(int64(len(src)))
	for b.Loop() {
		sinkOut, sinkErr = b64.Std.DecodeString(enc)
	}
}
