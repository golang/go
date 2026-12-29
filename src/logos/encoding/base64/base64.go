// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Package base64 provides base64 codecs as values with exact sizing.
//
// An Encoding is a codec value holding an alphabet and a padding rule.
// Std uses the padded standard alphabet of RFC 4648 section 4. URL uses
// the padded URL-safe alphabet of section 5. RawStd uses the unpadded
// standard alphabet of section 3.2. RawURL uses the unpadded URL-safe
// alphabet of sections 5 and 3.2. The zero value is Std.
//
// Encode writes into a caller buffer sized by EncodedLen and Decode
// writes into a caller buffer sized by DecodedLen. Both success paths
// allocate nothing. Decode is always strict under RFC 4648 section 3.5:
// non-alphabet bytes, misplaced or missing padding, short quanta,
// non-zero trailing pad bits and bytes after padding are errors.
// Carriage return and line feed are ignored.
//
// The codec shape follows the Codecs type of Zig lib/std/base64.zig at
// revision c7826aa7a0 with padding as a codec property. Behavior matches
// RFC 4648 section 10 and encoding/base64 in strict mode.
package base64

import "strconv"

const (
	stdAlphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
	urlAlphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
)

var stdDecodeMap = [256]uint8{
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x3e, 0xff, 0xff, 0xff, 0x3f,
	0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x3b, 0x3c, 0x3d, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e,
	0x0f, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28,
	0x29, 0x2a, 0x2b, 0x2c, 0x2d, 0x2e, 0x2f, 0x30, 0x31, 0x32, 0x33, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
}

var urlDecodeMap = [256]uint8{
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x3e, 0xff, 0xff,
	0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x3b, 0x3c, 0x3d, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e,
	0x0f, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0xff, 0xff, 0xff, 0xff, 0x3f,
	0xff, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28,
	0x29, 0x2a, 0x2b, 0x2c, 0x2d, 0x2e, 0x2f, 0x30, 0x31, 0x32, 0x33, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
}

// CorruptInputError reports the raw input offset of the first illegal byte.
type CorruptInputError int64

// Error reports the failure offset with the package prefix.
func (e CorruptInputError) Error() string {
	return "base64: illegal base64 data at input byte " + strconv.FormatInt(int64(e), 10)
}

// Encoding is a base64 codec value: an alphabet plus a padding rule.
// The zero value is the padded standard codec Std.
// Encoding values hold no mutable state and are safe for concurrent use.
type Encoding struct {
	url bool
	raw bool
}

// Std is the padded standard codec of RFC 4648 section 4.
var Std = Encoding{}

// URL is the padded URL-safe codec of RFC 4648 section 5.
var URL = Encoding{url: true}

// RawStd is the unpadded standard codec of RFC 4648 section 3.2.
var RawStd = Encoding{raw: true}

// RawURL is the unpadded URL-safe codec of RFC 4648 sections 5 and 3.2.
var RawURL = Encoding{url: true, raw: true}

// EncodedLen reports the exact encoded length of n source bytes.
func (e Encoding) EncodedLen(n int) int {
	if e.raw {
		return n/3*4 + (n%3*8+5)/6
	}
	return (n + 2) / 3 * 4
}

// DecodedLen reports the maximum decoded length of n encoded bytes.
// The actual length is smaller when padded input carries padding.
func (e Encoding) DecodedLen(n int) int {
	if e.raw {
		return n/4*3 + n%4*6/8
	}
	return n / 4 * 3
}

// Encode writes the encoding of src into dst and returns the used prefix.
// Encode panics when dst is shorter than EncodedLen(len(src)).
func (e Encoding) Encode(dst, src []byte) []byte {
	out := e.EncodedLen(len(src))
	if len(dst) < out {
		panic("base64: short destination buffer")
	}
	enc := stdAlphabet
	if e.url {
		enc = urlAlphabet
	}
	_ = enc[63]
	i := 0
	j := 0
	for len(src)-i >= 12 {
		s := src[i : i+12]
		d := dst[j : j+16]
		w0 := uint32(s[0])<<16 | uint32(s[1])<<8 | uint32(s[2])
		w1 := uint32(s[3])<<16 | uint32(s[4])<<8 | uint32(s[5])
		w2 := uint32(s[6])<<16 | uint32(s[7])<<8 | uint32(s[8])
		w3 := uint32(s[9])<<16 | uint32(s[10])<<8 | uint32(s[11])
		d[0] = enc[(w0>>18)&0x3f]
		d[1] = enc[(w0>>12)&0x3f]
		d[2] = enc[(w0>>6)&0x3f]
		d[3] = enc[w0&0x3f]
		d[4] = enc[(w1>>18)&0x3f]
		d[5] = enc[(w1>>12)&0x3f]
		d[6] = enc[(w1>>6)&0x3f]
		d[7] = enc[w1&0x3f]
		d[8] = enc[(w2>>18)&0x3f]
		d[9] = enc[(w2>>12)&0x3f]
		d[10] = enc[(w2>>6)&0x3f]
		d[11] = enc[w2&0x3f]
		d[12] = enc[(w3>>18)&0x3f]
		d[13] = enc[(w3>>12)&0x3f]
		d[14] = enc[(w3>>6)&0x3f]
		d[15] = enc[w3&0x3f]
		i += 12
		j += 16
	}
	for len(src)-i >= 3 {
		s := src[i : i+3]
		d := dst[j : j+4]
		w := uint32(s[0])<<16 | uint32(s[1])<<8 | uint32(s[2])
		d[0] = enc[(w>>18)&0x3f]
		d[1] = enc[(w>>12)&0x3f]
		d[2] = enc[(w>>6)&0x3f]
		d[3] = enc[w&0x3f]
		i += 3
		j += 4
	}
	switch len(src) - i {
	case 1:
		v := src[i]
		dst[j] = enc[(v>>2)&0x3f]
		dst[j+1] = enc[(v&0x03)<<4]
		if !e.raw {
			dst[j+2] = '='
			dst[j+3] = '='
		}
	case 2:
		v0, v1 := src[i], src[i+1]
		dst[j] = enc[(v0>>2)&0x3f]
		dst[j+1] = enc[((v0&0x03)<<4)|(v1>>4)]
		dst[j+2] = enc[(v1&0x0f)<<2]
		if !e.raw {
			dst[j+3] = '='
		}
	}
	return dst[:out]
}

// Decode decodes src into dst and reports the bytes written.
// Decode rejects non-alphabet bytes, misplaced or missing padding, short
// quanta, non-zero trailing pad bits and bytes after padding. Carriage
// return and line feed are ignored. Decode panics when dst is too short;
// size dst with DecodedLen.
func (e Encoding) Decode(dst, src []byte) (int, error) {
	return decode(e, dst, src)
}

// EncodeToString returns the encoding of src. It allocates for the output.
func (e Encoding) EncodeToString(src []byte) string {
	dst := make([]byte, e.EncodedLen(len(src)))
	return string(e.Encode(dst, src))
}

// DecodeString decodes s and returns the decoded bytes. It allocates for
// the output. It rejects the same inputs Decode rejects.
func (e Encoding) DecodeString(s string) ([]byte, error) {
	dst := make([]byte, e.DecodedLen(len(s)))
	n, err := decode(e, dst, s)
	return dst[:n], err
}

func (e Encoding) decodeTable() *[256]uint8 {
	if e.url {
		return &urlDecodeMap
	}
	return &stdDecodeMap
}

func decode[S ~string | ~[]byte](e Encoding, dst []byte, src S) (int, error) {
	dec := e.decodeTable()
	n := 0
	i := 0
	for {
		for len(src)-i >= 16 && len(dst)-n >= 12 {
			s := src[i : i+16]
			d0, d1, d2, d3 := dec[s[0]], dec[s[1]], dec[s[2]], dec[s[3]]
			d4, d5, d6, d7 := dec[s[4]], dec[s[5]], dec[s[6]], dec[s[7]]
			d8, d9, d10, d11 := dec[s[8]], dec[s[9]], dec[s[10]], dec[s[11]]
			d12, d13, d14, d15 := dec[s[12]], dec[s[13]], dec[s[14]], dec[s[15]]
			if (d0|d1|d2|d3|d4|d5|d6|d7|d8|d9|d10|d11|d12|d13|d14|d15)&0xc0 != 0 {
				break
			}
			out := dst[n : n+12]
			w0 := uint32(d0)<<18 | uint32(d1)<<12 | uint32(d2)<<6 | uint32(d3)
			w1 := uint32(d4)<<18 | uint32(d5)<<12 | uint32(d6)<<6 | uint32(d7)
			w2 := uint32(d8)<<18 | uint32(d9)<<12 | uint32(d10)<<6 | uint32(d11)
			w3 := uint32(d12)<<18 | uint32(d13)<<12 | uint32(d14)<<6 | uint32(d15)
			out[0], out[1], out[2] = byte(w0>>16), byte(w0>>8), byte(w0)
			out[3], out[4], out[5] = byte(w1>>16), byte(w1>>8), byte(w1)
			out[6], out[7], out[8] = byte(w2>>16), byte(w2>>8), byte(w2)
			out[9], out[10], out[11] = byte(w3>>16), byte(w3>>8), byte(w3)
			i += 16
			n += 12
		}
		for len(src)-i >= 4 && len(dst)-n >= 3 {
			s := src[i : i+4]
			d0, d1, d2, d3 := dec[s[0]], dec[s[1]], dec[s[2]], dec[s[3]]
			if (d0|d1|d2|d3)&0xc0 != 0 {
				break
			}
			out := dst[n : n+3]
			w := uint32(d0)<<18 | uint32(d1)<<12 | uint32(d2)<<6 | uint32(d3)
			out[0], out[1], out[2] = byte(w>>16), byte(w>>8), byte(w)
			i += 4
			n += 3
		}
		if i == len(src) {
			return n, nil
		}
		v, sig, pads, padAt, next, err := gather(e, dec, src, i)
		if err != nil {
			return n, err
		}
		if sig+pads == 0 {
			return n, nil
		}
		if sig+pads < 4 {
			return e.finishShort(dst, n, len(src), v, sig)
		}
		done, m, err := e.writeQuantum(dst, n, v, sig, pads, padAt)
		n = m
		if err != nil {
			return n, err
		}
		if done {
			return checkTail(n, src, next)
		}
		i = next
	}
}

func gather[S ~string | ~[]byte](e Encoding, dec *[256]uint8, src S, i int) ([4]byte, int, int, int, int, error) {
	var v [4]byte
	sig := 0
	pads := 0
	padAt := -1
	for sig+pads < 4 && i < len(src) {
		c := src[i]
		if c == '\r' || c == '\n' {
			i++
			continue
		}
		if c == '=' {
			if e.raw || sig < 2 {
				return v, 0, 0, 0, 0, CorruptInputError(i)
			}
			if padAt < 0 {
				padAt = i
			}
			pads++
			i++
			continue
		}
		d := dec[c]
		if d == 0xff || pads > 0 {
			return v, 0, 0, 0, 0, CorruptInputError(i)
		}
		v[sig] = d
		sig++
		i++
	}
	return v, sig, pads, padAt, i, nil
}

func (e Encoding) writeQuantum(dst []byte, n int, v [4]byte, sig, pads, padAt int) (bool, int, error) {
	switch pads {
	case 0:
		if len(dst)-n < 3 {
			panic("base64: short destination buffer")
		}
		dst[n] = v[0]<<2 | v[1]>>4
		dst[n+1] = v[1]<<4 | v[2]>>2
		dst[n+2] = v[2]<<6 | v[3]
		return false, n + 3, nil
	case 1:
		if sig != 3 || v[2]&0x03 != 0 {
			return true, n, CorruptInputError(padAt)
		}
		if len(dst)-n < 2 {
			panic("base64: short destination buffer")
		}
		dst[n] = v[0]<<2 | v[1]>>4
		dst[n+1] = v[1]<<4 | v[2]>>2
		return true, n + 2, nil
	case 2:
		if sig != 2 || v[1]&0x0f != 0 {
			return true, n, CorruptInputError(padAt)
		}
		if len(dst)-n < 1 {
			panic("base64: short destination buffer")
		}
		dst[n] = v[0]<<2 | v[1]>>4
		return true, n + 1, nil
	default:
		return true, n, CorruptInputError(padAt)
	}
}

func (e Encoding) finishShort(dst []byte, n, srcLen int, v [4]byte, sig int) (int, error) {
	if !e.raw {
		return n, CorruptInputError(srcLen)
	}
	switch sig {
	case 2:
		if v[1]&0x0f != 0 {
			return n, CorruptInputError(srcLen)
		}
		if len(dst)-n < 1 {
			panic("base64: short destination buffer")
		}
		dst[n] = v[0]<<2 | v[1]>>4
		return n + 1, nil
	case 3:
		if v[2]&0x03 != 0 {
			return n, CorruptInputError(srcLen)
		}
		if len(dst)-n < 2 {
			panic("base64: short destination buffer")
		}
		dst[n] = v[0]<<2 | v[1]>>4
		dst[n+1] = v[1]<<4 | v[2]>>2
		return n + 2, nil
	default:
		return n, CorruptInputError(srcLen)
	}
}

func checkTail[S ~string | ~[]byte](n int, src S, i int) (int, error) {
	for i < len(src) {
		if src[i] != '\r' && src[i] != '\n' {
			return n, CorruptInputError(i)
		}
		i++
	}
	return n, nil
}
