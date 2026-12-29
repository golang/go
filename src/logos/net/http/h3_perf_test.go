// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package http

import (
	"encoding/hex"
	stdhttp "net/http"
	"net/url"
	"strings"
	"testing"
	"time"
)

type h3DiscardResponseStream struct{}

func (h3DiscardResponseStream) Write(p []byte) (int, error)      { return len(p), nil }
func (h3DiscardResponseStream) Flush() error                     { return nil }
func (h3DiscardResponseStream) SetReadDeadline(time.Time) error  { return nil }
func (h3DiscardResponseStream) SetWriteDeadline(time.Time) error { return nil }

func BenchmarkH3DecodeRequest12Fields(b *testing.B) {
	fields := []h3Field{
		{name: ":method", value: "GET"},
		{name: ":scheme", value: "https"},
		{name: ":authority", value: "api.example.com:8443"},
		{name: ":path", value: "/v1/projects/42/items?limit=50&cursor=abc%2Fdef"},
		{name: "accept", value: "application/json"},
		{name: "accept-encoding", value: "gzip, deflate, br"},
		{name: "accept-language", value: "en-US,en;q=0.9"},
		{name: "cache-control", value: "no-cache"},
		{name: "user-agent", value: "Mozilla/5.0 (X11; Linux x86_64) LoGOsBench/1.0"},
		{name: "sec-fetch-dest", value: "empty"},
		{name: "sec-fetch-mode", value: "cors"},
		{name: "x-request-id", value: "req-9f8e7d6c5b4a3210"},
	}
	block, err := appendH3Fields(nil, fields)
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		req, err := decodeH3Request(block, 8192)
		if err != nil || req.Host != "api.example.com:8443" {
			b.Fatalf("decodeH3Request = (%v, %v)", req, err)
		}
	}
}

func BenchmarkH3QPACKDecodeHuffmanValue(b *testing.B) {
	// RFC 7541 C.4.1 with Huffman-encoded authority plus a 200-byte Huffman value (>128B).
	shortBlock, err := hex.DecodeString("0000d1d7c1508cf1e3c2e5f23a6ba0ab90f4ff")
	if err != nil {
		b.Fatal(err)
	}
	// 125 zero bytes in wire decode to 200 '0' bytes (5-bit code 00000 for '0').
	longBlock := append([]byte{0, 0, 0x50, 0x80 | 125}, make([]byte, 125)...)
	b.Run("short", func(b *testing.B) {
		var dst [8]h3Field
		b.ReportAllocs()
		for b.Loop() {
			got, err := decodeH3Fields(dst[:0], shortBlock, 4096)
			if err != nil || len(got) != 4 {
				b.Fatalf("decode short = (%v, %v)", got, err)
			}
		}
	})
	b.Run("long200", func(b *testing.B) {
		var dst [4]h3Field
		b.ReportAllocs()
		for b.Loop() {
			got, err := decodeH3Fields(dst[:0], longBlock, 4096)
			if err != nil || len(got) != 1 || len(got[0].value) != 200 {
				b.Fatalf("decode long = (%v, %v)", got, err)
			}
		}
	})
}

func BenchmarkH3QPACKEncodeResponseFields(b *testing.B) {
	fields := []h3Field{
		{name: ":status", value: "200"},
		{name: "content-type", value: "application/json"},
		{name: "cache-control", value: "no-store"},
		{name: "content-encoding", value: "gzip"},
		{name: "x-content-type-options", value: "nosniff"},
		{name: "strict-transport-security", value: "max-age=31536000; includesubdomains"},
		{name: "vary", value: "accept-encoding"},
		{name: "date", value: "Tue, 29 Dec 2026 15:00:00 GMT"},
		{name: "x-request-id", value: "req-9f8e7d6c5b4a3210"},
	}
	var scratch [256]byte
	b.ReportAllocs()
	for b.Loop() {
		out, err := appendH3Fields(scratch[:0], fields)
		if err != nil || len(out) == 0 {
			b.Fatalf("appendH3Fields = (%d, %v)", len(out), err)
		}
	}
}

func BenchmarkH3ResponseWriteJSON(b *testing.B) {
	body := []byte(`{"ok":true,"items":[1,2,3,4]}`)
	var sink h3DiscardResponseStream
	b.ReportAllocs()
	for b.Loop() {
		w := newH3ResponseWriter(sink, stdhttp.MethodGet, 8192)
		h := w.Header()
		h.Set("Content-Type", "application/json")
		h.Set("Cache-Control", "no-store")
		h.Set("X-Content-Type-Options", "nosniff")
		w.WriteHeader(stdhttp.StatusOK)
		if _, err := w.Write(body); err != nil {
			b.Fatal(err)
		}
		if err := w.finish(); err != nil {
			b.Fatal(err)
		}
	}
}

func TestH3QPACKStaticLookupExhaustiveParity(t *testing.T) {
	for idx, entry := range h3QPACKStaticTable {
		got, err := appendH3Fields(nil, []h3Field{{name: entry[0], value: entry[1]}})
		if err != nil {
			t.Fatalf("entry %d (%q=%q): %v", idx, entry[0], entry[1], err)
		}
		decoded, err := decodeH3Fields(nil, got, 1024)
		if err != nil || len(decoded) != 1 || decoded[0].name != entry[0] || decoded[0].value != entry[1] {
			t.Fatalf("entry %d round-trip = (%+v, %v)", idx, decoded, err)
		}
		sens, err := appendH3Fields(nil, []h3Field{{name: entry[0], value: entry[1], sensitive: true}})
		if err != nil {
			t.Fatalf("sensitive entry %d: %v", idx, err)
		}
		decodedSens, err := decodeH3Fields(nil, sens, 1024)
		if err != nil || len(decodedSens) != 1 || !decodedSens[0].sensitive || decodedSens[0].name != entry[0] || decodedSens[0].value != entry[1] {
			t.Fatalf("sensitive entry %d round-trip = (%+v, %v)", idx, decodedSens, err)
		}
	}
	// Long Huffman (>256 decoded bytes) single-pass decode test.
	wire328 := append([]byte{0, 0, 0x50, 0xff, 205 - 0x7f}, make([]byte, 205)...)
	got, err := decodeH3Fields(nil, wire328, 1024)
	if err != nil || len(got) != 1 || got[0].value != strings.Repeat("0", 328) {
		t.Fatalf("328-byte Huffman decode = (len=%d, err=%v)", len(got), err)
	}
}

func TestH3CharClassAndHeaderTablesDifferential(t *testing.T) {
	for b := range 256 {
		c := byte(b)
		s := string([]byte{c})
		wantTok := c < 0x80 && (c >= '0' && c <= '9' || c >= 'A' && c <= 'Z' || c >= 'a' && c <= 'z' || strings.IndexByte("!#$%&'*+-.^_`|~", c) >= 0)
		if got := h3ValidToken(s); got != wantTok {
			t.Fatalf("byte %#x: h3ValidToken = %v, want %v", c, got, wantTok)
		}
		wantLowerTok := wantTok && !(c >= 'A' && c <= 'Z')
		if got := (h3CharClass[c]&h3CharLowerToken != 0); got != wantLowerTok {
			t.Fatalf("byte %#x: h3CharLowerToken = %v, want %v", c, got, wantLowerTok)
		}
		wantVal := c == '\t' || (c >= ' ' && c != 0x7f)
		if got := h3ValidFieldValue(s); got != wantVal {
			t.Fatalf("byte %#x: h3ValidFieldValue = %v, want %v", c, got, wantVal)
		}
	}
	for _, entry := range h3QPACKStaticTable {
		name := entry[0]
		if strings.HasPrefix(name, ":") {
			continue
		}
		if got, want := h3CanonicalHeaderKey(name), stdhttp.CanonicalHeaderKey(name); got != want {
			t.Fatalf("h3CanonicalHeaderKey(%q) = %q, want %q", name, got, want)
		}
		canon := stdhttp.CanonicalHeaderKey(name)
		if got := h3LowerASCIIHeaderName(canon); got != name {
			t.Fatalf("h3LowerASCIIHeaderName(%q) = %q, want %q", canon, got, name)
		}
	}
	for _, raw := range []string{"X-Custom-Header", "x-already-lower", "WWW-Authenticate", "ETag", "X-\u212aey", strings.Repeat("X-Long-", 12)} {
		if got, want := h3LowerASCIIHeaderName(raw), strings.ToLower(raw); got != want {
			t.Fatalf("h3LowerASCIIHeaderName(%q) = %q, want %q", raw, got, want)
		}
	}
}

func TestH3RequestTargetDifferentialAgainstParseRequestURI(t *testing.T) {
	var paths []string
	for b := 0x20; b <= 0x7f; b++ {
		c := string(byte(b))
		paths = append(paths, "/a"+c+"b", "/a?k="+c+"v", "//a"+c+"b?")
	}
	paths = append(paths,
		"/",
		"/v1/items?limit=50&cursor=abc",
		"/a?",
		"/a??",
		"/a?x=1?y=2",
		"/a!b'c(d)e*f",
		"/a?m=!*'()",
		"/items/a%2Fb?tag=%23",
		"/bad%",
		"/bad%2",
		"/bad%2G",
	)
	for _, p := range paths {
		fields := []h3Field{
			{name: ":method", value: "GET"},
			{name: ":scheme", value: "https"},
			{name: ":authority", value: "example.com"},
			{name: ":path", value: p},
		}
		block, err := appendH3Fields(nil, fields)
		if err != nil {
			t.Fatal(err)
		}
		req, err := decodeH3Request(block, 4096)
		if err != nil {
			continue
		}
		wantURL, uerr := url.ParseRequestURI(p)
		if uerr != nil {
			t.Fatalf("url.ParseRequestURI(%q) failed (%v) after decodeH3Request succeeded", p, uerr)
		}
		if *req.URL != *wantURL || req.RequestURI != p {
			t.Fatalf("path %q: got URL=%#v URI=%q, want URL=%#v", p, req.URL, req.RequestURI, wantURL)
		}
	}
}

func TestH3ResponseWriteEmitZeroAllocs(t *testing.T) {
	body := []byte(`{"ok":true}`)
	var sink h3DiscardResponseStream
	// Warm up per-second Date cache.
	_ = h3CurrentDate()
	w := newH3ResponseWriter(sink, stdhttp.MethodGet, 8192)
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")

	allocs := testing.AllocsPerRun(100, func() {
		w.status = 0
		w.finished = false
		w.err = nil
		w.remainingBody = -1
		w.pending = h3ResponseFieldSection{}
		w.WriteHeader(stdhttp.StatusOK)
		if _, err := w.Write(body); err != nil {
			t.Fatal(err)
		}
		if err := w.finish(); err != nil {
			t.Fatal(err)
		}
	})
	if allocs != 0 {
		t.Fatalf("WriteHeader+Write+finish allocated %v times, want 0", allocs)
	}
}
