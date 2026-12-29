// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package uri_test

import (
	"fmt"
	"logos/net/uri"
	"strings"
	"testing"
)

var (
	benchURISink uri.URI
	benchStrSink string
)

func oracleIsUnreserved(c byte) bool {
	if ('A' <= c && c <= 'Z') || ('a' <= c && c <= 'z') || ('0' <= c && c <= '9') {
		return true
	}
	return c == '-' || c == '.' || c == '_' || c == '~'
}

func oracleIsUser(c byte) bool {
	if oracleIsUnreserved(c) {
		return true
	}
	switch c {
	case '!', '$', '&', '\'', '(', ')', '*', '+', ',', ';', '=':
		return true
	}
	return false
}

func TestCharClassEncodingExhaustive256(t *testing.T) {
	for b := 0; b < 256; b++ {
		c := byte(b)
		s := string([]byte{c})
		esc := fmt.Sprintf("%%%02X", c)

		wantUnres := esc
		if oracleIsUnreserved(c) {
			wantUnres = s
		}
		if got := uri.Raw(s).String(); got != wantUnres {
			t.Fatalf("Component.String(%#02x) = %q, want %q", c, got, wantUnres)
		}

		u := uri.URI{
			Scheme:      "https",
			User:        uri.Raw(s),
			HasUser:     true,
			Password:    uri.Raw(s),
			HasPassword: true,
			Host:        uri.Raw(s),
			HasHost:     true,
			Path:        uri.Raw("/" + s),
			Query:       uri.Raw(s),
			HasQuery:    true,
			Fragment:    uri.Raw(s),
			HasFragment: true,
		}
		wantUser := esc
		if oracleIsUser(c) {
			wantUser = s
		}
		wantPass := wantUser
		if c == ':' {
			wantPass = s
		}
		wantHost := wantPass
		if c == '[' || c == ']' {
			wantHost = s
		}
		wantPath := wantUser
		if c == '/' || c == ':' || c == '@' {
			wantPath = s
		}
		wantQuery := wantPath
		if c == '?' {
			wantQuery = s
		}
		wantURI := "https://" + wantUser + ":" + wantPass + "@" + wantHost + "/" + wantPath + "?" + wantQuery + "#" + wantQuery
		if got := u.String(); got != wantURI {
			t.Fatalf("URI.String(%#02x) = %q, want %q", c, got, wantURI)
		}
	}
}

func TestPercentDecodeEdgePatternsAndLarge(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{"%", "%"},
		{"%%", "%%"},
		{"%4", "%4"},
		{"%%4", "%%4"},
		{"%%41", "%A"},
		{"%%%41%42%", "%%AB%"},
		{"%00%ff%FF%7e%7E", "\x00\xff\xff~~"},
		{"%4g%G4%2F", "%4g%G4/"},
		{strings.Repeat("segment%20name/", 25) + "tail%3Fok%", strings.Repeat("segment name/", 25) + "tail?ok%"},
	}
	for _, tc := range cases {
		if got := uri.Encoded(tc.in).Decoded(); got != tc.want {
			t.Fatalf("Decoded(%q) = %q, want %q", tc.in, got, tc.want)
		}
		if got := string(uri.Encoded(tc.in).AppendDecoded([]byte("pre:"))); got != "pre:"+tc.want {
			t.Fatalf("AppendDecoded(%q) = %q, want %q", tc.in, got, "pre:"+tc.want)
		}
	}
}

func TestDotSegmentFastPathAndLargeResolve(t *testing.T) {
	base := mustParse(t, "https://example.com/v1.2/.well-known/..hidden/index.html")
	cases := []struct {
		ref  string
		want string
	}{
		{"child.json", "https://example.com/v1.2/.well-known/..hidden/child.json"},
		{".well-known/key.pem", "https://example.com/v1.2/.well-known/..hidden/.well-known/key.pem"},
		{"..hidden/item", "https://example.com/v1.2/.well-known/..hidden/..hidden/item"},
		{"...dots/item", "https://example.com/v1.2/.well-known/..hidden/...dots/item"},
		{"../sibling/./leaf/..", "https://example.com/v1.2/.well-known/sibling/"},
		{"/" + strings.Repeat("very-long-segment/", 16) + "../final.json", "https://example.com/" + strings.Repeat("very-long-segment/", 15) + "final.json"},
	}
	for _, tc := range cases {
		got, err := base.Resolve(tc.ref)
		if err != nil {
			t.Fatalf("Resolve(%q) = %v", tc.ref, err)
		}
		if got.String() != tc.want {
			t.Fatalf("Resolve(%q) = %q, want %q", tc.ref, got.String(), tc.want)
		}
	}
}

func TestSingleAllocRenderAndDecode(t *testing.T) {
	u := mustParse(t, "https://user@example.com:8443/v1/items?limit=10#top")
	if n := testing.AllocsPerRun(100, func() {
		benchStrSink = u.String()
	}); n != 1 {
		t.Fatalf("URI.String() allocated %v times, want 1", n)
	}
	exactBuf := make([]byte, 0, len("https://user@example.com:80/v1"))
	u80 := mustParse(t, "https://user@example.com:80/v1")
	if n := testing.AllocsPerRun(100, func() {
		out := u80.AppendString(exactBuf[:0])
		if len(out) != cap(exactBuf) {
			t.Fatalf("AppendString len=%d, want %d", len(out), cap(exactBuf))
		}
	}); n != 0 {
		t.Fatalf("AppendString(exactBuf) allocated %v times, want 0", n)
	}
	c := uri.Encoded("/api/v1/gosuda%2FLoGOs/release%20notes")
	if n := testing.AllocsPerRun(100, func() {
		benchStrSink = c.Decoded()
	}); n != 1 {
		t.Fatalf("Component.Decoded() allocated %v times, want 1", n)
	}
	cleanRaw := uri.Raw("already-unreserved_123.txt")
	if n := testing.AllocsPerRun(100, func() {
		benchStrSink = cleanRaw.String()
	}); n != 0 {
		t.Fatalf("clean Component.String() allocated %v times, want 0", n)
	}
}

func BenchmarkParse(b *testing.B) {
	const raw = "https://john.doe@www.example.com:8443/v1.2/forum/questions/index.json?tag=networking&order=newest&limit=50#section-top"
	b.SetBytes(int64(len(raw)))
	for b.Loop() {
		u, err := uri.Parse(raw)
		if err != nil {
			b.Fatal(err)
		}
		benchURISink = u
	}
}

func BenchmarkURIStringParsed(b *testing.B) {
	u, _ := uri.Parse("https://john.doe@www.example.com:8443/v1.2/forum/questions/index.json?tag=networking&order=newest&limit=50#section-top")
	for b.Loop() {
		benchStrSink = u.String()
	}
}

func BenchmarkURIStringRawEncode(b *testing.B) {
	u := uri.URI{
		Scheme:      "https",
		Host:        uri.Raw("www.example.com"),
		HasHost:     true,
		Port:        8443,
		HasPort:     true,
		Path:        uri.Raw("/v1.2/forum/questions/hello world/index.json"),
		Query:       uri.Raw("tag=net working&order=newest"),
		HasQuery:    true,
		Fragment:    uri.Raw("section top"),
		HasFragment: true,
	}
	for b.Loop() {
		benchStrSink = u.String()
	}
}

func BenchmarkComponentDecoded(b *testing.B) {
	c := uri.Encoded("/api/v2/organizations/gosuda%2FLoGOs/artifacts/release%20candidate%20bundle/manifest%3Av1.json")
	b.SetBytes(int64(len(c.Text)))
	for b.Loop() {
		benchStrSink = c.Decoded()
	}
}

func BenchmarkResolveRelative(b *testing.B) {
	base, _ := uri.Parse("https://www.example.com:8443/v1.2/forum/questions/index.json?tag=networking")
	for b.Loop() {
		u, err := base.Resolve("sub/item.json?page=2#top")
		if err != nil {
			b.Fatal(err)
		}
		benchURISink = u
	}
}
