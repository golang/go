// Copyright 2025 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package http_test

import (
	"bufio"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// httptestNewRequest works around https://go.dev/issue/73151.
func httptestNewRequest(method, target string) *http.Request {
	req := httptest.NewRequest(method, target, nil)
	req.URL.Scheme = ""
	req.URL.Host = ""
	return req
}

var okHandler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
	w.WriteHeader(http.StatusOK)
})

func TestCrossOriginProtectionSecFetchSite(t *testing.T) {
	protection := http.NewCrossOriginProtection()
	handler := protection.Handler(okHandler)

	tests := []struct {
		name           string
		method         string
		secFetchSite   string
		origin         string
		expectedStatus int
	}{
		{"same-origin allowed", "POST", "same-origin", "", http.StatusOK},
		{"none allowed", "POST", "none", "", http.StatusOK},
		{"cross-site blocked", "POST", "cross-site", "", http.StatusForbidden},
		{"same-site blocked", "POST", "same-site", "", http.StatusForbidden},

		{"no header with no origin", "POST", "", "", http.StatusOK},
		{"no header with matching origin", "POST", "", "https://example.com", http.StatusOK},
		{"no header with mismatched origin", "POST", "", "https://attacker.example", http.StatusForbidden},
		{"no header with null origin", "POST", "", "null", http.StatusForbidden},

		{"GET allowed", "GET", "cross-site", "", http.StatusOK},
		{"HEAD allowed", "HEAD", "cross-site", "", http.StatusOK},
		{"OPTIONS allowed", "OPTIONS", "cross-site", "", http.StatusOK},
		{"PUT blocked", "PUT", "cross-site", "", http.StatusForbidden},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req := httptestNewRequest(tc.method, "https://example.com/")
			if tc.secFetchSite != "" {
				req.Header.Set("Sec-Fetch-Site", tc.secFetchSite)
			}
			if tc.origin != "" {
				req.Header.Set("Origin", tc.origin)
			}

			w := httptest.NewRecorder()
			handler.ServeHTTP(w, req)

			if w.Code != tc.expectedStatus {
				t.Errorf("got status %d, want %d", w.Code, tc.expectedStatus)
			}
		})
	}
}

func TestCrossOriginProtectionTrustedOriginBypass(t *testing.T) {
	protection := http.NewCrossOriginProtection()
	err := protection.AddTrustedOrigin("https://trusted.example")
	if err != nil {
		t.Fatalf("AddTrustedOrigin: %v", err)
	}
	handler := protection.Handler(okHandler)

	tests := []struct {
		name           string
		origin         string
		secFetchSite   string
		expectedStatus int
	}{
		{"trusted origin without sec-fetch-site", "https://trusted.example", "", http.StatusOK},
		{"trusted origin with cross-site", "https://trusted.example", "cross-site", http.StatusOK},
		{"untrusted origin without sec-fetch-site", "https://attacker.example", "", http.StatusForbidden},
		{"untrusted origin with cross-site", "https://attacker.example", "cross-site", http.StatusForbidden},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req := httptestNewRequest("POST", "https://example.com/")
			req.Header.Set("Origin", tc.origin)
			if tc.secFetchSite != "" {
				req.Header.Set("Sec-Fetch-Site", tc.secFetchSite)
			}

			w := httptest.NewRecorder()
			handler.ServeHTTP(w, req)

			if w.Code != tc.expectedStatus {
				t.Errorf("got status %d, want %d", w.Code, tc.expectedStatus)
			}
		})
	}
}

func TestCrossOriginProtectionPatternBypass(t *testing.T) {
	protection := http.NewCrossOriginProtection()
	protection.AddInsecureBypassPattern("/bypass/")
	protection.AddInsecureBypassPattern("/only/{foo}")
	protection.AddInsecureBypassPattern("/no-trailing")
	protection.AddInsecureBypassPattern("/yes-trailing/")
	protection.AddInsecureBypassPattern("PUT /put-only/")
	protection.AddInsecureBypassPattern("GET /get-only/")
	protection.AddInsecureBypassPattern("POST /post-only/")
	handler := protection.Handler(okHandler)

	tests := []struct {
		name           string
		path           string
		secFetchSite   string
		expectedStatus int
	}{
		{"bypass path without sec-fetch-site", "/bypass/", "", http.StatusOK},
		{"bypass path with cross-site", "/bypass/", "cross-site", http.StatusOK},
		{"non-bypass path without sec-fetch-site", "/api/", "", http.StatusForbidden},
		{"non-bypass path with cross-site", "/api/", "cross-site", http.StatusForbidden},

		{"redirect to bypass path without ..", "/foo/../bypass/bar", "", http.StatusForbidden},
		{"redirect to bypass path with trailing slash", "/bypass", "", http.StatusForbidden},
		{"redirect to non-bypass path with ..", "/foo/../api/bar", "", http.StatusForbidden},
		{"redirect to non-bypass path with trailing slash", "/api", "", http.StatusForbidden},

		{"wildcard bypass", "/only/123", "", http.StatusOK},
		{"non-wildcard", "/only/123/foo", "", http.StatusForbidden},

		// https://go.dev/issue/75054
		{"no trailing slash exact match", "/no-trailing", "", http.StatusOK},
		{"no trailing slash with slash", "/no-trailing/", "", http.StatusForbidden},
		{"yes trailing slash exact match", "/yes-trailing/", "", http.StatusOK},
		{"yes trailing slash without slash", "/yes-trailing", "", http.StatusForbidden},

		{"method-specific hit", "/post-only/", "", http.StatusOK},
		{"method-specific miss (PUT)", "/put-only/", "", http.StatusForbidden},
		{"method-specific miss (GET)", "/get-only/", "", http.StatusForbidden},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req := httptestNewRequest("POST", "https://example.com"+tc.path)
			req.Header.Set("Origin", "https://attacker.example")
			if tc.secFetchSite != "" {
				req.Header.Set("Sec-Fetch-Site", tc.secFetchSite)
			}

			w := httptest.NewRecorder()
			handler.ServeHTTP(w, req)

			if w.Code != tc.expectedStatus {
				t.Errorf("got status %d, want %d", w.Code, tc.expectedStatus)
			}
		})
	}
}

func TestCrossOriginProtectionSetDenyHandler(t *testing.T) {
	protection := http.NewCrossOriginProtection()

	handler := protection.Handler(okHandler)

	req := httptestNewRequest("POST", "https://example.com/")
	req.Header.Set("Sec-Fetch-Site", "cross-site")

	w := httptest.NewRecorder()
	handler.ServeHTTP(w, req)

	if w.Code != http.StatusForbidden {
		t.Errorf("got status %d, want %d", w.Code, http.StatusForbidden)
	}

	customErrHandler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusTeapot)
		io.WriteString(w, "custom error")
	})
	protection.SetDenyHandler(customErrHandler)

	w = httptest.NewRecorder()
	handler.ServeHTTP(w, req)

	if w.Code != http.StatusTeapot {
		t.Errorf("got status %d, want %d", w.Code, http.StatusTeapot)
	}

	if !strings.Contains(w.Body.String(), "custom error") {
		t.Errorf("expected custom error message, got: %q", w.Body.String())
	}

	req = httptestNewRequest("GET", "https://example.com/")

	w = httptest.NewRecorder()
	handler.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Errorf("got status %d, want %d", w.Code, http.StatusOK)
	}

	protection.SetDenyHandler(nil)

	req = httptestNewRequest("POST", "https://example.com/")
	req.Header.Set("Sec-Fetch-Site", "cross-site")

	w = httptest.NewRecorder()
	handler.ServeHTTP(w, req)

	if w.Code != http.StatusForbidden {
		t.Errorf("got status %d, want %d", w.Code, http.StatusForbidden)
	}
}

func TestCrossOriginProtectionAddTrustedOriginErrors(t *testing.T) {
	protection := http.NewCrossOriginProtection()

	tests := []struct {
		name    string
		origin  string
		wantErr bool
	}{
		{"valid origin", "https://example.com", false},
		{"valid origin with port", "https://example.com:8080", false},
		{"http origin", "http://example.com", false},
		{"missing scheme", "example.com", true},
		{"missing host", "https://", true},
		{"missing hostname with port", "https://:443", true},
		{"with empty userinfo", "https://@example.com", true},
		{"with nonempty userinfo", "https://foo:bar@example.com", true},
		{"trailing slash", "https://example.com/", true},
		{"with path", "https://example.com/path", true},
		{"with query", "https://example.com?query=value", true},
		{"with empty query", "https://example.com?", true},
		{"with fragment", "https://example.com#fragment", true},
		{"with empty fragment", "https://example.com#", true},
		{"with empty query and fragment", "https://example.com?#", true},
		{"invalid url", "https://ex ample.com", true},
		{"empty string", "", true},
		{"null", "null", true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := protection.AddTrustedOrigin(tc.origin)
			if (err != nil) != tc.wantErr {
				t.Errorf("AddTrustedOrigin(%q) error = %v, wantErr %v", tc.origin, err, tc.wantErr)
			}
		})
	}
}

func TestCrossOriginProtectionAddingBypassesConcurrently(t *testing.T) {
	protection := http.NewCrossOriginProtection()
	handler := protection.Handler(okHandler)

	req := httptestNewRequest("POST", "https://example.com/")
	req.Header.Set("Origin", "https://concurrent.example")
	req.Header.Set("Sec-Fetch-Site", "cross-site")

	w := httptest.NewRecorder()
	handler.ServeHTTP(w, req)

	if w.Code != http.StatusForbidden {
		t.Errorf("got status %d, want %d", w.Code, http.StatusForbidden)
	}

	start := make(chan struct{})
	done := make(chan struct{})
	go func() {
		close(start)
		defer close(done)
		for range 10 {
			w := httptest.NewRecorder()
			handler.ServeHTTP(w, req)
		}
	}()

	// Add bypasses while the requests are in flight.
	<-start
	protection.AddTrustedOrigin("https://concurrent.example")
	protection.AddInsecureBypassPattern("/foo/")
	<-done

	w = httptest.NewRecorder()
	handler.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Errorf("After concurrent bypass addition, got status %d, want %d", w.Code, http.StatusOK)
	}
}

func TestCrossOriginProtectionServer(t *testing.T) {
	protection := http.NewCrossOriginProtection()
	protection.AddTrustedOrigin("https://trusted.example")
	protection.AddInsecureBypassPattern("/bypass/")
	handler := protection.Handler(okHandler)

	ts := httptest.NewServer(handler)
	defer ts.Close()

	tests := []struct {
		name           string
		method         string
		url            string
		origin         string
		secFetchSite   string
		expectedStatus int
	}{
		{"cross-site", "POST", ts.URL, "https://attacker.example", "cross-site", http.StatusForbidden},
		{"same-origin", "POST", ts.URL, "", "same-origin", http.StatusOK},
		{"origin matches host", "POST", ts.URL, ts.URL, "", http.StatusOK},
		{"trusted origin", "POST", ts.URL, "https://trusted.example", "", http.StatusOK},
		{"untrusted origin", "POST", ts.URL, "https://attacker.example", "", http.StatusForbidden},
		{"bypass path", "POST", ts.URL + "/bypass/", "https://attacker.example", "", http.StatusOK},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req, err := http.NewRequest(tc.method, tc.url, nil)
			if err != nil {
				t.Fatalf("NewRequest: %v", err)
			}
			if tc.origin != "" {
				req.Header.Set("Origin", tc.origin)
			}
			if tc.secFetchSite != "" {
				req.Header.Set("Sec-Fetch-Site", tc.secFetchSite)
			}
			client := &http.Client{}
			resp, err := client.Do(req)
			if err != nil {
				t.Fatalf("Do: %v", err)
			}
			defer resp.Body.Close()
			if resp.StatusCode != tc.expectedStatus {
				t.Errorf("got status %d, want %d", resp.StatusCode, tc.expectedStatus)
			}
		})
	}
}

func TestCrossOriginProtectionEmptyHostAndMalformedOrigin(t *testing.T) {
	protection := http.NewCrossOriginProtection()
	handler := protection.Handler(okHandler)

	tests := []struct {
		name           string
		host           string
		origin         string
		expectedStatus int
	}{
		{"empty host with null origin", "", "null", http.StatusForbidden},
		{"empty host with relative path origin", "", "relative-path", http.StatusForbidden},
		{"empty host with opaque scheme origin", "", "mailto:user@example.com", http.StatusForbidden},
		{"empty host with missing host origin", "", "https://", http.StatusForbidden},
		{"empty host with valid origin", "", "https://example.com", http.StatusForbidden},
		{"empty host with no origin", "", "", http.StatusOK},

		{"scheme-relative origin matching host", "example.com", "//example.com", http.StatusForbidden},
		{"origin with userinfo matching host", "example.com", "https://user:pass@example.com", http.StatusForbidden},
		{"origin with empty userinfo matching host", "example.com", "https://@example.com", http.StatusForbidden},
		{"origin with path matching host", "example.com", "https://example.com/path", http.StatusForbidden},
		{"origin with trailing slash matching host", "example.com", "https://example.com/", http.StatusForbidden},
		{"origin with query matching host", "example.com", "https://example.com?q=1", http.StatusForbidden},
		{"origin with empty query matching host", "example.com", "https://example.com?", http.StatusForbidden},
		{"origin with fragment matching host", "example.com", "https://example.com#frag", http.StatusForbidden},
		{"origin with empty fragment matching host", "example.com", "https://example.com#", http.StatusForbidden},
		{"origin with missing hostname and port matching host", ":443", "https://:443", http.StatusForbidden},
		{"valid origin matching host with port", "example.com:8080", "https://example.com:8080", http.StatusOK},
		{"valid ipv6 origin matching host", "[::1]:8080", "http://[::1]:8080", http.StatusOK},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req := httptestNewRequest("POST", "https://example.com/")
			req.Host = tc.host
			if tc.origin != "" {
				req.Header.Set("Origin", tc.origin)
			}

			w := httptest.NewRecorder()
			handler.ServeHTTP(w, req)

			if w.Code != tc.expectedStatus {
				t.Errorf("got status %d, want %d", w.Code, tc.expectedStatus)
			}
		})
	}
}

func TestCrossOriginProtectionMultipleHeaders(t *testing.T) {
	protection := http.NewCrossOriginProtection()
	if err := protection.AddTrustedOrigin("https://trusted.example"); err != nil {
		t.Fatalf("AddTrustedOrigin: %v", err)
	}
	protection.AddInsecureBypassPattern("/bypass/")
	handler := protection.Handler(okHandler)

	tests := []struct {
		name           string
		path           string
		secFetchSites  []string
		origins        []string
		expectedStatus int
	}{
		{
			name:           "single empty Sec-Fetch-Site without Origin",
			path:           "/",
			secFetchSites:  []string{""},
			expectedStatus: http.StatusOK,
		},
		{
			name:           "single empty Sec-Fetch-Site with attacker Origin",
			path:           "/",
			secFetchSites:  []string{""},
			origins:        []string{"https://attacker.example"},
			expectedStatus: http.StatusForbidden,
		},
		{
			name:           "single empty Origin without Sec-Fetch-Site",
			path:           "/",
			origins:        []string{""},
			expectedStatus: http.StatusOK,
		},
		{
			name:           "multiple Sec-Fetch-Site same-origin then cross-site",
			path:           "/",
			secFetchSites:  []string{"same-origin", "cross-site"},
			expectedStatus: http.StatusForbidden,
		},
		{
			name:           "multiple Sec-Fetch-Site empty then cross-site",
			path:           "/",
			secFetchSites:  []string{"", "cross-site"},
			expectedStatus: http.StatusForbidden,
		},
		{
			name:           "multiple Sec-Fetch-Site none then same-site",
			path:           "/",
			secFetchSites:  []string{"none", "same-site"},
			expectedStatus: http.StatusForbidden,
		},
		{
			name:           "duplicate Sec-Fetch-Site same-origin",
			path:           "/",
			secFetchSites:  []string{"same-origin", "same-origin"},
			expectedStatus: http.StatusForbidden,
		},
		{
			name:           "multiple Sec-Fetch-Site with trusted single origin",
			path:           "/",
			secFetchSites:  []string{"same-origin", "cross-site"},
			origins:        []string{"https://trusted.example"},
			expectedStatus: http.StatusOK,
		},
		{
			name:           "multiple Sec-Fetch-Site on bypass path",
			path:           "/bypass/",
			secFetchSites:  []string{"same-origin", "cross-site"},
			expectedStatus: http.StatusOK,
		},
		{
			name:           "multiple Origin empty then attacker",
			path:           "/",
			origins:        []string{"", "https://attacker.example"},
			expectedStatus: http.StatusForbidden,
		},
		{
			name:           "multiple Origin matching host then attacker",
			path:           "/",
			origins:        []string{"https://example.com", "https://attacker.example"},
			expectedStatus: http.StatusForbidden,
		},
		{
			name:           "multiple Origin duplicate matching host",
			path:           "/",
			origins:        []string{"https://example.com", "https://example.com"},
			expectedStatus: http.StatusForbidden,
		},
		{
			name:           "multiple Origin trusted then attacker without Sec-Fetch-Site",
			path:           "/",
			origins:        []string{"https://trusted.example", "https://attacker.example"},
			expectedStatus: http.StatusForbidden,
		},
		{
			name:           "multiple Origin trusted then attacker with cross-site",
			path:           "/",
			secFetchSites:  []string{"cross-site"},
			origins:        []string{"https://trusted.example", "https://attacker.example"},
			expectedStatus: http.StatusForbidden,
		},
		{
			name:           "multiple Origin on bypass path",
			path:           "/bypass/",
			origins:        []string{"https://example.com", "https://attacker.example"},
			expectedStatus: http.StatusOK,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req := httptestNewRequest("POST", "https://example.com"+tc.path)
			for _, v := range tc.secFetchSites {
				req.Header.Add("Sec-Fetch-Site", v)
			}
			for _, v := range tc.origins {
				req.Header.Add("Origin", v)
			}

			w := httptest.NewRecorder()
			handler.ServeHTTP(w, req)

			if w.Code != tc.expectedStatus {
				t.Errorf("got status %d, want %d", w.Code, tc.expectedStatus)
			}
		})
	}
}

func TestCrossOriginProtectionCheckErrorCategories(t *testing.T) {
	protection := http.NewCrossOriginProtection()

	// Reference errors from the two existing rejection paths.
	secFetchRefReq := httptestNewRequest("POST", "https://example.com/")
	secFetchRefReq.Header.Set("Sec-Fetch-Site", "cross-site")
	wantSecFetchErr := protection.Check(secFetchRefReq)
	if wantSecFetchErr == nil {
		t.Fatal("expected Sec-Fetch-Site rejection error, got nil")
	}

	originRefReq := httptestNewRequest("POST", "https://example.com/")
	originRefReq.Header.Set("Origin", "https://attacker.example")
	wantOriginErr := protection.Check(originRefReq)
	if wantOriginErr == nil {
		t.Fatal("expected Origin rejection error, got nil")
	}
	if wantSecFetchErr == wantOriginErr {
		t.Fatal("expected distinct rejection errors for Sec-Fetch-Site and Origin paths")
	}

	tests := []struct {
		name          string
		host          string
		secFetchSites []string
		origins       []string
		wantErr       error
	}{
		{
			name:          "multiple Sec-Fetch-Site uses Sec-Fetch-Site error",
			host:          "example.com",
			secFetchSites: []string{"same-origin", "cross-site"},
			wantErr:       wantSecFetchErr,
		},
		{
			name:    "empty host with null Origin uses Origin error",
			host:    "",
			origins: []string{"null"},
			wantErr: wantOriginErr,
		},
		{
			name:    "malformed Origin uses Origin error",
			host:    "example.com",
			origins: []string{"https://example.com/path"},
			wantErr: wantOriginErr,
		},
		{
			name:    "multiple Origin uses Origin error",
			host:    "example.com",
			origins: []string{"https://example.com", "https://attacker.example"},
			wantErr: wantOriginErr,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req := httptestNewRequest("POST", "https://example.com/")
			req.Host = tc.host
			for _, v := range tc.secFetchSites {
				req.Header.Add("Sec-Fetch-Site", v)
			}
			for _, v := range tc.origins {
				req.Header.Add("Origin", v)
			}
			if got := protection.Check(req); got != tc.wantErr {
				t.Errorf("Check() error = %v, want %v", got, tc.wantErr)
			}
		})
	}
}

func TestCrossOriginProtectionWireHardening(t *testing.T) {
	protection := http.NewCrossOriginProtection()
	if err := protection.AddTrustedOrigin("https://trusted.example"); err != nil {
		t.Fatalf("AddTrustedOrigin: %v", err)
	}
	ts := httptest.NewServer(protection.Handler(okHandler))
	defer ts.Close()
	addr := ts.Listener.Addr().String()

	tests := []struct {
		name           string
		rawReq         string
		expectedStatus int
	}{
		{
			name:           "HTTP/1.0 missing Host with Origin null",
			rawReq:         "POST / HTTP/1.0\r\nOrigin: null\r\n\r\n",
			expectedStatus: http.StatusForbidden,
		},
		{
			name:           "duplicate Sec-Fetch-Site same-origin then cross-site",
			rawReq:         "POST / HTTP/1.1\r\nHost: " + addr + "\r\nSec-Fetch-Site: same-origin\r\nSec-Fetch-Site: cross-site\r\nConnection: close\r\n\r\n",
			expectedStatus: http.StatusForbidden,
		},
		{
			name:           "duplicate Sec-Fetch-Site empty then cross-site",
			rawReq:         "POST / HTTP/1.1\r\nHost: " + addr + "\r\nSec-Fetch-Site: \r\nSec-Fetch-Site: cross-site\r\nConnection: close\r\n\r\n",
			expectedStatus: http.StatusForbidden,
		},
		{
			name:           "duplicate Origin empty then attacker",
			rawReq:         "POST / HTTP/1.1\r\nHost: " + addr + "\r\nOrigin: \r\nOrigin: https://attacker.example\r\nConnection: close\r\n\r\n",
			expectedStatus: http.StatusForbidden,
		},
		{
			name:           "duplicate Origin trusted then attacker",
			rawReq:         "POST / HTTP/1.1\r\nHost: " + addr + "\r\nOrigin: https://trusted.example\r\nOrigin: https://attacker.example\r\nConnection: close\r\n\r\n",
			expectedStatus: http.StatusForbidden,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			conn, err := net.DialTimeout("tcp", addr, 5*time.Second)
			if err != nil {
				t.Fatalf("net.DialTimeout: %v", err)
			}
			defer conn.Close()

			if err := conn.SetDeadline(time.Now().Add(5 * time.Second)); err != nil {
				t.Fatalf("SetDeadline: %v", err)
			}
			if _, err := io.WriteString(conn, tc.rawReq); err != nil {
				t.Fatalf("WriteString: %v", err)
			}
			resp, err := http.ReadResponse(bufio.NewReader(conn), nil)
			if err != nil {
				t.Fatalf("ReadResponse: %v", err)
			}
			defer resp.Body.Close()

			if resp.StatusCode != tc.expectedStatus {
				t.Errorf("got status %d, want %d", resp.StatusCode, tc.expectedStatus)
			}
		})
	}
}

func BenchmarkCrossOriginProtectionCheck(b *testing.B) {
	protection := http.NewCrossOriginProtection()

	b.Run("same-origin", func(b *testing.B) {
		req := httptestNewRequest("POST", "https://example.com/")
		req.Header.Set("Sec-Fetch-Site", "same-origin")
		b.ReportAllocs()
		for b.Loop() {
			if err := protection.Check(req); err != nil {
				b.Fatal(err)
			}
		}
	})

	b.Run("origin-matches-host", func(b *testing.B) {
		req := httptestNewRequest("POST", "https://example.com/")
		req.Header.Set("Origin", "https://example.com")
		b.ReportAllocs()
		for b.Loop() {
			if err := protection.Check(req); err != nil {
				b.Fatal(err)
			}
		}
	})

	b.Run("origin-with-query", func(b *testing.B) {
		req := httptestNewRequest("POST", "https://example.com/")
		req.Header.Set("Origin", "https://example.com?q=1")
		b.ReportAllocs()
		for b.Loop() {
			if err := protection.Check(req); err == nil {
				b.Fatal("expected error")
			}
		}
	})

	b.Run("origin-with-path", func(b *testing.B) {
		req := httptestNewRequest("POST", "https://example.com/")
		req.Header.Set("Origin", "https://example.com/path")
		b.ReportAllocs()
		for b.Loop() {
			if err := protection.Check(req); err == nil {
				b.Fatal("expected error")
			}
		}
	})
}
