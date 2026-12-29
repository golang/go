// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package http

import (
	stdhttp "net/http"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
)

const (
	h3CharToken      = 1 << 0
	h3CharLowerToken = 1 << 1
	h3CharFieldVal   = 1 << 2
	h3CharScheme     = 1 << 3
	h3CharAlpha      = 1 << 4
	h3CharHex        = 1 << 5
	h3CharURIHost    = 1 << 6
	h3CharURIPath    = 1 << 7
)

var h3CharClass = [256]uint8{
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	0x04, 0xc7, 0x04, 0x07, 0xc7, 0x07, 0xc7, 0xc7, 0xc4, 0xc4, 0xc7, 0xcf, 0xc4, 0xcf, 0xcf, 0x84,
	0xef, 0xef, 0xef, 0xef, 0xef, 0xef, 0xef, 0xef, 0xef, 0xef, 0x84, 0xc4, 0x04, 0xc4, 0x04, 0x84,
	0x84, 0xfd, 0xfd, 0xfd, 0xfd, 0xfd, 0xfd, 0xdd, 0xdd, 0xdd, 0xdd, 0xdd, 0xdd, 0xdd, 0xdd, 0xdd,
	0xdd, 0xdd, 0xdd, 0xdd, 0xdd, 0xdd, 0xdd, 0xdd, 0xdd, 0xdd, 0xdd, 0x04, 0x04, 0x04, 0x07, 0xc7,
	0x07, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xdf, 0xdf, 0xdf, 0xdf, 0xdf, 0xdf, 0xdf, 0xdf, 0xdf,
	0xdf, 0xdf, 0xdf, 0xdf, 0xdf, 0xdf, 0xdf, 0xdf, 0xdf, 0xdf, 0xdf, 0x04, 0x07, 0x04, 0xc7, 0x00,
	0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04,
	0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04,
	0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04,
	0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04,
	0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04,
	0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04,
	0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04,
	0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04,
}

func h3ValidToken(s string) bool {
	if len(s) == 0 {
		return false
	}
	for i := range len(s) {
		if h3CharClass[s[i]]&h3CharToken == 0 {
			return false
		}
	}
	return true
}

func h3ValidFieldValue(s string) bool {
	for i := range len(s) {
		if h3CharClass[s[i]]&h3CharFieldVal == 0 {
			return false
		}
	}
	return true
}

func h3TrimOWS(s string) string {
	for len(s) > 0 && (s[0] == ' ' || s[0] == '\t') {
		s = s[1:]
	}
	for len(s) > 0 && (s[len(s)-1] == ' ' || s[len(s)-1] == '\t') {
		s = s[:len(s)-1]
	}
	return s
}

func h3HasEdgeOWS(s string) bool {
	n := len(s)
	return n > 0 && (s[0] == ' ' || s[0] == '\t' || s[n-1] == ' ' || s[n-1] == '\t')
}

func h3CanonicalHeaderKey(lower string) string {
	switch lower {
	case "accept":
		return "Accept"
	case "accept-encoding":
		return "Accept-Encoding"
	case "accept-language":
		return "Accept-Language"
	case "authorization":
		return "Authorization"
	case "cache-control":
		return "Cache-Control"
	case "connection":
		return "Connection"
	case "content-encoding":
		return "Content-Encoding"
	case "content-length":
		return "Content-Length"
	case "content-type":
		return "Content-Type"
	case "cookie":
		return "Cookie"
	case "host":
		return "Host"
	case "if-modified-since":
		return "If-Modified-Since"
	case "if-none-match":
		return "If-None-Match"
	case "if-range":
		return "If-Range"
	case "keep-alive":
		return "Keep-Alive"
	case "origin":
		return "Origin"
	case "priority":
		return "Priority"
	case "proxy-connection":
		return "Proxy-Connection"
	case "range":
		return "Range"
	case "referer":
		return "Referer"
	case "sec-ch-ua":
		return "Sec-Ch-Ua"
	case "sec-ch-ua-mobile":
		return "Sec-Ch-Ua-Mobile"
	case "sec-ch-ua-platform":
		return "Sec-Ch-Ua-Platform"
	case "sec-fetch-dest":
		return "Sec-Fetch-Dest"
	case "sec-fetch-mode":
		return "Sec-Fetch-Mode"
	case "sec-fetch-site":
		return "Sec-Fetch-Site"
	case "te":
		return "Te"
	case "trailer":
		return "Trailer"
	case "transfer-encoding":
		return "Transfer-Encoding"
	case "upgrade":
		return "Upgrade"
	case "upgrade-insecure-requests":
		return "Upgrade-Insecure-Requests"
	case "user-agent":
		return "User-Agent"
	case "x-forwarded-for":
		return "X-Forwarded-For"
	case "x-forwarded-proto":
		return "X-Forwarded-Proto"
	case "x-request-id":
		return "X-Request-Id"
	case "x-requested-with":
		return "X-Requested-With"
	}
	return stdhttp.CanonicalHeaderKey(lower)
}

func h3LowerASCIIHeaderName(key string) string {
	switch key {
	case "Accept-Ranges":
		return "accept-ranges"
	case "Access-Control-Allow-Credentials":
		return "access-control-allow-credentials"
	case "Access-Control-Allow-Headers":
		return "access-control-allow-headers"
	case "Access-Control-Allow-Methods":
		return "access-control-allow-methods"
	case "Access-Control-Allow-Origin":
		return "access-control-allow-origin"
	case "Access-Control-Expose-Headers":
		return "access-control-expose-headers"
	case "Age":
		return "age"
	case "Alt-Svc":
		return "alt-svc"
	case "Cache-Control":
		return "cache-control"
	case "Connection":
		return "connection"
	case "Content-Disposition":
		return "content-disposition"
	case "Content-Encoding":
		return "content-encoding"
	case "Content-Length":
		return "content-length"
	case "Content-Security-Policy":
		return "content-security-policy"
	case "Content-Type":
		return "content-type"
	case "Date":
		return "date"
	case "ETag", "Etag":
		return "etag"
	case "Keep-Alive":
		return "keep-alive"
	case "Last-Modified":
		return "last-modified"
	case "Link":
		return "link"
	case "Location":
		return "location"
	case "Proxy-Connection":
		return "proxy-connection"
	case "Server":
		return "server"
	case "Set-Cookie":
		return "set-cookie"
	case "Strict-Transport-Security":
		return "strict-transport-security"
	case "Te", "TE":
		return "te"
	case "Timing-Allow-Origin":
		return "timing-allow-origin"
	case "Trailer":
		return "trailer"
	case "Transfer-Encoding":
		return "transfer-encoding"
	case "Upgrade":
		return "upgrade"
	case "Vary":
		return "vary"
	case "Www-Authenticate", "WWW-Authenticate":
		return "www-authenticate"
	case "X-Content-Type-Options":
		return "x-content-type-options"
	case "X-Frame-Options":
		return "x-frame-options"
	case "X-Request-Id", "X-Request-ID":
		return "x-request-id"
	case "X-Xss-Protection", "X-XSS-Protection":
		return "x-xss-protection"
	}
	hasUpper := false
	for i := range len(key) {
		c := key[i]
		if c >= 0x80 {
			return strings.ToLower(key)
		}
		if c >= 'A' && c <= 'Z' {
			hasUpper = true
		}
	}
	if !hasUpper {
		return key
	}
	var buf [64]byte
	if len(key) <= len(buf) {
		for i := range len(key) {
			c := key[i]
			if c >= 'A' && c <= 'Z' {
				c += 'a' - 'A'
			}
			buf[i] = c
		}
		return string(buf[:len(key)])
	}
	return strings.ToLower(key)
}

func h3StatusText(status int) string {
	switch status {
	case 100:
		return "100"
	case 102:
		return "102"
	case 103:
		return "103"
	case 200:
		return "200"
	case 201:
		return "201"
	case 202:
		return "202"
	case 204:
		return "204"
	case 205:
		return "205"
	case 206:
		return "206"
	case 301:
		return "301"
	case 302:
		return "302"
	case 303:
		return "303"
	case 304:
		return "304"
	case 307:
		return "307"
	case 308:
		return "308"
	case 400:
		return "400"
	case 401:
		return "401"
	case 403:
		return "403"
	case 404:
		return "404"
	case 405:
		return "405"
	case 409:
		return "409"
	case 412:
		return "412"
	case 413:
		return "413"
	case 421:
		return "421"
	case 425:
		return "425"
	case 429:
		return "429"
	case 500:
		return "500"
	case 502:
		return "502"
	case 503:
		return "503"
	case 504:
		return "504"
	default:
		return strconv.Itoa(status)
	}
}

type h3CachedDate struct {
	sec  int64
	text string
}

var h3DateCache atomic.Pointer[h3CachedDate]

func h3CurrentDate() string {
	sec := time.Now().Unix()
	if cur := h3DateCache.Load(); cur != nil && cur.sec == sec {
		return cur.text
	}
	text := time.Unix(sec, 0).UTC().Format(stdhttp.TimeFormat)
	h3DateCache.Store(&h3CachedDate{sec: sec, text: text})
	return text
}
