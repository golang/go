// Copyright 2025 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package http

// RFC 9204 Appendix A, from golang.org/x/net/internal/http3/qpack_static.go.
var h3QPACKStaticTable = [...][2]string{
	0:  {":authority", ""},
	1:  {":path", "/"},
	2:  {"age", "0"},
	3:  {"content-disposition", ""},
	4:  {"content-length", "0"},
	5:  {"cookie", ""},
	6:  {"date", ""},
	7:  {"etag", ""},
	8:  {"if-modified-since", ""},
	9:  {"if-none-match", ""},
	10: {"last-modified", ""},
	11: {"link", ""},
	12: {"location", ""},
	13: {"referer", ""},
	14: {"set-cookie", ""},
	15: {":method", "CONNECT"},
	16: {":method", "DELETE"},
	17: {":method", "GET"},
	18: {":method", "HEAD"},
	19: {":method", "OPTIONS"},
	20: {":method", "POST"},
	21: {":method", "PUT"},
	22: {":scheme", "http"},
	23: {":scheme", "https"},
	24: {":status", "103"},
	25: {":status", "200"},
	26: {":status", "304"},
	27: {":status", "404"},
	28: {":status", "503"},
	29: {"accept", "*/*"},
	30: {"accept", "application/dns-message"},
	31: {"accept-encoding", "gzip, deflate, br"},
	32: {"accept-ranges", "bytes"},
	33: {"access-control-allow-headers", "cache-control"},
	34: {"access-control-allow-headers", "content-type"},
	35: {"access-control-allow-origin", "*"},
	36: {"cache-control", "max-age=0"},
	37: {"cache-control", "max-age=2592000"},
	38: {"cache-control", "max-age=604800"},
	39: {"cache-control", "no-cache"},
	40: {"cache-control", "no-store"},
	41: {"cache-control", "public, max-age=31536000"},
	42: {"content-encoding", "br"},
	43: {"content-encoding", "gzip"},
	44: {"content-type", "application/dns-message"},
	45: {"content-type", "application/javascript"},
	46: {"content-type", "application/json"},
	47: {"content-type", "application/x-www-form-urlencoded"},
	48: {"content-type", "image/gif"},
	49: {"content-type", "image/jpeg"},
	50: {"content-type", "image/png"},
	51: {"content-type", "text/css"},
	52: {"content-type", "text/html; charset=utf-8"},
	53: {"content-type", "text/plain"},
	54: {"content-type", "text/plain;charset=utf-8"},
	55: {"range", "bytes=0-"},
	56: {"strict-transport-security", "max-age=31536000"},
	57: {"strict-transport-security", "max-age=31536000; includesubdomains"},
	58: {"strict-transport-security", "max-age=31536000; includesubdomains; preload"},
	59: {"vary", "accept-encoding"},
	60: {"vary", "origin"},
	61: {"x-content-type-options", "nosniff"},
	62: {"x-xss-protection", "1; mode=block"},
	63: {":status", "100"},
	64: {":status", "204"},
	65: {":status", "206"},
	66: {":status", "302"},
	67: {":status", "400"},
	68: {":status", "403"},
	69: {":status", "421"},
	70: {":status", "425"},
	71: {":status", "500"},
	72: {"accept-language", ""},
	73: {"access-control-allow-credentials", "FALSE"},
	74: {"access-control-allow-credentials", "TRUE"},
	75: {"access-control-allow-headers", "*"},
	76: {"access-control-allow-methods", "get"},
	77: {"access-control-allow-methods", "get, post, options"},
	78: {"access-control-allow-methods", "options"},
	79: {"access-control-expose-headers", "content-length"},
	80: {"access-control-request-headers", "content-type"},
	81: {"access-control-request-method", "get"},
	82: {"access-control-request-method", "post"},
	83: {"alt-svc", "clear"},
	84: {"authorization", ""},
	85: {"content-security-policy", "script-src 'none'; object-src 'none'; base-uri 'none'"},
	86: {"early-data", "1"},
	87: {"expect-ct", ""},
	88: {"forwarded", ""},
	89: {"if-range", ""},
	90: {"origin", ""},
	91: {"purpose", "prefetch"},
	92: {"server", ""},
	93: {"timing-allow-origin", "*"},
	94: {"upgrade-insecure-requests", "1"},
	95: {"user-agent", ""},
	96: {"x-forwarded-for", ""},
	97: {"x-frame-options", "deny"},
	98: {"x-frame-options", "sameorigin"},
}

// lookupH3QPACKStatic returns 1-based QPACK static table indices: exactPlusOne
// when (name, value) matches a static entry and !sensitive, and namePlusOne for
// the lowest-numbered static entry matching name.
func lookupH3QPACKStatic(name, value string, sensitive bool) (exactPlusOne, namePlusOne byte) {
	switch len(name) {
	case 3:
		if name != "age" {
			return 0, 0
		}
		if sensitive {
			return 0, 3
		}
		if value == "0" {
			return 3, 3
		}
		return 0, 3
	case 4:
		switch name {
		case "date":
			if sensitive {
				return 0, 7
			}
			if value == "" {
				return 7, 7
			}
			return 0, 7
		case "etag":
			if sensitive {
				return 0, 8
			}
			if value == "" {
				return 8, 8
			}
			return 0, 8
		case "link":
			if sensitive {
				return 0, 12
			}
			if value == "" {
				return 12, 12
			}
			return 0, 12
		case "vary":
			if sensitive {
				return 0, 60
			}
			switch value {
			case "accept-encoding":
				return 60, 60
			case "origin":
				return 61, 60
			}
			return 0, 60
		}
	case 5:
		switch name {
		case ":path":
			if sensitive {
				return 0, 2
			}
			if value == "/" {
				return 2, 2
			}
			return 0, 2
		case "range":
			if sensitive {
				return 0, 56
			}
			if value == "bytes=0-" {
				return 56, 56
			}
			return 0, 56
		}
	case 6:
		switch name {
		case "cookie":
			if sensitive {
				return 0, 6
			}
			if value == "" {
				return 6, 6
			}
			return 0, 6
		case "accept":
			if sensitive {
				return 0, 30
			}
			switch value {
			case "*/*":
				return 30, 30
			case "application/dns-message":
				return 31, 30
			}
			return 0, 30
		case "origin":
			if sensitive {
				return 0, 91
			}
			if value == "" {
				return 91, 91
			}
			return 0, 91
		case "server":
			if sensitive {
				return 0, 93
			}
			if value == "" {
				return 93, 93
			}
			return 0, 93
		}
	case 7:
		switch name {
		case "referer":
			if sensitive {
				return 0, 14
			}
			if value == "" {
				return 14, 14
			}
			return 0, 14
		case ":method":
			if sensitive {
				return 0, 16
			}
			switch value {
			case "CONNECT":
				return 16, 16
			case "DELETE":
				return 17, 16
			case "GET":
				return 18, 16
			case "HEAD":
				return 19, 16
			case "OPTIONS":
				return 20, 16
			case "POST":
				return 21, 16
			case "PUT":
				return 22, 16
			}
			return 0, 16
		case ":scheme":
			if sensitive {
				return 0, 23
			}
			switch value {
			case "http":
				return 23, 23
			case "https":
				return 24, 23
			}
			return 0, 23
		case ":status":
			if sensitive {
				return 0, 25
			}
			switch value {
			case "103":
				return 25, 25
			case "200":
				return 26, 25
			case "304":
				return 27, 25
			case "404":
				return 28, 25
			case "503":
				return 29, 25
			case "100":
				return 64, 25
			case "204":
				return 65, 25
			case "206":
				return 66, 25
			case "302":
				return 67, 25
			case "400":
				return 68, 25
			case "403":
				return 69, 25
			case "421":
				return 70, 25
			case "425":
				return 71, 25
			case "500":
				return 72, 25
			}
			return 0, 25
		case "alt-svc":
			if sensitive {
				return 0, 84
			}
			if value == "clear" {
				return 84, 84
			}
			return 0, 84
		case "purpose":
			if sensitive {
				return 0, 92
			}
			if value == "prefetch" {
				return 92, 92
			}
			return 0, 92
		}
	case 8:
		switch name {
		case "location":
			if sensitive {
				return 0, 13
			}
			if value == "" {
				return 13, 13
			}
			return 0, 13
		case "if-range":
			if sensitive {
				return 0, 90
			}
			if value == "" {
				return 90, 90
			}
			return 0, 90
		}
	case 9:
		switch name {
		case "expect-ct":
			if sensitive {
				return 0, 88
			}
			if value == "" {
				return 88, 88
			}
			return 0, 88
		case "forwarded":
			if sensitive {
				return 0, 89
			}
			if value == "" {
				return 89, 89
			}
			return 0, 89
		}
	case 10:
		switch name {
		case ":authority":
			if sensitive {
				return 0, 1
			}
			if value == "" {
				return 1, 1
			}
			return 0, 1
		case "set-cookie":
			if sensitive {
				return 0, 15
			}
			if value == "" {
				return 15, 15
			}
			return 0, 15
		case "early-data":
			if sensitive {
				return 0, 87
			}
			if value == "1" {
				return 87, 87
			}
			return 0, 87
		case "user-agent":
			if sensitive {
				return 0, 96
			}
			if value == "" {
				return 96, 96
			}
			return 0, 96
		}
	case 12:
		if name != "content-type" {
			return 0, 0
		}
		if sensitive {
			return 0, 45
		}
		switch value {
		case "application/dns-message":
			return 45, 45
		case "application/javascript":
			return 46, 45
		case "application/json":
			return 47, 45
		case "application/x-www-form-urlencoded":
			return 48, 45
		case "image/gif":
			return 49, 45
		case "image/jpeg":
			return 50, 45
		case "image/png":
			return 51, 45
		case "text/css":
			return 52, 45
		case "text/html; charset=utf-8":
			return 53, 45
		case "text/plain":
			return 54, 45
		case "text/plain;charset=utf-8":
			return 55, 45
		}
		return 0, 45
	case 13:
		switch name {
		case "if-none-match":
			if sensitive {
				return 0, 10
			}
			if value == "" {
				return 10, 10
			}
			return 0, 10
		case "last-modified":
			if sensitive {
				return 0, 11
			}
			if value == "" {
				return 11, 11
			}
			return 0, 11
		case "accept-ranges":
			if sensitive {
				return 0, 33
			}
			if value == "bytes" {
				return 33, 33
			}
			return 0, 33
		case "cache-control":
			if sensitive {
				return 0, 37
			}
			switch value {
			case "max-age=0":
				return 37, 37
			case "max-age=2592000":
				return 38, 37
			case "max-age=604800":
				return 39, 37
			case "no-cache":
				return 40, 37
			case "no-store":
				return 41, 37
			case "public, max-age=31536000":
				return 42, 37
			}
			return 0, 37
		case "authorization":
			if sensitive {
				return 0, 85
			}
			if value == "" {
				return 85, 85
			}
			return 0, 85
		}
	case 14:
		if name != "content-length" {
			return 0, 0
		}
		if sensitive {
			return 0, 5
		}
		if value == "0" {
			return 5, 5
		}
		return 0, 5
	case 15:
		switch name {
		case "accept-encoding":
			if sensitive {
				return 0, 32
			}
			if value == "gzip, deflate, br" {
				return 32, 32
			}
			return 0, 32
		case "accept-language":
			if sensitive {
				return 0, 73
			}
			if value == "" {
				return 73, 73
			}
			return 0, 73
		case "x-forwarded-for":
			if sensitive {
				return 0, 97
			}
			if value == "" {
				return 97, 97
			}
			return 0, 97
		case "x-frame-options":
			if sensitive {
				return 0, 98
			}
			switch value {
			case "deny":
				return 98, 98
			case "sameorigin":
				return 99, 98
			}
			return 0, 98
		}
	case 16:
		switch name {
		case "content-encoding":
			if sensitive {
				return 0, 43
			}
			switch value {
			case "br":
				return 43, 43
			case "gzip":
				return 44, 43
			}
			return 0, 43
		case "x-xss-protection":
			if sensitive {
				return 0, 63
			}
			if value == "1; mode=block" {
				return 63, 63
			}
			return 0, 63
		}
	case 17:
		if name != "if-modified-since" {
			return 0, 0
		}
		if sensitive {
			return 0, 9
		}
		if value == "" {
			return 9, 9
		}
		return 0, 9
	case 19:
		switch name {
		case "content-disposition":
			if sensitive {
				return 0, 4
			}
			if value == "" {
				return 4, 4
			}
			return 0, 4
		case "timing-allow-origin":
			if sensitive {
				return 0, 94
			}
			if value == "*" {
				return 94, 94
			}
			return 0, 94
		}
	case 22:
		if name != "x-content-type-options" {
			return 0, 0
		}
		if sensitive {
			return 0, 62
		}
		if value == "nosniff" {
			return 62, 62
		}
		return 0, 62
	case 23:
		if name != "content-security-policy" {
			return 0, 0
		}
		if sensitive {
			return 0, 86
		}
		if value == "script-src 'none'; object-src 'none'; base-uri 'none'" {
			return 86, 86
		}
		return 0, 86
	case 25:
		switch name {
		case "strict-transport-security":
			if sensitive {
				return 0, 57
			}
			switch value {
			case "max-age=31536000":
				return 57, 57
			case "max-age=31536000; includesubdomains":
				return 58, 57
			case "max-age=31536000; includesubdomains; preload":
				return 59, 57
			}
			return 0, 57
		case "upgrade-insecure-requests":
			if sensitive {
				return 0, 95
			}
			if value == "1" {
				return 95, 95
			}
			return 0, 95
		}
	case 27:
		if name != "access-control-allow-origin" {
			return 0, 0
		}
		if sensitive {
			return 0, 36
		}
		if value == "*" {
			return 36, 36
		}
		return 0, 36
	case 28:
		switch name {
		case "access-control-allow-headers":
			if sensitive {
				return 0, 34
			}
			switch value {
			case "cache-control":
				return 34, 34
			case "content-type":
				return 35, 34
			case "*":
				return 76, 34
			}
			return 0, 34
		case "access-control-allow-methods":
			if sensitive {
				return 0, 77
			}
			switch value {
			case "get":
				return 77, 77
			case "get, post, options":
				return 78, 77
			case "options":
				return 79, 77
			}
			return 0, 77
		}
	case 29:
		switch name {
		case "access-control-expose-headers":
			if sensitive {
				return 0, 80
			}
			if value == "content-length" {
				return 80, 80
			}
			return 0, 80
		case "access-control-request-method":
			if sensitive {
				return 0, 82
			}
			switch value {
			case "get":
				return 82, 82
			case "post":
				return 83, 82
			}
			return 0, 82
		}
	case 30:
		if name != "access-control-request-headers" {
			return 0, 0
		}
		if sensitive {
			return 0, 81
		}
		if value == "content-type" {
			return 81, 81
		}
		return 0, 81
	case 32:
		if name != "access-control-allow-credentials" {
			return 0, 0
		}
		if sensitive {
			return 0, 74
		}
		switch value {
		case "FALSE":
			return 74, 74
		case "TRUE":
			return 75, 74
		}
		return 0, 74
	}
	return 0, 0
}
