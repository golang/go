// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Package mediatype parses MIME media types.
package mediatype

import (
	"errors"
	"strings"
	"unicode"
)

var (
	ErrInvalidMediaParameter              = errors.New("mime: invalid media parameter")
	ErrNoMediaType                        = errors.New("mime: no media type")
	ErrNoSlashAfterFirstToken             = errors.New("mime: expected slash after first token")
	ErrNoTokenAfterSlash                  = errors.New("mime: expected token after slash")
	ErrUnexpectedContentAfterMediaSubtype = errors.New("mime: unexpected content after media subtype")
)

// Parse parses the media type (or disposition) prefix of v,
// returning the lowercased, trimmed type and the unparsed parameter remainder.
func Parse(v string) (mediatype, params string, err error) {
	base, _, ok := strings.Cut(v, ";")
	mediatype = strings.TrimSpace(strings.ToLower(base))
	if err := checkMediaTypeDisposition(mediatype); err != nil {
		return "", "", err
	}
	if ok {
		params = v[len(base):]
	}
	return mediatype, params, nil
}

// A Param specifies a media type parameter to extract with [ParseParams].
type Param struct {
	Name     string // lowercase
	AllowExt bool   // permit name*=charset'language'value parameters

	// The remaining fields are set by ParseParams:
	IsSet bool
	Value string

	extValue string
	extIsSet bool
}

// ParseParams parses parameters from v (the params remainder returned by [Parse])
// and populates matching entries in params. Unknown parameters are validated
// syntactically and ignored.
func ParseParams(v string, params []Param) error {
	for v != "" {
		name, val, rest, err := NextParam(v)
		if err != nil {
			return err
		}
		if name == "" {
			break
		}
		v = rest
		name, isExt := strings.CutSuffix(name, "*")
		for i := range params {
			p := &params[i]
			if p.Name != name {
				continue
			}
			if isExt {
				if !p.AllowExt {
					break
				}
				if p.extIsSet && p.extValue != val {
					return ErrInvalidMediaParameter
				}
				p.extValue = val
				p.extIsSet = true
				break
			}
			if p.IsSet && p.Value != val {
				return ErrInvalidMediaParameter
			}
			p.Value = val
			p.IsSet = true
			break
		}
	}
	for i := range params {
		p := &params[i]
		if p.extIsSet {
			if dec, ok := DecodeExtValue(p.extValue); ok {
				p.Value = dec
				p.IsSet = true
			}
		}
	}
	return nil
}

// NextParam parses the next parameter from params, returning the lowercased
// parameter name, its unquoted value, and the remaining unparsed string.
// When no parameters remain (including after a trailing semicolon),
// NextParam returns "", "", "", nil.
// It does not interpret RFC 2231 continuations or *-encoded parameters.
func NextParam(params string) (key, value, rest string, err error) {
	v := strings.TrimLeftFunc(params, unicode.IsSpace)
	if len(v) == 0 {
		return "", "", "", nil
	}
	key, value, rest = consumeMediaParam(v)
	if key == "" {
		if strings.TrimSpace(rest) == ";" {
			// Ignore trailing semicolons.
			// Not an error.
			return "", "", "", nil
		}
		return "", "", "", ErrInvalidMediaParameter
	}
	return key, value, rest, nil
}

// DecodeExtValue decodes an RFC 2231 / RFC 5987 extended parameter value
// of the form charset'language'value. Only US-ASCII and UTF-8 charsets
// are supported.
func DecodeExtValue(v string) (string, bool) {
	charset, v, ok := strings.Cut(v, "'")
	if !ok {
		return "", false
	}
	_, extOtherVals, ok := strings.Cut(v, "'")
	if !ok {
		return "", false
	}
	charset = strings.ToLower(charset)
	switch charset {
	case "us-ascii", "utf-8":
	default:
		// Empty or unsupported encoding.
		return "", false
	}
	return PercentHexUnescape(extOtherVals)
}

// PercentHexUnescape unescapes %XX hex sequences in s.
func PercentHexUnescape(s string) (string, bool) {
	// Count %, check that they're well-formed.
	percents := 0
	for i := 0; i < len(s); {
		if s[i] != '%' {
			i++
			continue
		}
		percents++
		if i+2 >= len(s) || !ishex(s[i+1]) || !ishex(s[i+2]) {
			return "", false
		}
		i += 3
	}
	if percents == 0 {
		return s, true
	}

	t := make([]byte, len(s)-2*percents)
	j := 0
	for i := 0; i < len(s); {
		switch s[i] {
		case '%':
			t[j] = unhex(s[i+1])<<4 | unhex(s[i+2])
			j++
			i += 3
		default:
			t[j] = s[i]
			j++
			i++
		}
	}
	return string(t), true
}

func ishex(c byte) bool {
	switch {
	case '0' <= c && c <= '9':
		return true
	case 'a' <= c && c <= 'f':
		return true
	case 'A' <= c && c <= 'F':
		return true
	}
	return false
}

func unhex(c byte) byte {
	switch {
	case '0' <= c && c <= '9':
		return c - '0'
	case 'a' <= c && c <= 'f':
		return c - 'a' + 10
	case 'A' <= c && c <= 'F':
		return c - 'A' + 10
	}
	return 0
}

func checkMediaTypeDisposition(s string) error {
	typ, rest := consumeToken(s)
	if typ == "" {
		return ErrNoMediaType
	}
	if rest == "" {
		return nil
	}
	var ok bool
	if rest, ok = strings.CutPrefix(rest, "/"); !ok {
		return ErrNoSlashAfterFirstToken
	}
	subtype, rest := consumeToken(rest)
	if subtype == "" {
		return ErrNoTokenAfterSlash
	}
	if rest != "" {
		return ErrUnexpectedContentAfterMediaSubtype
	}
	return nil
}

// consumeToken consumes a token from the beginning of provided
// string, per RFC 2045 section 5.1 (referenced from 2183), and returns
// the token consumed and the rest of the string. Returns ("", v) on
// failure to consume at least one character.
func consumeToken(v string) (token, rest string) {
	for i := range len(v) {
		if !isTokenChar(v[i]) {
			return v[:i], v[i:]
		}
	}
	return v, ""
}

// consumeValue consumes a "value" per RFC 2045, where a value is
// either a 'token' or a 'quoted-string'. On success, consumeValue
// returns the value consumed (and de-quoted/escaped, if a
// quoted-string) and the rest of the string. On failure, returns
// ("", v).
func consumeValue(v string) (value, rest string) {
	if v == "" {
		return
	}
	if v[0] != '"' {
		return consumeToken(v)
	}

	// parse a quoted-string
	var buffer strings.Builder
	hasEscape := false
	for i := 1; i < len(v); i++ {
		r := v[i]
		if r == '"' {
			if !hasEscape {
				return v[1:i], v[i+1:]
			}
			return buffer.String(), v[i+1:]
		}
		// When MSIE sends a full file path (in "intranet mode"), it does not
		// escape backslashes: "C:\dev\go\foo.txt", not "C:\\dev\\go\\foo.txt".
		//
		// No known MIME generators emit unnecessary backslash escapes
		// for simple token characters like numbers and letters.
		//
		// If we see an unnecessary backslash escape, assume it is from MSIE
		// and intended as a literal backslash. This makes Go servers deal better
		// with MSIE without affecting the way they handle conforming MIME
		// generators.
		if r == '\\' && i+1 < len(v) && isTSpecial(v[i+1]) {
			if !hasEscape {
				buffer.WriteString(v[1:i])
				hasEscape = true
			}
			buffer.WriteByte(v[i+1])
			i++
			continue
		}
		if r == '\r' || r == '\n' {
			return "", v
		}
		if hasEscape {
			buffer.WriteByte(r)
		}
	}
	// Did not find end quote.
	return "", v
}

func consumeMediaParam(v string) (param, value, rest string) {
	rest = strings.TrimLeftFunc(v, unicode.IsSpace)
	var ok bool
	if rest, ok = strings.CutPrefix(rest, ";"); !ok {
		return "", "", v
	}

	rest = strings.TrimLeftFunc(rest, unicode.IsSpace)
	param, rest = consumeToken(rest)
	param = strings.ToLower(param)
	if param == "" {
		return "", "", v
	}

	rest = strings.TrimLeftFunc(rest, unicode.IsSpace)
	if rest, ok = strings.CutPrefix(rest, "="); !ok {
		return "", "", v
	}
	rest = strings.TrimLeftFunc(rest, unicode.IsSpace)
	value, rest2 := consumeValue(rest)
	if value == "" && rest2 == rest {
		return "", "", v
	}
	rest = rest2
	return param, value, rest
}

// isTSpecial reports whether c is in 'tspecials' as defined by RFC
// 1521 and RFC 2045.
func isTSpecial(c byte) bool {
	// tspecials :=  "(" / ")" / "<" / ">" / "@" /
	//               "," / ";" / ":" / "\" / <">
	//               "/" / "[" / "]" / "?" / "="
	const mask = 0 |
		1<<'(' |
		1<<')' |
		1<<'<' |
		1<<'>' |
		1<<'@' |
		1<<',' |
		1<<';' |
		1<<':' |
		1<<'\\' |
		1<<'"' |
		1<<'/' |
		1<<'[' |
		1<<']' |
		1<<'?' |
		1<<'='
	return ((uint64(1)<<c)&(mask&(1<<64-1)) |
		(uint64(1)<<(c-64))&(mask>>64)) != 0
}

// isTokenChar reports whether c is in 'token' as defined by RFC
// 1521 and RFC 2045.
func isTokenChar(c byte) bool {
	// token := 1*<any (US-ASCII) CHAR except SPACE, CTLs,
	//             or tspecials>
	const mask = 0 |
		(1<<(10)-1)<<'0' |
		(1<<(26)-1)<<'a' |
		(1<<(26)-1)<<'A' |
		1<<'!' |
		1<<'#' |
		1<<'$' |
		1<<'%' |
		1<<'&' |
		1<<'\'' |
		1<<'*' |
		1<<'+' |
		1<<'-' |
		1<<'.' |
		1<<'^' |
		1<<'_' |
		1<<'`' |
		1<<'{' |
		1<<'|' |
		1<<'}' |
		1<<'~'
	return ((uint64(1)<<c)&(mask&(1<<64-1)) |
		(uint64(1)<<(c-64))&(mask>>64)) != 0
}
