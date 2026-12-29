// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Translated from lib/std/Uri.zig at revision c7826aa7a096270e4de8a1c7b8b4343650950f30 (MIT).

// Package uri provides percent-aware URI components in the shape of
// Zig std.Uri: each component records whether its text is already
// percent-encoded, and printing a parsed URI never double-encodes it.
package uri

import (
	"errors"
	"fmt"
	"strings"
)

const maxHostLen = 254

const (
	flagSchemeStart uint8 = 1 << iota
	flagSchemeCont
	flagUnreserved
	flagUser
	flagPassword
	flagHost
	flagPath
	flagQuery
)

var uriCharMask = [256]uint8{
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	0x00, 0xf8, 0x00, 0x00, 0xf8, 0x00, 0xf8, 0xf8, 0xf8, 0xf8, 0xf8, 0xfa, 0xf8, 0xfe, 0xfe, 0xc0,
	0xfe, 0xfe, 0xfe, 0xfe, 0xfe, 0xfe, 0xfe, 0xfe, 0xfe, 0xfe, 0xf0, 0xf8, 0x00, 0xf8, 0x00, 0x80,
	0xc0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x20, 0x00, 0x20, 0x00, 0xfc,
	0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0xfc, 0x00,
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
}

var uriHexTable = [256]uint8{
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
	0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
}

// ErrInvalidFormat reports text with no usable scheme split or authority shape.
var ErrInvalidFormat = errors.New("uri: invalid format")

// ErrUnexpectedCharacter reports a scheme with a leading or interior byte outside ALPHA *( ALPHA / DIGIT / "+" / "-" / "." ).
var ErrUnexpectedCharacter = errors.New("uri: unexpected character")

// ErrInvalidPort reports a port that is empty, non-decimal, or above 65535.
var ErrInvalidPort = errors.New("uri: invalid port")

// ErrInvalidHostName reports a host longer than 254 bytes.
var ErrInvalidHostName = errors.New("uri: invalid host name")

// Component is one URI component. Encoded marks text that is already
// percent-encoded and must print unchanged. Raw text prints percent-encoded.
type Component struct {
	Text    string
	Encoded bool
}

// Raw returns a component that prints percent-encoded.
func Raw(s string) Component {
	return Component{Text: s}
}

// Encoded returns a component that prints unchanged.
func Encoded(s string) Component {
	return Component{Text: s, Encoded: true}
}

// IsEmpty reports whether the component holds no text.
func (c Component) IsEmpty() bool {
	return c.Text == ""
}

// Decoded returns the percent-decoded text. Invalid % sequences stay
// literal and never fail. Text without '%' returns without allocation.
func (c Component) Decoded() string {
	if c.Text == "" || !c.Encoded {
		return c.Text
	}
	if strings.IndexByte(c.Text, '%') < 0 {
		return c.Text
	}
	var stack [128]byte
	return string(appendDecoded(stack[:0], c.Text))
}

// AppendDecoded appends the percent-decoded text to dst. Raw text is
// already decoded, so only encoded text passes through the decoder.
func (c Component) AppendDecoded(dst []byte) []byte {
	if !c.Encoded {
		return append(dst, c.Text...)
	}
	return appendDecoded(dst, c.Text)
}

// String renders the component with the generic unreserved table.
func (c Component) String() string {
	if c.Encoded || c.Text == "" {
		return c.Text
	}
	if firstInvalid(c.Text, flagUnreserved) < 0 {
		return c.Text
	}
	var stack [128]byte
	return string(appendEncoded(stack[:0], c.Text, flagUnreserved))
}

// A URI is a parsed RFC 3986 reference. Components from Parse borrow the
// input string and stay valid as long as it does. Optional parts use the
// matching Has flag. Path is always present and may be empty.
type URI struct {
	Scheme      string
	User        Component
	Password    Component
	Host        Component
	Port        uint16
	Path        Component
	Query       Component
	Fragment    Component
	HasUser     bool
	HasPassword bool
	HasHost     bool
	HasPort     bool
	// HasAuthority records a parsed "//" even when the host is empty,
	// so resolving "///path" replaces the base authority instead of
	// inheriting it, and rendering keeps the empty authority.
	HasAuthority bool
	HasQuery     bool
	HasFragment  bool
}

// Parse splits s into scheme and the remaining components. Every component
// borrows s. The success path allocates nothing.
func Parse(s string) (URI, error) {
	if len(s) > 0 && uriCharMask[s[0]]&flagSchemeStart != 0 {
		i := 1
		for i < len(s) && uriCharMask[s[i]]&flagSchemeCont != 0 {
			i++
		}
		if i < len(s) && s[i] == ':' {
			return parseAfterScheme(s[:i], s[i+1:])
		}
	}
	if strings.IndexByte(s, ':') < 0 {
		return URI{}, fmt.Errorf("uri: parse %q: %w", s, ErrInvalidFormat)
	}
	return URI{}, fmt.Errorf("uri: parse %q: %w", s, ErrUnexpectedCharacter)
}

// String renders the URI. Encoded components print unchanged, so a parsed
// URI never double-encodes. Empty optional parts stay absent.
func (u URI) String() string {
	var stack [192]byte
	return string(u.AppendString(stack[:0]))
}

// AppendString appends the rendered URI to dst.
func (u URI) AppendString(dst []byte) []byte {
	need := u.minRenderedLen()
	if cap(dst)-len(dst) < need {
		buf := make([]byte, len(dst), len(dst)+need)
		copy(buf, dst)
		dst = buf
	}
	dst = append(dst, u.Scheme...)
	dst = append(dst, ':')
	if u.HasAuthority || u.HasHost || u.HasUser || u.HasPassword || u.HasPort {
		dst = append(dst, '/', '/')
		if u.HasUser {
			dst = appendComponent(dst, u.User, flagUser)
			if u.HasPassword {
				dst = append(dst, ':')
				dst = appendComponent(dst, u.Password, flagPassword)
			}
			dst = append(dst, '@')
		}
		if u.HasHost {
			dst = appendComponent(dst, u.Host, flagHost)
		}
		if u.HasPort {
			dst = append(dst, ':')
			dst = appendPort(dst, u.Port)
		}
		// A bare authority with an empty path would render as "scheme://",
		// which the parser rejects: an empty authority needs its slash.
		// The slash keeps the empty authority and the rendering reparses.
		if u.Path.Text == "" && u.HasAuthority && !u.HasHost && !u.HasUser && !u.HasPassword && !u.HasPort {
			dst = append(dst, '/')
		}
	}
	dst = appendComponent(dst, u.Path, flagPath)
	if u.HasQuery {
		dst = append(dst, '?')
		dst = appendComponent(dst, u.Query, flagQuery)
	}
	if u.HasFragment {
		dst = append(dst, '#')
		dst = appendComponent(dst, u.Fragment, flagQuery)
	}
	return dst
}

func (u URI) minRenderedLen() int {
	n := len(u.Scheme) + 1 + len(u.Path.Text)
	if u.HasAuthority || u.HasHost || u.HasUser || u.HasPassword || u.HasPort {
		n += 2
		if u.HasUser {
			n += len(u.User.Text) + 1
			if u.HasPassword {
				n += 1 + len(u.Password.Text)
			}
		}
		if u.HasHost {
			n += len(u.Host.Text)
		}
		if u.HasPort {
			n += 1 + portDigits(u.Port)
		}
		if u.Path.Text == "" && u.HasAuthority && !u.HasHost && !u.HasUser && !u.HasPassword && !u.HasPort {
			n++
		}
	}
	if u.HasQuery {
		n += 1 + len(u.Query.Text)
	}
	if u.HasFragment {
		n += 1 + len(u.Fragment.Text)
	}
	return n
}

// Resolve parses ref against b following RFC 3986 section 5.2 and returns
// the merged URI. Absolute refs replace b. Relative refs merge paths with
// dot-segment removal.
func (b URI) Resolve(ref string) (URI, error) {
	r, err := parseReference(ref)
	if err != nil {
		return URI{}, err
	}
	return b.resolveParsed(r), nil
}

func parseAfterScheme(scheme, text string) (URI, error) {
	var u URI
	u.Scheme = scheme
	u.Path = Component{Encoded: true}
	i := 0
	if len(text) >= 2 && text[0] == '/' && text[1] == '/' {
		u.HasAuthority = true
		end := indexAuthorityEnd(text)
		auth := text[2:end]
		i = end
		if auth == "" {
			if len(text) == 2 || text[2] != '/' {
				return URI{}, fmt.Errorf("uri: parse %q: %w", text, ErrInvalidFormat)
			}
		} else if err := parseAuthorityField(auth, &u); err != nil {
			return URI{}, err
		}
	}
	parsePathQueryFragment(text, i, &u)
	return u, nil
}

func indexAuthorityEnd(text string) int {
	for i := 2; i < len(text); i++ {
		c := text[i]
		if c == '/' || c == '?' || c == '#' {
			return i
		}
	}
	return len(text)
}

func parseAuthorityField(auth string, u *URI) error {
	userinfo, hostport, hasUser := splitAuthority(auth)
	if hasUser {
		parseUserinfo(userinfo, u)
		if hostport == "" {
			return nil
		}
	}
	return parseHostPort(hostport, u)
}

func splitAuthority(auth string) (string, string, bool) {
	idx := strings.LastIndexByte(auth, '@')
	if idx < 0 {
		return "", auth, false
	}
	return auth[:idx], auth[idx+1:], true
}

func parseUserinfo(info string, u *URI) {
	u.HasUser = true
	idx := strings.IndexByte(info, ':')
	if idx < 0 {
		u.User = Component{Text: info, Encoded: true}
		return
	}
	u.User = Component{Text: info[:idx], Encoded: true}
	if idx+1 < len(info) {
		u.Password = Component{Text: info[idx+1:], Encoded: true}
		u.HasPassword = true
	}
}

func parseHostPort(hp string, u *URI) error {
	if hp == "" || hp[0] == ']' {
		return fmt.Errorf("uri: authority %q: %w", hp, ErrInvalidFormat)
	}
	if hp[0] == '[' {
		return parseBracketHost(hp, u)
	}
	if idx := strings.LastIndexByte(hp, ':'); idx >= 0 {
		host := hp[:idx]
		if host == "" {
			return fmt.Errorf("uri: authority %q: %w", hp, ErrInvalidFormat)
		}
		port, err := parsePortNum(hp[idx+1:])
		if err != nil {
			return err
		}
		u.Host = Component{Text: host, Encoded: true}
		u.HasHost = true
		u.Port = port
		u.HasPort = true
		return checkHostLen(host)
	}
	u.Host = Component{Text: hp, Encoded: true}
	u.HasHost = true
	return checkHostLen(hp)
}

func parseBracketHost(hp string, u *URI) error {
	close := strings.LastIndexByte(hp, ']')
	if close < 0 {
		return fmt.Errorf("uri: authority %q: %w", hp, ErrInvalidFormat)
	}
	host := hp[:close+1]
	rest := hp[close+1:]
	if rest == "" {
		u.Host = Component{Text: host, Encoded: true}
		u.HasHost = true
		return checkHostLen(host)
	}
	if len(rest) < 2 || rest[0] != ':' {
		return fmt.Errorf("uri: authority %q: %w", hp, ErrInvalidFormat)
	}
	port, err := parsePortNum(rest[1:])
	if err != nil {
		return err
	}
	u.Host = Component{Text: host, Encoded: true}
	u.HasHost = true
	u.Port = port
	u.HasPort = true
	return checkHostLen(host)
}

func parsePortNum(s string) (uint16, error) {
	if s == "" {
		return 0, fmt.Errorf("uri: port %q: %w", s, ErrInvalidPort)
	}
	n := 0
	for i := 0; i < len(s); i++ {
		d := uint(s[i] - '0')
		if d > 9 {
			return 0, fmt.Errorf("uri: port %q: %w", s, ErrInvalidPort)
		}
		n = n*10 + int(d)
		if n > 65535 {
			return 0, fmt.Errorf("uri: port %q: %w", s, ErrInvalidPort)
		}
	}
	return uint16(n), nil
}

func checkHostLen(host string) error {
	if len(host) > maxHostLen {
		return fmt.Errorf("uri: host %q: %w", host, ErrInvalidHostName)
	}
	return nil
}

func parsePathQueryFragment(text string, start int, u *URI) {
	end := len(text)
	for i := start; i < len(text); i++ {
		c := text[i]
		if c == '?' || c == '#' {
			end = i
			break
		}
	}
	u.Path = Component{Text: text[start:end], Encoded: true}
	i := end
	if i < len(text) && text[i] == '?' {
		q := i + 1
		qend := len(text)
		for j := q; j < len(text); j++ {
			if text[j] == '#' {
				qend = j
				break
			}
		}
		u.Query = Component{Text: text[q:qend], Encoded: true}
		u.HasQuery = true
		i = qend
	}
	if i < len(text) && text[i] == '#' {
		u.Fragment = Component{Text: text[i+1:], Encoded: true}
		u.HasFragment = true
	}
}

func parseReference(s string) (URI, error) {
	if colon := schemeEnd(s); colon >= 0 {
		return parseAfterScheme(s[:colon], s[colon+1:])
	}
	return parseAfterScheme("", s)
}

func schemeEnd(s string) int {
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c == ':' {
			if isValidScheme(s[:i]) {
				return i
			}
			return -1
		}
		if c == '/' || c == '?' || c == '#' {
			return -1
		}
	}
	return -1
}

func (b URI) resolveParsed(r URI) URI {
	if r.Scheme != "" || r.HasAuthority || r.HasHost || r.HasUser || r.HasPassword || r.HasPort {
		scheme := b.Scheme
		if r.Scheme != "" {
			scheme = r.Scheme
		}
		return slashForAuthority(URI{
			Scheme:       scheme,
			User:         r.User,
			Password:     r.Password,
			Host:         r.Host,
			Port:         r.Port,
			Path:         Encoded(removeDotSegments(renderEncoded(r.Path, flagPath))),
			Query:        r.Query,
			Fragment:     r.Fragment,
			HasUser:      r.HasUser,
			HasPassword:  r.HasPassword,
			HasHost:      r.HasHost,
			HasPort:      r.HasPort,
			HasAuthority: r.HasAuthority,
			HasQuery:     r.HasQuery,
			HasFragment:  r.HasFragment,
		})
	}
	return slashForAuthority(b.resolveMerge(r))
}

func (b URI) resolveMerge(r URI) URI {
	var out URI
	out.Scheme = b.Scheme
	out.User = b.User
	out.Password = b.Password
	out.Host = b.Host
	out.Port = b.Port
	out.HasUser = b.HasUser
	out.HasPassword = b.HasPassword
	out.HasHost = b.HasHost
	out.HasPort = b.HasPort
	out.HasAuthority = b.HasAuthority
	if r.Path.Text == "" {
		out.Path = b.Path
		if r.HasQuery {
			out.Query = r.Query
			out.HasQuery = true
		} else {
			out.Query = b.Query
			out.HasQuery = b.HasQuery
		}
	} else if r.Path.Text[0] == '/' {
		out.Path = Encoded(removeDotSegments(renderEncoded(r.Path, flagPath)))
		out.Query = r.Query
		out.HasQuery = r.HasQuery
	} else {
		basePath := renderEncoded(b.Path, flagPath)
		if basePath == "" && (b.HasAuthority || b.HasHost || b.HasUser || b.HasPassword || b.HasPort) {
			basePath = "/"
		}
		out.Path = Encoded(mergePaths(basePath, renderEncoded(r.Path, flagPath)))
		out.Query = r.Query
		out.HasQuery = r.HasQuery
	}
	out.Fragment = r.Fragment
	out.HasFragment = r.HasFragment
	return out
}

func slashForAuthority(u URI) URI {
	if u.Path.Text == "" && (u.HasAuthority || u.HasHost || u.HasUser || u.HasPassword || u.HasPort) {
		u.Path = Encoded("/")
	}
	return u
}

func renderEncoded(c Component, mask uint8) string {
	if c.Encoded || c.Text == "" {
		return c.Text
	}
	if firstInvalid(c.Text, mask) < 0 {
		return c.Text
	}
	var stack [128]byte
	return string(appendEncoded(stack[:0], c.Text, mask))
}

func hasDotSegment[S ~string | ~[]byte](s S) bool {
	for i := 0; i < len(s); i++ {
		if s[i] == '.' && (i == 0 || s[i-1] == '/') {
			if i+1 == len(s) || s[i+1] == '/' {
				return true
			}
			if s[i+1] == '.' && (i+2 == len(s) || s[i+2] == '/') {
				return true
			}
		}
	}
	return false
}

func removeDotSegments(s string) string {
	if s == "" || !hasDotSegment(s) {
		return s
	}
	var stack [128]byte
	var buf []byte
	if len(s) <= len(stack) {
		buf = append(stack[:0], s...)
	} else {
		buf = []byte(s)
	}
	return removeDotSegmentsBuf(buf)
}

func removeDotSegmentsBuf(buf []byte) string {
	in := 0
	out := 0
	for in < len(buf) {
		if startsWithAt(buf, in, "./") {
			in += 2
			continue
		}
		if startsWithAt(buf, in, "../") {
			in += 3
			continue
		}
		if startsWithAt(buf, in, "/./") {
			in += 2
			continue
		}
		if equalsAt(buf, in, "/.") {
			in++
			buf[in] = '/'
			continue
		}
		if startsWithAt(buf, in, "/../") {
			in += 3
			out = popSegment(buf, out)
			continue
		}
		if equalsAt(buf, in, "/..") {
			in += 2
			buf[in] = '/'
			out = popSegment(buf, out)
			continue
		}
		if equalsAt(buf, in, ".") {
			in++
			continue
		}
		if equalsAt(buf, in, "..") {
			in += 2
			continue
		}
		for {
			buf[out] = buf[in]
			out++
			in++
			if in >= len(buf) || buf[in] == '/' {
				break
			}
		}
	}
	return string(buf[:out])
}

func mergePaths(base, rel string) string {
	if base == "" {
		return removeDotSegments(rel)
	}
	slash := strings.LastIndexByte(base, '/')
	if slash < 0 {
		return removeDotSegments(rel)
	}
	need := slash + 1 + len(rel)
	var stack [192]byte
	var merged []byte
	if need <= len(stack) {
		merged = stack[:0]
	} else {
		merged = make([]byte, 0, need)
	}
	merged = append(merged, base[:slash+1]...)
	merged = append(merged, rel...)
	if !hasDotSegment(merged) {
		return string(merged)
	}
	return removeDotSegmentsBuf(merged)
}

func startsWithAt(buf []byte, at int, s string) bool {
	if len(buf)-at < len(s) {
		return false
	}
	for i := 0; i < len(s); i++ {
		if buf[at+i] != s[i] {
			return false
		}
	}
	return true
}

func equalsAt(buf []byte, at int, s string) bool {
	if len(buf)-at != len(s) {
		return false
	}
	return startsWithAt(buf, at, s)
}

func popSegment(buf []byte, out int) int {
	for out > 0 {
		out--
		if buf[out] == '/' {
			break
		}
	}
	return out
}

func appendComponent(dst []byte, c Component, mask uint8) []byte {
	if c.Encoded || c.Text == "" {
		return append(dst, c.Text...)
	}
	return appendEncoded(dst, c.Text, mask)
}

func portDigits(p uint16) int {
	switch {
	case p < 10:
		return 1
	case p < 100:
		return 2
	case p < 1000:
		return 3
	case p < 10000:
		return 4
	default:
		return 5
	}
}

func appendPort(dst []byte, p uint16) []byte {
	if p < 10 {
		return append(dst, byte(p)+'0')
	}
	var buf [5]byte
	i := len(buf)
	v := p
	for v > 0 {
		i--
		buf[i] = byte(v%10) + '0'
		v /= 10
	}
	return append(dst, buf[i:]...)
}

const upperHex = "0123456789ABCDEF"

func firstInvalid(s string, mask uint8) int {
	for i := 0; i < len(s); i++ {
		if uriCharMask[s[i]]&mask == 0 {
			return i
		}
	}
	return -1
}

func appendEncoded(dst []byte, s string, mask uint8) []byte {
	bad := firstInvalid(s, mask)
	if bad < 0 {
		return append(dst, s...)
	}
	dst = append(dst, s[:bad]...)
	c0 := s[bad]
	dst = append(dst, '%', upperHex[c0>>4], upperHex[c0&15])
	start := bad + 1
	for i := start; i < len(s); i++ {
		if uriCharMask[s[i]]&mask != 0 {
			continue
		}
		dst = append(dst, s[start:i]...)
		c := s[i]
		dst = append(dst, '%', upperHex[c>>4], upperHex[c&15])
		start = i + 1
	}
	return append(dst, s[start:]...)
}

func appendDecoded(dst []byte, s string) []byte {
	if dst == nil && len(s) > 0 {
		dst = make([]byte, 0, len(s))
	}
	for len(s) > 0 {
		pct := strings.IndexByte(s, '%')
		if pct < 0 {
			return append(dst, s...)
		}
		dst = append(dst, s[:pct]...)
		if pct+2 >= len(s) {
			return append(dst, s[pct:]...)
		}
		hi := uriHexTable[s[pct+1]]
		lo := uriHexTable[s[pct+2]]
		if (hi|lo)&0xf0 != 0 {
			dst = append(dst, '%')
			s = s[pct+1:]
			continue
		}
		dst = append(dst, hi<<4|lo)
		s = s[pct+3:]
	}
	return dst
}

func isValidScheme(s string) bool {
	if s == "" || uriCharMask[s[0]]&flagSchemeStart == 0 {
		return false
	}
	for i := 1; i < len(s); i++ {
		if uriCharMask[s[i]]&flagSchemeCont == 0 {
			return false
		}
	}
	return true
}
