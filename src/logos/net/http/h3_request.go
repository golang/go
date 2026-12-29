// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package http

import (
	"errors"
	stdhttp "net/http"
	"net/netip"
	"net/url"
	"strconv"
	"strings"

	"golang.org/x/net/http/httpguts"
)

var errH3MalformedMessage = errors.New("http3: malformed message")

type h3MessageError string

func (e h3MessageError) Error() string {
	return errH3MalformedMessage.Error() + ": " + string(e)
}

func (e h3MessageError) Unwrap() error {
	return errH3MalformedMessage
}

const (
	h3Method = iota
	h3Scheme
	h3Authority
	h3Path
	h3Protocol
	h3PseudoCount
)

type h3RequestFields struct {
	pseudo [h3PseudoCount]string
	seen   uint8
	header stdhttp.Header
	strs   []string
}

// decodeH3Request borrows strings from block. The returned strings keep its
// storage live; callers must not modify or reuse block while any are in use.
func decodeH3Request(block []byte, maxFieldSectionSize uint64) (*stdhttp.Request, error) {
	var fieldBuffer [16]h3Field
	fields, err := decodeH3Fields(fieldBuffer[:0], block, maxFieldSectionSize)
	if err != nil {
		return nil, err
	}
	regCount := 0
	for i := range fields {
		if len(fields[i].name) == 0 || fields[i].name[0] != ':' {
			regCount++
		}
	}
	var header stdhttp.Header
	var strs []string
	if regCount > 0 {
		header = make(stdhttp.Header, regCount)
		strs = make([]string, regCount)
	} else {
		header = make(stdhttp.Header)
	}
	request := h3RequestFields{header: header, strs: strs}
	for _, field := range fields {
		if err := validateH3RequestField(field); err != nil {
			return nil, err
		}
		if err := request.add(field); err != nil {
			return nil, err
		}
	}
	return request.request()
}

// decodeH3Trailers borrows strings under the same ownership rule as decodeH3Request.
func decodeH3Trailers(block []byte, maxFieldSectionSize uint64) (stdhttp.Header, error) {
	var fieldBuffer [8]h3Field
	fields, err := decodeH3Fields(fieldBuffer[:0], block, maxFieldSectionSize)
	if err != nil {
		return nil, err
	}
	trailer := make(stdhttp.Header, len(fields))
	var strs []string
	if len(fields) > 0 {
		strs = make([]string, len(fields))
	}
	for _, field := range fields {
		if err := validateH3RequestField(field); err != nil {
			return nil, err
		}
		name, err := h3RequestTrailerName(field.name)
		if err != nil {
			return nil, err
		}
		if existing := trailer[name]; len(existing) == 0 && len(strs) > 0 {
			s := strs[:1:1]
			s[0] = field.value
			strs = strs[1:]
			trailer[name] = s
		} else {
			trailer[name] = append(existing, field.value)
		}
	}
	return trailer, nil
}

func validateH3RequestField(field h3Field) error {
	name := field.name
	if len(name) > 0 && name[0] == ':' {
		name = name[1:]
	}
	if len(name) == 0 {
		return h3MessageError("invalid field name")
	}
	for i := range len(name) {
		if h3CharClass[name[i]]&h3CharLowerToken == 0 {
			return h3MessageError("invalid field name")
		}
	}
	if h3HasEdgeOWS(field.value) || !h3ValidFieldValue(field.value) {
		return h3MessageError("invalid field value")
	}
	return nil
}

func (f *h3RequestFields) has(index int) bool {
	return f.seen&(1<<index) != 0
}

func (f *h3RequestFields) addPseudo(field h3Field) error {
	if len(f.header) != 0 {
		return h3MessageError("pseudo-header after regular field")
	}
	var index int
	switch field.name {
	case ":method":
		index = h3Method
	case ":scheme":
		index = h3Scheme
	case ":authority":
		index = h3Authority
	case ":path":
		index = h3Path
	case ":protocol":
		index = h3Protocol
	default:
		return h3MessageError("unknown request pseudo-header")
	}
	if f.has(index) {
		return h3MessageError("duplicate request pseudo-header")
	}
	f.seen |= 1 << index
	f.pseudo[index] = field.value
	return nil
}

func (f *h3RequestFields) add(field h3Field) error {
	if len(field.name) > 0 && field.name[0] == ':' {
		return f.addPseudo(field)
	}
	name := h3CanonicalHeaderKey(field.name)
	if h3RequestConnectionField(name) {
		return h3MessageError("connection-specific field")
	}
	if name == "Te" && !h3TETrailers(field.value) {
		return h3MessageError("TE must contain only trailers")
	}
	if existing := f.header[name]; len(existing) == 0 && len(f.strs) > 0 {
		s := f.strs[:1:1]
		s[0] = field.value
		f.strs = f.strs[1:]
		f.header[name] = s
	} else {
		f.header[name] = append(existing, field.value)
	}
	return nil
}

func h3TETrailers(value string) bool {
	found := false
	for part := range strings.SplitSeq(value, ",") {
		token := h3TrimOWS(part)
		if token == "" {
			continue
		}
		if len(token) != len("trailers") || !strings.EqualFold(token, "trailers") {
			return false
		}
		found = true
	}
	return found
}

func h3RequestConnectionField(canonicalName string) bool {
	switch canonicalName {
	case "Connection", "Keep-Alive", "Proxy-Connection", "Transfer-Encoding", "Upgrade":
		return true
	}
	return false
}

func (f *h3RequestFields) request() (*stdhttp.Request, error) {
	method := f.pseudo[h3Method]
	if !h3ValidToken(method) {
		return nil, h3MessageError("invalid :method")
	}
	authority, err := f.authority()
	if err != nil {
		return nil, err
	}
	target, requestURI, err := f.target(authority)
	if err != nil {
		return nil, err
	}
	length, err := h3RequestContentLength(f.header)
	if err != nil {
		return nil, err
	}
	trailer, err := h3RequestAnnouncedTrailers(f.header)
	if err != nil {
		return nil, err
	}
	delete(f.header, "Host")
	if cookies := f.header["Cookie"]; len(cookies) > 1 {
		cookies[0] = strings.Join(cookies, "; ")
		clear(cookies[1:])
		f.header["Cookie"] = cookies[:1:1]
	}
	if f.has(h3Protocol) {
		f.header[":protocol"] = []string{f.pseudo[h3Protocol]}
	}
	return &stdhttp.Request{
		Method:        method,
		URL:           target,
		Proto:         "HTTP/3.0",
		ProtoMajor:    3,
		Header:        f.header,
		ContentLength: length,
		Host:          authority,
		RequestURI:    requestURI,
		Trailer:       trailer,
	}, nil
}

func (f *h3RequestFields) authority() (string, error) {
	authority := f.pseudo[h3Authority]
	hosts := f.header["Host"]
	if len(hosts) > 1 {
		return "", h3MessageError("multiple Host fields")
	}
	connect := f.pseudo[h3Method] == stdhttp.MethodConnect
	if len(hosts) == 1 {
		host := hosts[0]
		if host == "" || f.has(h3Authority) && host != authority {
			return "", h3MessageError("invalid Host or mismatch with :authority")
		}
		if !f.has(h3Authority) && !connect {
			authority = host
		}
	}
	if authority == "" {
		return "", h3MessageError("missing authority")
	}
	port, err := h3AuthorityPort(authority)
	if err != nil {
		return "", err
	}
	if connect && !f.has(h3Protocol) && port == "" {
		return "", h3MessageError("CONNECT authority lacks port")
	}
	return authority, nil
}

func h3AuthorityPort(authority string) (string, error) {
	if len(authority) == 0 || authority[0] != '[' {
		host, port, _ := strings.Cut(authority, ":")
		if host == "" || !validH3URIMask(host, h3CharURIHost) {
			return "", h3MessageError("invalid authority host")
		}
		if port != "" && !validH3Port(port) {
			return "", h3MessageError("invalid authority port")
		}
		return port, nil
	}
	literal, suffix, closed := strings.Cut(authority[1:], "]")
	if !closed || !validH3IPLiteral(literal) {
		return "", h3MessageError("invalid authority IP literal")
	}
	if suffix == "" {
		return "", nil
	}
	port, hasPort := strings.CutPrefix(suffix, ":")
	if !hasPort || port != "" && !validH3Port(port) {
		return "", h3MessageError("invalid authority port")
	}
	return port, nil
}

func validH3Port(port string) bool {
	if len(port) == 0 {
		return false
	}
	var v uint32
	for i := range len(port) {
		d := port[i] - '0'
		if d > 9 {
			return false
		}
		v = v*10 + uint32(d)
		if v > 65535 {
			return false
		}
	}
	return true
}

func validH3IPLiteral(literal string) bool {
	if strings.IndexByte(literal, '%') >= 0 {
		return false
	}
	if len(literal) != 0 && literal[0]|0x20 == 'v' {
		version, addr, found := strings.Cut(literal[1:], ".")
		if !found || version == "" || addr == "" {
			return false
		}
		for i := range len(addr) {
			c := addr[i]
			if h3CharClass[c]&h3CharURIHost == 0 && c != ':' {
				return false
			}
		}
		for i := range len(version) {
			if h3CharClass[version[i]]&h3CharHex == 0 {
				return false
			}
		}
		return true
	}
	ip, err := netip.ParseAddr(literal)
	return err == nil && ip.Is6()
}

func (f *h3RequestFields) target(authority string) (*url.URL, string, error) {
	method := f.pseudo[h3Method]
	if f.has(h3Protocol) {
		if method != stdhttp.MethodConnect || !h3ValidToken(f.pseudo[h3Protocol]) {
			return nil, "", h3MessageError("invalid :protocol")
		}
	} else if method == stdhttp.MethodConnect {
		if f.has(h3Scheme) || f.has(h3Path) {
			return nil, "", h3MessageError("CONNECT must omit :scheme and :path")
		}
		return &url.URL{Host: authority}, authority, nil
	}
	if !validH3Scheme(f.pseudo[h3Scheme]) {
		return nil, "", h3MessageError("invalid :scheme")
	}
	path := f.pseudo[h3Path]
	if method == stdhttp.MethodOptions && path == "*" {
		return &url.URL{Path: "*"}, path, nil
	}
	if len(path) == 0 || path[0] != '/' {
		return nil, "", h3MessageError("invalid :path")
	}
	needsParse, ok := scanH3URIPath(path)
	if !ok {
		return nil, "", h3MessageError("invalid :path")
	}
	if !needsParse && (len(path) == 1 || path[1] != '/') {
		if p, q, hasQuery := strings.Cut(path, "?"); hasQuery {
			if q == "" {
				return &url.URL{Path: p, ForceQuery: true}, path, nil
			}
			return &url.URL{Path: p, RawQuery: q}, path, nil
		}
		return &url.URL{Path: path}, path, nil
	}
	target, err := url.ParseRequestURI(path)
	if err != nil {
		return nil, "", h3MessageError("invalid :path")
	}
	return target, path, nil
}

func validH3Scheme(scheme string) bool {
	if len(scheme) == 0 || h3CharClass[scheme[0]]&h3CharAlpha == 0 {
		return false
	}
	for i := 1; i < len(scheme); i++ {
		if h3CharClass[scheme[i]]&h3CharScheme == 0 {
			return false
		}
	}
	return true
}

func validH3URIMask(value string, mask uint8) bool {
	for i := 0; i < len(value); i++ {
		c := value[i]
		if h3CharClass[c]&mask != 0 {
			continue
		}
		if c != '%' || len(value)-i < 3 || h3CharClass[value[i+1]]&h3CharHex == 0 || h3CharClass[value[i+2]]&h3CharHex == 0 {
			return false
		}
		i += 2
	}
	return true
}

func scanH3URIPath(path string) (needsParse, ok bool) {
	inQuery := false
	for i := 0; i < len(path); i++ {
		c := path[i]
		if h3CharClass[c]&h3CharURIPath != 0 {
			if c == '?' {
				inQuery = true
			} else if !inQuery && (c == '!' || c >= '\'' && c <= '*') {
				// net/url escapes RFC 2396 mark bytes ! ' ( ) * in setPath and sets RawPath.
				needsParse = true
			}
			continue
		}
		if c != '%' || len(path)-i < 3 || h3CharClass[path[i+1]]&h3CharHex == 0 || h3CharClass[path[i+2]]&h3CharHex == 0 {
			return false, false
		}
		needsParse = true
		i += 2
	}
	return needsParse, true
}

func h3RequestContentLength(header stdhttp.Header) (int64, error) {
	values := header["Content-Length"]
	if len(values) == 0 {
		return -1, nil
	}
	length := int64(-1)
	var first string
	for _, value := range values {
		for part := range strings.SplitSeq(value, ",") {
			digits := h3TrimOWS(part)
			n, err := strconv.ParseUint(digits, 10, 63)
			if err != nil {
				return 0, h3MessageError("invalid Content-Length")
			}
			if length == -1 {
				first, length = digits, int64(n)
			} else if uint64(length) != n {
				return 0, h3MessageError("conflicting Content-Length fields")
			}
		}
	}
	values[0] = first
	clear(values[1:])
	header["Content-Length"] = values[:1:1]
	return length, nil
}

func h3RequestAnnouncedTrailers(header stdhttp.Header) (stdhttp.Header, error) {
	values := header["Trailer"]
	if len(values) == 0 {
		return nil, nil
	}
	var trailer stdhttp.Header
	for _, value := range values {
		for part := range strings.SplitSeq(value, ",") {
			name := h3TrimOWS(part)
			if name == "" {
				continue
			}
			canonical, err := h3RequestTrailerName(name)
			if err != nil {
				return nil, err
			}
			if trailer == nil {
				trailer = make(stdhttp.Header)
			}
			trailer[canonical] = nil
		}
	}
	delete(header, "Trailer")
	return trailer, nil
}

func h3RequestTrailerName(name string) (string, error) {
	if !h3ValidToken(name) {
		return "", h3MessageError("invalid trailer name")
	}
	canonical := h3CanonicalHeaderKey(name)
	if h3RequestConnectionField(canonical) || !httpguts.ValidTrailerHeader(canonical) {
		return "", h3MessageError("prohibited trailer field")
	}
	return canonical, nil
}
