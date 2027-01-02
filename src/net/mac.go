// Copyright 2011 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package net

import "internal/bytealg"

const hexDigit = "0123456789abcdef"

// A HardwareAddr represents a physical hardware address.
type HardwareAddr []byte

func (a HardwareAddr) String() string {
	if len(a) == 0 {
		return ""
	}
	buf := make([]byte, 0, len(a)*3-1)
	for i, b := range a {
		if i > 0 {
			buf = append(buf, ':')
		}
		buf = append(buf, hexDigit[b>>4])
		buf = append(buf, hexDigit[b&0xF])
	}
	return string(buf)
}

// ParseMAC parses s as an IEEE 802 MAC-48, EUI-48, EUI-64, or a 20-octet
// IP over InfiniBand link-layer address using one of the following formats:
//
//	00:00:5e:00:53:01
//	02:00:5e:10:00:00:00:01
//	00:00:00:00:fe:80:00:00:00:00:00:00:02:00:5e:10:00:00:00:01
//	00-00-5e-00-53-01
//	02-00-5e-10-00-00-00-01
//	00-00-00-00-fe-80-00-00-00-00-00-00-02-00-5e-10-00-00-00-01
//	0000.5e00.5301
//	0200.5e10.0000.0001
//	0000.0000.fe80.0000.0000.0000.0200.5e10.0000.0001
//	00005e005301
func ParseMAC(s string) (hw HardwareAddr, err error) {
	if len(s) < 12 {
		goto error
	}

	if s[2] == ':' || s[2] == '-' {
		if (len(s)+1)%3 != 0 {
			goto error
		}
		n := (len(s) + 1) / 3
		if n != 6 && n != 8 && n != 20 {
			goto error
		}
		hw = make(HardwareAddr, n)
		for x, i := 0, 0; i < n; i++ {
			var ok bool
			if hw[i], ok = xtoi2(s[x:], s[2]); !ok {
				goto error
			}
			x += 3
		}
	} else if s[4] == '.' {
		if (len(s)+1)%5 != 0 {
			goto error
		}
		n := 2 * (len(s) + 1) / 5
		if n != 6 && n != 8 && n != 20 {
			goto error
		}
		hw = make(HardwareAddr, n)
		for x, i := 0, 0; i < n; i += 2 {
			var ok bool
			if hw[i], ok = xtoi2(s[x:x+2], 0); !ok {
				goto error
			}
			if hw[i+1], ok = xtoi2(s[x+2:], s[4]); !ok {
				goto error
			}
			x += 5
		}
	} else {
		if len(s)%2 != 0 {
			goto error
		}

		n := len(s) / 2
		if n != 6 && n != 8 && n != 20 {
			goto error
		}

		hw = make(HardwareAddr, len(s)/2)
		for x, i := 0, 0; i < n; i++ {
			var ok bool
			if hw[i], ok = xtoi2(s[x:x+2], 0); !ok {
				goto error
			}
			x += 2
		}
	}
	return hw, nil

error:
	return nil, &AddrError{Err: "invalid MAC address", Addr: s}
}

// MarshalText implements the [encoding.TextMarshaler] interface.
// With 'GODEBUG=netmarshal=1', default starting in Go 1.30, the output
// is the same as [HardwareAddr.String].
// With 'GODEBUG=netmarshal=0', default in Go 1.28, the output
// is the base64 encoding of underlying bytes.
// When len(a) is zero, it returns an empty slice.
// Invalid HardwareAddr values are always encoded as base64 strings
// with no error.
func (a HardwareAddr) MarshalText() ([]byte, error) {
	// For backward compatibility, marshal as plain []byte.
	if netmarshalOld() {
		return base64Encode(a), nil
	}

	switch len(a) {
	case 0, 6, 8, 20:
		return []byte(a.String()), nil
	default:
		// ParseMAC only accepts 6, 8, or 20 byte addresses,
		// so for backward compatibility fall back to the old
		// marshaling for any other length.
		return base64Encode(a), nil
	}
}

// UnmarshalText implements the [encoding.TextUnmarshaler] interface.
// See [ParseMAC] for supported formats, except that an empty slice
// returns nil, and, for backwards compatibility, UnmarshalText treats
// a string with no colon, dash, or dot delimiters to be the base64
// encoding of the underlying HardwareAddr bytes,
// See [HardwareAddr.MarshalText] for details.
func (a *HardwareAddr) UnmarshalText(text []byte) error {
	switch {
	case len(text) == 0:
		*a = nil
		return nil
	case len(text) > 2 && text[2] == ':': // the normal case, for speed
	case bytealg.IndexByte(text, ':') >= 0:
	case bytealg.IndexByte(text, '-') >= 0:
	case bytealg.IndexByte(text, '.') >= 0:
	default:
		// No delimiters; try base64.
		dst := make([]byte, len(text)/4*3)
		n, ok := base64Decode(dst, text)
		if ok {
			*a = HardwareAddr(dst[:n])
			return nil
		}
	}

	hw, err := ParseMAC(string(text))
	if err == nil {
		*a = hw
		return nil
	}
	return err
}
