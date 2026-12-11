// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package tls

import "fmt"

// A Profile is a predefined set of TLS settings designed to achieve a
// security, interoperability, or compliance goal.
type Profile string

// ProfileModern provides stronger security than the default. It requires
// TLS 1.3 and a hybrid post-quantum key exchange. A server using this profile
// only issues and accepts session tickets for client-authenticated sessions
// through [Config.WrapSession] and [Config.UnwrapSession], respectively.
const ProfileModern Profile = "Modern"

func (c *Config) validateProfile() error {
	if c == nil || c.Profile == "" {
		return nil
	}
	if c.Profile != ProfileModern {
		return fmt.Errorf("tls: unknown profile %q", c.Profile)
	}
	var field string
	switch {
	case c.CipherSuites != nil:
		field = "CipherSuites"
	case c.MinVersion != 0:
		field = "MinVersion"
	case c.MaxVersion != 0:
		field = "MaxVersion"
	case c.CurvePreferences != nil:
		field = "CurvePreferences"
	case c.Renegotiation != RenegotiateNever:
		field = "Renegotiation"
	default:
		return nil
	}
	return fmt.Errorf("tls: %s must be unset when Profile is set", field)
}
