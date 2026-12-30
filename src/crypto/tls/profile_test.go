// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package tls

import (
	"context"
	"crypto/internal/boring"
	"crypto/tls/internal/fips140tls"
	"os"
	"slices"
	"strings"
	"testing"
)

func requireModernHybridGroups(t *testing.T) {
	t.Helper()
	if boring.Enabled && fips140tls.Required() {
		t.Skip("BoringCrypto's FIPS mode does not allow the modern profile's hybrid groups")
	}
}

func TestTLSProfileModern(t *testing.T) {
	requireModernHybridGroups(t)
	// Rollbacks of the default key exchange choices don't change this profile.
	t.Setenv("GODEBUG", os.Getenv("GODEBUG")+",tlsmlkem=0,tlssecpmlkem=0")
	client := testConfigClient()
	client.Profile = ProfileModern
	groups := []CurveID{X25519MLKEM768, SecP256r1MLKEM768, SecP384r1MLKEM1024}
	if got := client.curvePreferences(VersionTLS13); !slices.Equal(got, groups) {
		t.Errorf("supported groups = %v, want %v", got, groups)
	}
	if got := client.supportedVersions(roleClient, false); !slices.Equal(got, []uint16{VersionTLS13}) {
		t.Errorf("supported versions = %x, want only TLS 1.3", got)
	}
	server := testConfigServer()
	server.Profile = ProfileModern
	serverState, clientState, err := testHandshake(t, client.Clone(), server.Clone())
	if err != nil {
		t.Fatal(err)
	}
	for _, state := range []ConnectionState{serverState, clientState} {
		if state.Version != VersionTLS13 {
			t.Errorf("negotiated %s, want TLS 1.3", VersionName(state.Version))
		}
		if !slices.Contains(groups, state.CurveID) {
			t.Errorf("negotiated key exchange %s, want a hybrid group", state.CurveID)
		}
	}
}

func TestTLSProfileConfigurationErrors(t *testing.T) {
	tests := []struct {
		name   string
		change func(*Config)
		want   string
	}{
		{"CipherSuites", func(c *Config) { c.CipherSuites = []uint16{} }, "CipherSuites"},
		{"MinVersion", func(c *Config) { c.MinVersion = VersionTLS13 }, "MinVersion"},
		{"MaxVersion", func(c *Config) { c.MaxVersion = VersionTLS13 }, "MaxVersion"},
		{"CurvePreferences", func(c *Config) { c.CurvePreferences = []CurveID{} }, "CurvePreferences"},
		{"Renegotiation", func(c *Config) { c.Renegotiation = RenegotiateOnceAsClient }, "Renegotiation"},
		{"UnknownProfile", func(c *Config) { c.Profile = "Unknown" }, "unknown profile"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			config := &Config{Profile: ProfileModern}
			tt.change(config)
			// No transport is needed to report a local configuration error.
			for _, conn := range []*Conn{Client(nil, config), Server(nil, config)} {
				if err := conn.Handshake(); err == nil || !strings.Contains(err.Error(), tt.want) {
					t.Errorf("Handshake() = %v, want configuration error containing %q", err, tt.want)
				}
			}
		})
	}
}

func TestTLSProfileModernClientAuthResumption(t *testing.T) {
	requireModernHybridGroups(t)
	for _, custom := range []bool{false, true} {
		name := "built-in"
		if custom {
			name = "custom"
		}
		t.Run(name, func(t *testing.T) {
			client := testConfigClient()
			client.Profile = ProfileModern
			client.ClientSessionCache = NewLRUClientSessionCache(1)
			server := testConfigServer()
			server.Profile = ProfileModern
			server.ClientAuth = RequireAndVerifyClientCert
			if custom {
				server.WrapSession = server.EncryptTicket
				server.UnwrapSession = server.DecryptTicket
			}

			first, _, err := testHandshake(t, client, server)
			if err != nil {
				t.Fatal(err)
			}
			if first.DidResume || len(first.VerifiedChains) == 0 {
				t.Fatal("first handshake did not establish fresh client authentication")
			}

			if _, got := client.ClientSessionCache.Get(client.ServerName); got != custom {
				t.Errorf("session ticket cached = %t, want %t", got, custom)
			}

			second, _, err := testHandshake(t, client, server)
			if err != nil {
				t.Fatal(err)
			}
			if second.DidResume != custom {
				t.Errorf("second handshake DidResume = %t, want %t", second.DidResume, custom)
			}
		})
	}
}

func TestTLSProfileModernQUIC(t *testing.T) {
	requireModernHybridGroups(t)
	clientConfig := testConfigClient()
	clientConfig.Profile = ProfileModern
	serverConfig := testConfigServer()
	serverConfig.Profile = ProfileModern

	client := newTestQUICClient(t, &QUICConfig{TLSConfig: clientConfig})
	client.conn.SetTransportParameters(nil)
	server := newTestQUICServer(t, &QUICConfig{TLSConfig: serverConfig})
	server.conn.SetTransportParameters(nil)

	if err := runTestQUICConnection(t.Context(), client, server, nil); err != nil {
		t.Fatal(err)
	}
	if got := client.conn.ConnectionState().Version; got != VersionTLS13 {
		t.Errorf("negotiated %s, want TLS 1.3", VersionName(got))
	}

	invalid := QUICClient(&QUICConfig{TLSConfig: &Config{
		Profile: ProfileModern, MinVersion: VersionTLS13,
	}})
	if err := invalid.Start(context.Background()); err == nil || !strings.Contains(err.Error(), "MinVersion") {
		t.Errorf("Start() = %v, want MinVersion configuration error", err)
	}
}

func TestTLSProfileModernSelectedConfig(t *testing.T) {
	server := testConfigServer()
	selected := testConfigServer()
	selected.Profile = ProfileModern
	selected.MinVersion = VersionTLS13
	server.GetConfigForClient = func(*ClientHelloInfo) (*Config, error) {
		return selected, nil
	}
	if _, _, err := testHandshake(t, testConfigClient(), server); err == nil || !strings.Contains(err.Error(), "MinVersion") {
		t.Errorf("Handshake() = %v, want MinVersion configuration error", err)
	}
}

func TestTLSProfileModernRejectsBuiltInClientAuthTickets(t *testing.T) {
	requireModernHybridGroups(t)
	client := testConfigClient()
	client.Profile = ProfileModern
	client.ClientSessionCache = NewLRUClientSessionCache(1)
	server := testConfigServer()
	server.ClientAuth = RequireAndVerifyClientCert

	if _, _, err := testHandshake(t, client, server); err != nil {
		t.Fatal(err)
	}
	if _, ok := client.ClientSessionCache.Get(client.ServerName); !ok {
		t.Fatal("default server did not establish a cached session")
	}
	modern := server.Clone()
	modern.Profile = ProfileModern
	state, _, err := testHandshake(t, client, modern)
	if err != nil {
		t.Fatal(err)
	}
	if state.DidResume || len(state.VerifiedChains) == 0 {
		t.Fatal("modern server did not perform fresh client authentication")
	}
}
