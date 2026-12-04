// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package tls

import (
	"bytes"
	"context"
	"crypto"
	"crypto/ecdh"
	"crypto/elliptic"
	"crypto/hpke"
	"crypto/tls/internal/fips140tls"
	"crypto/x509"
	"errors"
	"fmt"
	"internal/testenv"
	"io"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"golang.org/x/crypto/cryptobyte"
)

func setPolicy(t *testing.T, kex, auth string) {
	t.Helper()
	if kex != "all" && kex != "no256ecc" && kex != "pq" {
		t.Fatalf("unknown policy %q", kex)
	}
	// tlsauth=pq is refused at startup without ML-DSA.
	if auth != "all" && auth != "no256ecc" {
		t.Fatalf("unknown policy %q", auth)
	}
	oldKex, oldAuth := kexPolicy, authPolicy
	kexPolicy, authPolicy = kex, auth
	t.Cleanup(func() { kexPolicy, authPolicy = oldKex, oldAuth })
}

func policyTestCert(der []byte, key crypto.PrivateKey) Certificate {
	leaf, err := x509.ParseCertificate(der)
	if err != nil {
		panic(err)
	}
	return Certificate{Certificate: [][]byte{der}, PrivateKey: key, Leaf: leaf}
}

var (
	testRSA2048Cert   = policyTestCert(testRSA2048Certificate, testRSA2048PrivateKey)
	testECDSAP256Cert = policyTestCert(testP256Certificate, testP256PrivateKey)
	testEd25519Cert   = policyTestCert(testEd25519Certificate, testEd25519PrivateKey)
)

func newECDSAP384Cert(t *testing.T) Certificate {
	c := fipsCert(t, "P384", fipsECDSAKey(t, elliptic.P384()), nil, fipsCertLeaf|fipsCertFIPSOK)
	return Certificate{Certificate: [][]byte{c.der}, PrivateKey: c.key, Leaf: c.cert}
}

// policyHandshake is testHandshake, except that it returns the error of a
// TLS 1.3 client that learns its certificate was rejected, rather than
// failing the test.
func policyHandshake(t *testing.T, clientConfig, serverConfig *Config) (serverState, clientState ConnectionState, err error) {
	const sentinel = "SENTINEL\n"
	c, s := localPipe(t)
	errChan := make(chan error, 1)
	go func() {
		cli := Client(c, clientConfig)
		err := cli.Handshake()
		if err != nil {
			errChan <- fmt.Errorf("client: %v", err)
			c.Close()
			return
		}
		clientState = cli.ConnectionState()
		buf, err := io.ReadAll(cli)
		if err != nil {
			if serverConfig.ClientAuth != NoClientCert && clientState.Version == VersionTLS13 {
				// In TLS 1.3, client certificates are sent after the server's
				// handshake has completed, and the client only learns about it
				// reading the alert after the handshake.
				errChan <- fmt.Errorf("client (from Read): %v", err)
				c.Close()
				return
			} else {
				t.Errorf("failed to call cli.Read: %v", err)
			}
		}
		defer func() { errChan <- nil }()
		if got := string(buf); got != sentinel {
			t.Errorf("read %q from TLS connection, but expected %q", got, sentinel)
		}
		// We discard the error because after ReadAll returns the server must
		// have already closed the connection. Sending data (the closeNotify
		// alert) can cause a reset, that will make Close return an error.
		cli.Close()
	}()
	server := Server(s, serverConfig)
	err = server.Handshake()
	if err == nil {
		serverState = server.ConnectionState()
		if _, err := io.WriteString(server, sentinel); err != nil {
			t.Errorf("failed to call server.Write: %v", err)
		}
		if err := server.Close(); err != nil {
			t.Errorf("failed to call server.Close: %v", err)
		}
	} else {
		err = fmt.Errorf("server: %v", err)
		s.Close()
	}
	err = errors.Join(err, <-errChan)
	return
}

func TestPolicyCurves(t *testing.T) {
	all := []CurveID{X25519MLKEM768, SecP256r1MLKEM768, SecP384r1MLKEM1024,
		CurveP384, CurveP521, X25519, CurveP256}
	tests := []struct {
		kex, auth string
		version   uint16
		want      []CurveID
	}{
		{"all", "all", VersionTLS13, all},
		{"no256ecc", "all", VersionTLS13, []CurveID{X25519MLKEM768, SecP256r1MLKEM768,
			SecP384r1MLKEM1024, CurveP384, CurveP521}},
		{"no256ecc", "all", VersionTLS12, []CurveID{CurveP384, CurveP521}},
		{"pq", "all", VersionTLS13, []CurveID{X25519MLKEM768, SecP256r1MLKEM768,
			SecP384r1MLKEM1024}},
		{"pq", "all", VersionTLS12, []CurveID{}},
	}
	for _, test := range tests {
		t.Run(fmt.Sprintf("tlskex=%s/tlsauth=%s/%s", test.kex, test.auth, VersionName(test.version)), func(t *testing.T) {
			setPolicy(t, test.kex, test.auth)
			want := slices.DeleteFunc(slices.Clone(test.want), func(c CurveID) bool {
				return fips140tls.Required() && c == X25519
			})
			// The policy is a filter, so it applies to CurvePreferences, too.
			config := &Config{CurvePreferences: all}
			if got := config.curvePreferences(test.version); !slices.Equal(got, want) {
				t.Errorf("got curves %v, want %v", got, want)
			}
		})
	}
}

func TestPolicySignatureAlgorithms(t *testing.T) {
	if fips140tls.Required() {
		t.Skip("the lists are different in TLS FIPS mode")
	}
	tls13 := []SignatureScheme{PSSWithSHA256, ECDSAWithP256AndSHA256,
		Ed25519, PSSWithSHA384, PSSWithSHA512, ECDSAWithP384AndSHA384, ECDSAWithP521AndSHA512}
	tls12 := []SignatureScheme{PSSWithSHA256, ECDSAWithP256AndSHA256, Ed25519, PSSWithSHA384,
		PSSWithSHA512, PKCS1WithSHA256, PKCS1WithSHA384, PKCS1WithSHA512,
		ECDSAWithP384AndSHA384, ECDSAWithP521AndSHA512}
	tests := []struct {
		kex, auth string
		version   uint16
		want      []SignatureScheme
	}{
		{"all", "all", VersionTLS13, tls13},
		{"all", "all", VersionTLS12, tls12},
		{"all", "no256ecc", VersionTLS13, []SignatureScheme{PSSWithSHA256,
			PSSWithSHA384, PSSWithSHA512, ECDSAWithP384AndSHA384, ECDSAWithP521AndSHA512}},
		// Before TLS 1.3, ECDSAWithP256AndSHA256 is not tied to P-256.
		{"all", "no256ecc", VersionTLS12, []SignatureScheme{PSSWithSHA256, ECDSAWithP256AndSHA256,
			PSSWithSHA384, PSSWithSHA512, PKCS1WithSHA256, PKCS1WithSHA384, PKCS1WithSHA512,
			ECDSAWithP384AndSHA384, ECDSAWithP521AndSHA512}},
		// tlskex does not affect authentication.
		{"pq", "all", VersionTLS13, tls13},
	}
	for _, test := range tests {
		t.Run(fmt.Sprintf("tlskex=%s/tlsauth=%s/%s", test.kex, test.auth, VersionName(test.version)), func(t *testing.T) {
			setPolicy(t, test.kex, test.auth)
			if got := supportedSignatureAlgorithms(test.version); !slices.Equal(got, test.want) {
				t.Errorf("got signature algorithms %v, want %v", got, test.want)
			}
		})
	}

	// A P-384 key can sign with ECDSAWithP256AndSHA256 in TLS 1.2.
	setPolicy(t, "all", "no256ecc")
	sigAlgs := []SignatureScheme{ECDSAWithP256AndSHA256}
	testECDSAP384Cert := newECDSAP384Cert(t)
	if got, err := selectSignatureScheme(VersionTLS12, &testECDSAP384Cert, sigAlgs); err != nil || got != ECDSAWithP256AndSHA256 {
		t.Errorf("selected %v, %v for a P-384 key in TLS 1.2, want ECDSAWithP256AndSHA256", got, err)
	}

	// SHA-1 is left to the tlssha1 GODEBUG setting.
	t.Setenv("GODEBUG", "tlssha1=1")
	sha1 := []SignatureScheme{PKCS1WithSHA1, ECDSAWithSHA1}
	if got := supportedSignatureAlgorithms(VersionTLS12); !slices.Equal(got[max(len(got)-2, 0):], sha1) {
		t.Errorf("got signature algorithms %v with tlssha1=1, want them to end with %v", got, sha1)
	}
}

func TestPolicyHandshake(t *testing.T) {
	testECDSAP384Cert := newECDSAP384Cert(t)
	tests := []struct {
		name       string
		kex, auth  string
		cert       Certificate
		maxVersion uint16
		wantErr    string
	}{
		{"no256ecc/RSA/TLSv12", "no256ecc", "no256ecc", testRSA2048Cert, VersionTLS12, ""},
		{"no256ecc/P384/TLSv12", "no256ecc", "no256ecc", testECDSAP384Cert, VersionTLS12, ""},
		{"no256ecc/P384/TLSv13", "no256ecc", "no256ecc", testECDSAP384Cert, VersionTLS13, ""},
		// Before TLS 1.2 the server's key is checked in generateServerKeyExchange.
		{"no256ecc/P256/TLSv11", "all", "no256ecc", testECDSAP256Cert, VersionTLS11, "server: tls: certificate is not allowed"},
		{"no256ecc/P256/TLSv12", "all", "no256ecc", testECDSAP256Cert, VersionTLS12, "tlsauth=no256ecc"},
		{"no256ecc/P256/TLSv13", "all", "no256ecc", testECDSAP256Cert, VersionTLS13, "tlsauth=no256ecc"},
		{"no256ecc/Ed25519/TLSv13", "all", "no256ecc", testEd25519Cert, VersionTLS13, "tlsauth=no256ecc"},
		{"kexpq/TLSv13", "pq", "all", testECDSAP256Cert, VersionTLS13, ""},
		{"kexpq/TLSv12", "pq", "all", testECDSAP256Cert, VersionTLS12, "GODEBUG setting tlskex=pq requires TLS 1.3"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if fips140tls.Required() && (test.cert.Leaf == testEd25519Cert.Leaf || test.maxVersion < VersionTLS12) {
				t.Skip("skipping test not compatible with TLS FIPS mode")
			}
			setPolicy(t, test.kex, test.auth)
			serverConfig := &Config{Certificates: []Certificate{test.cert}, Time: testTime,
				MinVersion: VersionTLS10}
			clientConfig := &Config{InsecureSkipVerify: true, ServerName: "servername",
				MinVersion: VersionTLS10, MaxVersion: test.maxVersion, Time: testTime}
			ss, cs, err := testHandshake(t, clientConfig, serverConfig)
			if test.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), test.wantErr) {
					t.Errorf("got error %v, want it to contain %q", err, test.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if ss.Version != test.maxVersion || cs.Version != test.maxVersion {
				t.Errorf("got versions %#x and %#x, want %#x", ss.Version, cs.Version, test.maxVersion)
			}
			if !kexPolicyAllowsCurve(ss.CurveID) || ss.CurveID != cs.CurveID {
				t.Errorf("got curves %v and %v", ss.CurveID, cs.CurveID)
			}
		})
	}
}

func TestPolicyKEXCertificateCurve(t *testing.T) {
	setPolicy(t, "no256ecc", "all")
	// The peer offers P-256 for the certificate and P-384 for ECDHE.
	chi := &ClientHelloInfo{
		SupportedVersions: []uint16{VersionTLS12},
		SupportedCurves:   []CurveID{CurveP256, CurveP384},
		SupportedPoints:   []uint8{pointFormatUncompressed},
		CipherSuites:      []uint16{TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256},
		SignatureSchemes:  []SignatureScheme{ECDSAWithP256AndSHA256},
	}
	if err := chi.SupportsCertificate(&testECDSAP256Cert); err != nil {
		t.Fatalf("P-256 signing key with P-384 key exchange: %v", err)
	}
	chi.SupportedCurves = []CurveID{CurveP384}
	if err := chi.SupportsCertificate(&testECDSAP256Cert); err == nil {
		t.Error("accepted certificate on a curve the client did not offer")
	}
}

func TestPolicyClientHelloSignatureAlgorithms(t *testing.T) {
	setPolicy(t, "all", "no256ecc")
	for _, maxVersion := range []uint16{VersionTLS12, VersionTLS13} {
		c := Client(nil, &Config{ServerName: "example.com", MinVersion: VersionTLS12, MaxVersion: maxVersion})
		hello, _, _, err := c.makeClientHello()
		if err != nil {
			t.Fatal(err)
		}
		for _, algorithms := range [][]SignatureScheme{hello.supportedSignatureAlgorithms, hello.supportedSignatureAlgorithmsCert} {
			if got, want := slices.Contains(algorithms, ECDSAWithP256AndSHA256), maxVersion == VersionTLS12; got != want {
				t.Errorf("max %s: got %v, want ECDSA/SHA-256 present = %t", VersionName(maxVersion), algorithms, want)
			}
		}
	}
}

func TestPolicyCertificateSelection(t *testing.T) {
	// The server skips the certificates it is not allowed to use, even if the
	// client doesn't send signature_algorithms, like before TLS 1.2.
	for _, version := range []uint16{VersionTLS10, VersionTLS11, VersionTLS12, VersionTLS13} {
		t.Run(VersionName(version), func(t *testing.T) {
			if fips140tls.Required() && version < VersionTLS12 {
				t.Skip("skipping test not compatible with TLS FIPS mode")
			}
			testECDSAP384Cert := newECDSAP384Cert(t)
			setPolicy(t, "all", "no256ecc")
			serverConfig := &Config{Certificates: []Certificate{testECDSAP256Cert, testECDSAP384Cert},
				Time: testTime, MinVersion: VersionTLS10}
			clientConfig := &Config{InsecureSkipVerify: true, MinVersion: VersionTLS10,
				MaxVersion: version, Time: testTime}
			_, cs, err := testHandshake(t, clientConfig, serverConfig)
			if err != nil {
				t.Fatal(err)
			}
			if got := cs.PeerCertificates[0]; !got.Equal(testECDSAP384Cert.Leaf) {
				t.Errorf("server selected the certificate of %v, want the P-384 one", got.Subject)
			}
		})
	}
}

type policyCerts struct {
	rootP384, rootP256 *fipsCertificate
	p384, p256         *fipsCertificate // leaves issued by rootP384
	p384UnderP256      *fipsCertificate // leaf issued by rootP256
}

func newPolicyCerts(t *testing.T) policyCerts {
	const ca, leaf = fipsCertCA | fipsCertFIPSOK, fipsCertLeaf | fipsCertFIPSOK
	var c policyCerts
	c.rootP384 = fipsCert(t, "RP384", fipsECDSAKey(t, elliptic.P384()), nil, ca)
	c.rootP256 = fipsCert(t, "RP256", fipsECDSAKey(t, elliptic.P256()), nil, ca)
	c.p384 = fipsCert(t, "L1_RP384", fipsECDSAKey(t, elliptic.P384()), c.rootP384, leaf)
	c.p256 = fipsCert(t, "L2_RP384", fipsECDSAKey(t, elliptic.P256()), c.rootP384, leaf)
	c.p384UnderP256 = fipsCert(t, "L3_RP256", fipsECDSAKey(t, elliptic.P384()), c.rootP256, leaf)
	return c
}

type policyPeers struct {
	serverCert *fipsCertificate
	serverRoot *fipsCertificate // nil to not verify the server certificate
	clientCert *fipsCertificate // nil for no client certificate
	clientRoot *fipsCertificate // nil to not verify the client certificate
}

func (p policyPeers) configs(version uint16) (clientConfig, serverConfig *Config) {
	now := func() time.Time { return time.Unix(0, 0) }
	certificate := func(c *fipsCertificate) []Certificate {
		return []Certificate{{Certificate: [][]byte{c.der}, PrivateKey: c.key, Leaf: c.cert}}
	}
	pool := func(c *fipsCertificate) *x509.CertPool {
		pool := x509.NewCertPool()
		pool.AddCert(c.cert)
		return pool
	}
	clientConfig = &Config{ServerName: "example.com", Time: now, MaxVersion: version}
	serverConfig = &Config{Time: now, Certificates: certificate(p.serverCert)}
	if p.serverRoot != nil {
		clientConfig.RootCAs = pool(p.serverRoot)
	} else {
		clientConfig.InsecureSkipVerify = true
	}
	if p.clientCert != nil {
		clientConfig.Certificates = certificate(p.clientCert)
		serverConfig.ClientAuth = RequireAnyClientCert
	}
	if p.clientRoot != nil {
		serverConfig.ClientAuth = RequireAndVerifyClientCert
		serverConfig.ClientCAs = pool(p.clientRoot)
	}
	return clientConfig, serverConfig
}

func TestPolicyCertificates(t *testing.T) {
	c := newPolicyCerts(t)
	const chainErr = "certificate chain is not allowed by GODEBUG setting tlsauth=no256ecc"
	tests := []struct {
		name    string
		peers   policyPeers
		wantErr string
	}{
		{"Server/P384", policyPeers{serverCert: c.p384, serverRoot: c.rootP384}, ""},
		{"Server/P384UnderP256", policyPeers{serverCert: c.p384UnderP256, serverRoot: c.rootP256}, chainErr},
		{"Client/P384", policyPeers{serverCert: c.p384, clientCert: c.p384, clientRoot: c.rootP384}, ""},
		{"Client/P384UnderP256", policyPeers{serverCert: c.p384, clientCert: c.p384UnderP256, clientRoot: c.rootP256}, chainErr},
		// The client doesn't send a certificate it is not allowed to use.
		{"Client/P256", policyPeers{serverCert: c.p384, clientCert: c.p256}, "client didn't provide a certificate"},
	}
	for _, test := range tests {
		for _, version := range []uint16{VersionTLS12, VersionTLS13} {
			t.Run(test.name+"/"+VersionName(version), func(t *testing.T) {
				setPolicy(t, "all", "no256ecc")
				clientConfig, serverConfig := test.peers.configs(version)
				ss, cs, err := policyHandshake(t, clientConfig, serverConfig)
				if test.wantErr != "" {
					if err == nil || !strings.Contains(err.Error(), test.wantErr) {
						t.Errorf("got error %v, want it to contain %q", err, test.wantErr)
					}
					return
				}
				if err != nil {
					t.Fatal(err)
				}
				if chains := cs.VerifiedChains; test.peers.serverRoot != nil && len(chains) != 1 {
					t.Errorf("client got %d verified chains, want 1", len(chains))
				}
				if chains := ss.VerifiedChains; test.peers.clientRoot != nil && len(chains) != 1 {
					t.Errorf("server got %d verified chains, want 1", len(chains))
				}
			})
		}
	}
}

func TestPolicyLegacyClientCertificate(t *testing.T) {
	if fips140tls.Required() {
		t.Skip("skipping test not compatible with TLS FIPS mode")
	}
	setPolicy(t, "all", "no256ecc")
	c, s := localPipe(t)
	defer c.Close()
	defer s.Close()
	serverConfig := &Config{Certificates: []Certificate{testRSA2048Cert}, Time: testTime,
		MinVersion: VersionTLS10, ClientAuth: RequireAnyClientCert}
	clientConfig := &Config{InsecureSkipVerify: true, Time: testTime,
		MinVersion: VersionTLS10, MaxVersion: VersionTLS11,
		GetClientCertificate: func(*CertificateRequestInfo) (*Certificate, error) {
			return &testECDSAP256Cert, nil
		}}
	done := make(chan struct{})
	go func() {
		defer close(done)
		Server(s, serverConfig).Handshake()
	}()
	err := Client(c, clientConfig).Handshake()
	c.Close()
	<-done // the server reads the policy
	if want := "tls: certificate is not allowed by GODEBUG setting tlsauth=no256ecc"; err == nil || err.Error() != want {
		t.Errorf("got error %v, want %q", err, want)
	}
}

func TestPolicyPeerLeaf(t *testing.T) {
	testECDSAP384Cert := newECDSAP384Cert(t)
	setPolicy(t, "all", "no256ecc")
	newConn := func(t *testing.T, client bool, config *Config) *Conn {
		c, s := localPipe(t)
		t.Cleanup(func() { c.Close(); s.Close() })
		go io.Copy(io.Discard, s) // alerts
		conn := Server(c, config)
		if client {
			conn = Client(c, config)
		}
		conn.vers = VersionTLS13
		return conn
	}
	check := func(side string, p256Err, p384Err error) {
		want := side + "'s certificate is not allowed by GODEBUG setting tlsauth=no256ecc"
		if p256Err == nil || !strings.Contains(p256Err.Error(), want) {
			t.Errorf("got error %v, want %q", p256Err, want)
		}
		if p384Err != nil {
			t.Errorf("%s's P-384 certificate rejected: %v", side, p384Err)
		}
	}
	config := &Config{InsecureSkipVerify: true, ClientAuth: RequireAnyClientCert}
	check("server", newConn(t, true, config).verifyServerCertificate(testECDSAP256Cert.Certificate),
		newConn(t, true, config).verifyServerCertificate(testECDSAP384Cert.Certificate))
	check("client", newConn(t, false, config).processCertsFromClient(testECDSAP256Cert),
		newConn(t, false, config).processCertsFromClient(testECDSAP384Cert))
}

func TestPolicyResumption(t *testing.T) {
	setPolicy(t, "all", "all")
	type outcome int
	const (
		resumes outcome = iota
		fullHandshake
		// fails means the session is declined and then the full handshake
		// fails, since a resumption would have succeeded.
		fails
	)
	c := newPolicyCerts(t)
	unverified := policyPeers{serverCert: c.p384}
	clientChain := policyPeers{serverCert: c.p384, clientCert: c.p384UnderP256, clientRoot: c.rootP256}
	const p256, p384 = CurveP256, CurveP384
	tests := []struct {
		name      string
		kex, auth string
		version   uint16
		peers     policyPeers
		// The session is established with P-256, and then each side is made
		// to believe it was established with these key exchanges.
		client, server CurveID
		want           outcome
	}{
		// Both sides check the original key exchange: each row hides it from
		// the other side, which would then resume.
		{"tlskex=no256ecc/Client", "no256ecc", "all", VersionTLS12, unverified, p256, p384, fullHandshake},
		{"tlskex=no256ecc/Server", "no256ecc", "all", VersionTLS12, unverified, p384, p256, fullHandshake},
		{"tlskex=no256ecc/Allowed", "no256ecc", "all", VersionTLS12, unverified, p384, p384, resumes},
		// A zero key exchange is the RSA key exchange.
		{"tlskex=no256ecc/RSA", "no256ecc", "all", VersionTLS12, unverified, 0, 0, resumes},
		// TLS 1.3 resumption runs a new key exchange.
		{"tlskex=no256ecc", "no256ecc", "all", VersionTLS13, unverified, p256, p256, resumes},
		{"tlskex=pq", "pq", "all", VersionTLS13, unverified, p256, p256, resumes},
		// The client checks the server's certificates in loadSession.
		{"ServerLeaf", "all", "no256ecc", VersionTLS12, policyPeers{serverCert: c.p256}, p256, p256, fails},
		{"ServerChain", "all", "no256ecc", VersionTLS13, policyPeers{serverCert: c.p384UnderP256, serverRoot: c.rootP256}, p256, p256, fails},
		{"ServerAllowed", "all", "no256ecc", VersionTLS12, policyPeers{serverCert: c.p384, serverRoot: c.rootP384}, p256, p256, resumes},
		// The server checks the client's certificates in checkForResumption.
		{"ClientChain", "all", "no256ecc", VersionTLS12, clientChain, p256, p256, fails},
		{"ClientChain", "all", "no256ecc", VersionTLS13, clientChain, p256, p256, fails},
		{"ClientAllowed", "all", "no256ecc", VersionTLS13, policyPeers{serverCert: c.p384, clientCert: c.p384, clientRoot: c.rootP384}, p256, p256, resumes},
	}
	for _, test := range tests {
		t.Run(test.name+"/"+VersionName(test.version), func(t *testing.T) {
			clientConfig, serverConfig := test.peers.configs(test.version)
			clientConfig.ClientSessionCache = NewLRUClientSessionCache(1)
			clientConfig.CurvePreferences = []CurveID{p256}
			if _, _, err := policyHandshake(t, clientConfig, serverConfig); err != nil {
				t.Fatalf("handshake failed: %v", err)
			}
			state, _, err := policyHandshake(t, clientConfig, serverConfig)
			if err != nil || !state.DidResume || state.CurveID != p256 {
				t.Fatalf("got DidResume = %v with %v, %v, want resumption with P-256", state.DidResume, state.CurveID, err)
			}

			session, ok := clientConfig.ClientSessionCache.Get("example.com")
			if !ok {
				t.Fatal("session not found in the client cache")
			}
			session.session.curveID = test.client
			serverConfig.UnwrapSession = func(identity []byte, cs ConnectionState) (*SessionState, error) {
				session, err := serverConfig.DecryptTicket(identity, cs)
				if session != nil {
					session.curveID = test.server
				}
				return session, err
			}

			clientConfig.CurvePreferences = nil
			setPolicy(t, test.kex, test.auth)
			state, _, err = policyHandshake(t, clientConfig, serverConfig)
			if test.want == fails {
				if err == nil {
					t.Errorf("handshake succeeded (resumed: %v), want error", state.DidResume)
				}
				return
			}
			if err != nil {
				t.Fatalf("handshake failed: %v", err)
			}
			if state.DidResume != (test.want == resumes) {
				t.Errorf("DidResume = %v", state.DidResume)
			}
			if state.CurveID != 0 && !kexPolicyAllowsCurve(state.CurveID) {
				t.Errorf("connection used disallowed key exchange %v", state.CurveID)
			}
		})
	}
}

func TestPolicyResumptionChains(t *testing.T) {
	const ca, leaf = fipsCertCA | fipsCertFIPSOK, fipsCertLeaf | fipsCertFIPSOK
	// The leaf chains to both a P-384 and a P-256 root, through two
	// certificates of the same intermediate.
	rootP384 := fipsCert(t, "RA", fipsECDSAKey(t, elliptic.P384()), nil, ca)
	rootP256 := fipsCert(t, "RB", fipsECDSAKey(t, elliptic.P256()), nil, ca)
	intermediateKey := fipsECDSAKey(t, elliptic.P384())
	intermediateA := fipsCert(t, "I_RA", intermediateKey, rootP384, ca)
	intermediateB := fipsCert(t, "I_RB", intermediateKey, rootP256, ca)
	l := fipsCert(t, "L_I", fipsECDSAKey(t, elliptic.P384()), intermediateA, leaf)
	cert := Certificate{Certificate: [][]byte{l.der, intermediateA.der, intermediateB.der}, PrivateKey: l.key}
	roots := x509.NewCertPool()
	roots.AddCert(rootP384.cert)
	roots.AddCert(rootP256.cert)
	now := func() time.Time { return time.Unix(0, 0) }

	t.Run("RebuiltChain", func(t *testing.T) {
		setPolicy(t, "all", "no256ecc")
		// The intermediate used to be a trust anchor. Verify can still
		// build a chain from it, but only through the disallowed P-256 root.
		trusted := x509.NewCertPool()
		trusted.AddCert(rootP256.cert)
		cached := [][]*x509.Certificate{{l.cert, intermediateB.cert}}
		if anyValidVerifiedChain(cached, x509.VerifyOptions{Roots: trusted, CurrentTime: now()}) {
			t.Error("accepted a cached chain whose trust anchor was replaced")
		}
	})

	for _, version := range []uint16{VersionTLS12, VersionTLS13} {
		t.Run(VersionName(version), func(t *testing.T) {
			// Both peers authenticate with cert.
			clientConfig := &Config{ServerName: "example.com", Time: now, MaxVersion: version,
				RootCAs: roots, Certificates: []Certificate{cert},
				ClientSessionCache: NewLRUClientSessionCache(1)}
			serverConfig := &Config{Time: now, Certificates: []Certificate{cert},
				ClientAuth: RequireAndVerifyClientCert, ClientCAs: roots}

			handshake := func(wantResume bool, wantChains int) {
				t.Helper()
				ss, cs, err := testHandshake(t, clientConfig, serverConfig)
				if err != nil {
					t.Fatalf("handshake failed: %v", err)
				}
				if ss.DidResume != wantResume {
					t.Errorf("DidResume = %v, want %v", ss.DidResume, wantResume)
				}
				for side, chains := range map[string][][]*x509.Certificate{"client": cs.VerifiedChains, "server": ss.VerifiedChains} {
					if len(chains) != wantChains {
						t.Errorf("%s got %d verified chains, want %d", side, len(chains), wantChains)
					}
					for _, chain := range chains {
						for _, c := range chain {
							if !authPolicyAllowsPublicKey(c.PublicKey) {
								t.Errorf("%s got a verified chain with disallowed certificate %v", side, c.Subject)
							}
						}
					}
				}
			}
			handshake(false, 2)
			handshake(true, 2)
			session, ok := clientConfig.ClientSessionCache.Get("example.com")
			if !ok {
				t.Fatal("session not found in client cache")
			}
			setPolicy(t, "all", "no256ecc")
			handshake(true, 1)

			// Retry the original ticket with only the P-256 root trusted on one
			// side. Neither cached chain is both trusted and allowed by tlsauth.
			p256Only := x509.NewCertPool()
			p256Only.AddCert(rootP256.cert)
			for _, side := range []string{"Client", "Server"} {
				t.Run(side, func(t *testing.T) {
					cli, srv := clientConfig.Clone(), serverConfig.Clone()
					cli.ClientSessionCache = NewLRUClientSessionCache(1)
					cli.ClientSessionCache.Put("example.com", session)
					if side == "Client" {
						cli.RootCAs = p256Only
					} else {
						srv.ClientCAs = p256Only
					}
					_, _, err := policyHandshake(t, cli, srv)
					if err == nil || !strings.Contains(err.Error(), "certificate chain is not allowed by GODEBUG setting tlsauth=no256ecc") {
						t.Errorf("got %v, want full handshake rejecting the P-256 chain", err)
					}
				})
			}
		})
	}
}

func TestPolicyEarlyData(t *testing.T) {
	setPolicy(t, "all", "all")
	// run establishes a session with the given key exchange and early data
	// enabled, like TestQUICEarlyData, then resumes it with tlskex=no256ecc.
	// If unrecorded is set, the client's session loses its key exchange,
	// like one that went through SessionState.Bytes.
	run := func(t *testing.T, curve CurveID, unrecorded bool) {
		clientConfig := &QUICConfig{TLSConfig: testConfig.Clone()}
		clientConfig.TLSConfig.MinVersion = VersionTLS13
		clientConfig.TLSConfig.ClientSessionCache = NewLRUClientSessionCache(1)
		clientConfig.TLSConfig.ServerName = "example.go.dev"
		clientConfig.TLSConfig.NextProtos = []string{"h3"}
		clientConfig.TLSConfig.CurvePreferences = []CurveID{curve}
		serverConfig := &QUICConfig{TLSConfig: testConfig.Clone()}
		serverConfig.TLSConfig.MinVersion = VersionTLS13
		serverConfig.TLSConfig.NextProtos = []string{"h3"}
		serverConfig.TLSConfig.CurvePreferences = nil

		cli := newTestQUICClient(t, clientConfig)
		cli.conn.SetTransportParameters(nil)
		srv := newTestQUICServer(t, serverConfig)
		srv.conn.SetTransportParameters(nil)
		srv.ticketOpts.EarlyData = true
		if err := runTestQUICConnection(context.Background(), cli, srv, nil); err != nil {
			t.Fatalf("error during first connection handshake: %v", err)
		}
		if got := cli.conn.ConnectionState().CurveID; got != curve {
			t.Fatalf("first connection used %v, want %v", got, curve)
		}
		if unrecorded {
			session, ok := clientConfig.TLSConfig.ClientSessionCache.Get(clientConfig.TLSConfig.ServerName)
			if !ok {
				t.Fatal("session not found in the client cache")
			}
			session.session.curveID = 0
		}

		clientConfig.TLSConfig.CurvePreferences = []CurveID{CurveP384}
		setPolicy(t, "no256ecc", "all")
		cli = newTestQUICClient(t, clientConfig)
		cli.conn.SetTransportParameters(nil)
		srv = newTestQUICServer(t, serverConfig)
		srv.conn.SetTransportParameters(nil)
		if err := runTestQUICConnection(context.Background(), cli, srv, nil); err != nil {
			t.Fatalf("error during second connection handshake: %v", err)
		}
		if !cli.conn.ConnectionState().DidResume {
			t.Errorf("second connection did not use session resumption")
		}
		if got := cli.conn.ConnectionState().CurveID; got != CurveP384 {
			t.Fatalf("second connection used %v, want %v", got, CurveP384)
		}
		cliSecret := cli.writeSecret[QUICEncryptionLevelEarly]
		if cliSecret.secret == nil {
			t.Errorf("client did not receive early data write secret")
		}
		srvSecret := srv.readSecret[QUICEncryptionLevelEarly]
		if srvSecret.secret == nil {
			t.Errorf("server did not receive early data read secret")
		}
		if cliSecret.suite != srvSecret.suite || !bytes.Equal(cliSecret.secret, srvSecret.secret) {
			t.Errorf("client early data secret does not match server")
		}
		if cli.earlyDataRejected {
			t.Errorf("client received QUICEarlyDataRejected")
		}
	}

	// Early data is accepted regardless of whether the original key exchange
	// is allowed or known, while the fresh key exchange must satisfy tlskex.
	t.Run("server", func(t *testing.T) { run(t, X25519MLKEM768, false) })
	t.Run("client", func(t *testing.T) { run(t, CurveP256, false) })
	t.Run("client/unrecorded", func(t *testing.T) { run(t, X25519MLKEM768, true) })
}

func testECHKey(t *testing.T, id uint8, kem hpke.KEM) EncryptedClientHelloKey {
	t.Helper()
	priv, err := kem.GenerateKey()
	if err != nil {
		t.Fatal(err)
	}
	privBytes, err := priv.Bytes()
	if err != nil {
		t.Fatal(err)
	}
	var b cryptobyte.Builder
	b.AddUint16(extensionEncryptedClientHello)
	b.AddUint16LengthPrefixed(func(b *cryptobyte.Builder) {
		b.AddUint8(id)
		b.AddUint16(kem.ID())
		b.AddUint16LengthPrefixed(func(b *cryptobyte.Builder) { b.AddBytes(priv.PublicKey().Bytes()) })
		b.AddUint16LengthPrefixed(func(b *cryptobyte.Builder) {
			b.AddUint16(0x0001) // HKDF-SHA256
			b.AddUint16(0x0001) // AES-128-GCM
		})
		b.AddUint8(32)
		b.AddUint8LengthPrefixed(func(b *cryptobyte.Builder) { b.AddBytes([]byte("public.example")) })
		b.AddUint16(0) // extensions
	})
	return EncryptedClientHelloKey{Config: b.BytesOrPanic(), PrivateKey: privBytes, SendAsRetry: true}
}

func testECHConfigList(keys ...EncryptedClientHelloKey) []byte {
	var b cryptobyte.Builder
	b.AddUint16LengthPrefixed(func(b *cryptobyte.Builder) {
		for _, k := range keys {
			b.AddBytes(k.Config)
		}
	})
	return b.BytesOrPanic()
}

func testECHConfigs(keys ...EncryptedClientHelloKey) (clientConfig, serverConfig *Config) {
	clientConfig, serverConfig = testConfig.Clone(), testConfig.Clone()
	clientConfig.CurvePreferences, serverConfig.CurvePreferences = nil, nil
	clientConfig.MinVersion = VersionTLS13
	clientConfig.ServerName = "test.golang.example"
	clientConfig.EncryptedClientHelloConfigList = testECHConfigList(keys...)
	serverConfig.EncryptedClientHelloKeys = keys
	return clientConfig, serverConfig
}

func TestPolicyECH(t *testing.T) {
	if fips140tls.Required() {
		t.Skip("skipping test not compatible with TLS FIPS mode")
	}
	x25519 := testECHKey(t, 1, hpke.DHKEM(ecdh.X25519()))
	p256 := testECHKey(t, 2, hpke.DHKEM(ecdh.P256()))
	p384 := testECHKey(t, 3, hpke.DHKEM(ecdh.P384()))
	p521 := testECHKey(t, 4, hpke.DHKEM(ecdh.P521()))
	mlkem768 := testECHKey(t, 5, hpke.MLKEM768())
	mlkem1024 := testECHKey(t, 6, hpke.MLKEM1024())
	mlkem768X25519 := testECHKey(t, 7, hpke.MLKEM768X25519())
	mlkem768P256 := testECHKey(t, 8, hpke.MLKEM768P256())
	mlkem1024P384 := testECHKey(t, 9, hpke.MLKEM1024P384())
	all := []EncryptedClientHelloKey{x25519, p256, p384, p521, mlkem768, mlkem1024,
		mlkem768X25519, mlkem768P256, mlkem1024P384}
	classical := []EncryptedClientHelloKey{x25519, p256, p384, p521}
	type keys = []EncryptedClientHelloKey

	tests := []struct {
		name string
		kex  string
		keys keys
		// allowed are the keys allowed by the policy, which are sent as retry
		// configs. If there are none, the client can't use ECH.
		allowed keys
	}{
		{"all", "all", all, all},
		{"no256ecc", "no256ecc", all, keys{p384, p521, mlkem768, mlkem1024, mlkem768X25519, mlkem768P256, mlkem1024P384}},
		{"pq", "pq", all, keys{mlkem768, mlkem1024, mlkem768X25519, mlkem768P256, mlkem1024P384}},
		{"pq/Classical", "pq", classical, nil},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			setPolicy(t, test.kex, "all")

			var wantRetry []byte
			if test.allowed != nil {
				wantRetry = testECHConfigList(test.allowed...)
			}
			if retry, err := buildRetryConfigList(test.keys); err != nil || !bytes.Equal(retry, wantRetry) {
				t.Errorf("got retry configs %x, %v, want %x", retry, err, wantRetry)
			}

			// The server skips disallowed keys, so if ECH is accepted the
			// client picked an allowed config.
			clientConfig, serverConfig := testECHConfigs(test.keys...)
			ss, cs, err := testHandshake(t, clientConfig, serverConfig)
			if test.allowed == nil {
				if err == nil || !strings.Contains(err.Error(), "no valid configs") {
					t.Errorf("got error %v, want no valid configs", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if !ss.ECHAccepted || !cs.ECHAccepted {
				t.Errorf("ECH not accepted: server %v, client %v", ss.ECHAccepted, cs.ECHAccepted)
			}
		})
	}

	// A config that can't be parsed is sent as a retry config without the
	// policy, as before, but not with it, as its KEM is unknown.
	t.Run("retry/invalid", func(t *testing.T) {
		invalid := EncryptedClientHelloKey{Config: []byte{1, 2, 3}, SendAsRetry: true}
		for kex, want := range map[string][]byte{
			"all": testECHConfigList(invalid, mlkem768),
			"pq":  testECHConfigList(mlkem768),
		} {
			setPolicy(t, kex, "all")
			if got, err := buildRetryConfigList(keys{invalid, mlkem768}); err != nil || !bytes.Equal(got, want) {
				t.Errorf("tlskex=%s: got retry configs %x, %v, want %x", kex, got, err, want)
			}
		}
	})

	// A server must not decrypt a ClientHello encrypted to a disallowed key.
	// A client with the same policy never sends one, so capture one without
	// the policy and process it with it.
	t.Run("server", func(t *testing.T) {
		setPolicy(t, "all", "all")
		clientConfig, serverConfig := testECHConfigs(x25519)
		c, s := localPipe(t)
		defer c.Close()
		defer s.Close()
		done := make(chan struct{})
		go func() {
			defer close(done)
			Client(c, clientConfig).Handshake()
		}()
		header := make([]byte, recordHeaderLen)
		if _, err := io.ReadFull(s, header); err != nil {
			t.Fatal(err)
		}
		record := make([]byte, int(header[3])<<8|int(header[4]))
		if _, err := io.ReadFull(s, record); err != nil {
			t.Fatal(err)
		}
		c.Close()
		<-done // the client reads the policy
		outer := new(clientHelloMsg)
		if !outer.unmarshal(record) {
			t.Fatal("failed to parse ClientHello")
		}

		server := Server(nil, serverConfig)
		hello, ech, err := server.processECHClientHello(outer, keys{x25519})
		if err != nil || hello == outer || ech == nil || !server.echAccepted {
			t.Fatalf("ECH not accepted without policy: %v", err)
		}

		setPolicy(t, "no256ecc", "all")
		server = Server(nil, serverConfig)
		hello, ech, err = server.processECHClientHello(outer, keys{x25519})
		if err != nil {
			t.Fatal(err)
		}
		if hello != outer || ech != nil || server.echAccepted {
			t.Error("server accepted ECH with a disallowed KEM")
		}
	})
}

func TestPolicyGODEBUG(t *testing.T) {
	if os.Getenv("GO_TLS_POLICY_TEST") == "1" {
		fmt.Printf("tlskex=%s,tlsauth=%s\n", kexPolicy, authPolicy)
		return
	}
	for _, test := range []struct{ godebug, want string }{
		{"", "tlskex=all,tlsauth=all"},
		{"tlskex=,tlsauth=", "tlskex=all,tlsauth=all"},
		{"tlskex=all", "tlskex=all,tlsauth=all"},
		{"tlskex=pq,tlsauth=no256ecc", "tlskex=pq,tlsauth=no256ecc"},
		{"tlsauth=pq", "panic: crypto/tls: GODEBUG setting tlsauth=pq requires ML-DSA"},
		{"tlskex=bogus", "panic: crypto/tls: unknown GODEBUG setting tlskex=bogus"},
		{"tlsauth=1", "panic: crypto/tls: unknown GODEBUG setting tlsauth=1"},
	} {
		t.Run(test.godebug, func(t *testing.T) {
			cmd := testenv.Command(t, testenv.Executable(t), "-test.run=^TestPolicyGODEBUG$")
			cmd.Env = append(cmd.Environ(), "GODEBUG="+test.godebug, "GO_TLS_POLICY_TEST=1")
			out, err := cmd.CombinedOutput()
			if !strings.Contains(string(out), test.want) {
				t.Errorf("got output %q, want it to contain %q", out, test.want)
			}
			if panics := strings.HasPrefix(test.want, "panic: "); panics != (err != nil) {
				t.Errorf("got error %v", err)
			}
		})
	}
}
