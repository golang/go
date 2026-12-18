// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package tls

import (
	"crypto"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/asn1"
	"math/big"
	"strings"
	"testing"
	"time"

	"golang.org/x/crypto/ocsp"
)

func TestMustStaple(t *testing.T) {
	now := time.Now().UTC().Truncate(time.Minute).Add(time.Minute)
	issuerKey, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	leafKey, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	issuer := newMustStapleTestCertificate(t, &x509.Certificate{
		SerialNumber:          big.NewInt(1),
		Subject:               pkix.Name{CommonName: "test issuer"},
		NotBefore:             now.Add(-time.Hour),
		NotAfter:              now.Add(time.Hour),
		BasicConstraintsValid: true,
		IsCA:                  true,
		KeyUsage:              x509.KeyUsageCertSign | x509.KeyUsageDigitalSignature,
	}, nil, issuerKey, issuerKey)

	const hostname = "must-staple.example"
	template := x509.Certificate{
		SerialNumber: big.NewInt(2),
		DNSNames:     []string{hostname},
		NotBefore:    issuer.NotBefore,
		NotAfter:     issuer.NotAfter,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
	}
	ordinary := newMustStapleTestCertificate(t, &template, issuer, leafKey, issuerKey)
	features, err := asn1.Marshal([]int{5}) // status_request
	if err != nil {
		t.Fatal(err)
	}
	template.ExtraExtensions = []pkix.Extension{{
		Id:    asn1.ObjectIdentifier{1, 3, 6, 1, 5, 5, 7, 1, 24},
		Value: features,
	}}
	leaf := newMustStapleTestCertificate(t, &template, issuer, leafKey, issuerKey)

	responseTemplate := ocsp.Response{
		Status:       ocsp.Good,
		SerialNumber: leaf.SerialNumber,
		ThisUpdate:   now.Add(-10 * time.Minute),
		NextUpdate:   now.Add(time.Minute),
		IssuerHash:   crypto.SHA256,
	}
	createStaple := func(issuingCA, responder *x509.Certificate, key *ecdsa.PrivateKey, response ocsp.Response) []byte {
		t.Helper()
		staple, err := ocsp.CreateResponse(issuingCA, responder, response, key)
		if err != nil {
			t.Fatal(err)
		}
		return staple
	}
	makeStaple := func(status int, nextUpdate time.Time) []byte {
		t.Helper()
		response := responseTemplate
		response.Status = status
		response.NextUpdate = nextUpdate
		response.RevokedAt = now.Add(-time.Hour)
		return createStaple(issuer, issuer, issuerKey, response)
	}
	good := makeStaple(ocsp.Good, now.Add(time.Minute))
	expired := makeStaple(ocsp.Good, now.Add(-time.Minute))
	revoked := makeStaple(ocsp.Revoked, now.Add(time.Minute))
	delegateKey, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	delegate := newMustStapleTestCertificate(t, &x509.Certificate{
		SerialNumber: big.NewInt(3),
		Subject:      pkix.Name{CommonName: "test delegate"},
		NotBefore:    issuer.NotBefore,
		NotAfter:     issuer.NotAfter,
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageOCSPSigning},
	}, issuer, delegateKey, issuerKey)
	delegatedResponse := responseTemplate
	delegatedResponse.Certificate = delegate
	delegated := createStaple(issuer, delegate, delegateKey, delegatedResponse)
	unapprovedResponse := responseTemplate
	unapprovedResponse.Certificate = leaf
	unapproved := createStaple(issuer, leaf, leafKey, unapprovedResponse)
	otherIssuer := *issuer
	otherIssuer.RawSubject = leaf.RawSubject
	wrongIssuer := createStaple(&otherIssuer, issuer, issuerKey, responseTemplate)
	roots := x509.NewCertPool()
	roots.AddCert(issuer)

	for _, version := range []uint16{VersionTLS12, VersionTLS13} {
		t.Run(VersionName(version), func(t *testing.T) {
			for _, tc := range []struct {
				name    string
				cert    *x509.Certificate
				staple  []byte
				wantErr bool
			}{
				{"ordinary certificate", ordinary, nil, false},
				{"required and present", leaf, good, false},
				{"delegated signer", leaf, delegated, false},
				{"required and absent", leaf, nil, true},
				{"malformed", leaf, []byte{0x30, 0x00}, true},
				{"expired", leaf, expired, true},
				{"revoked", leaf, revoked, true},
				{"unauthorized signer", leaf, unapproved, true},
				{"wrong issuer", leaf, wrongIssuer, true},
			} {
				t.Run(tc.name, func(t *testing.T) {
					client := &Config{
						MinVersion: version, MaxVersion: version,
						Time: func() time.Time { return now }, ServerName: hostname, RootCAs: roots,
					}
					server := &Config{
						MinVersion: version, MaxVersion: version,
						Certificates: []Certificate{{Certificate: [][]byte{tc.cert.Raw}, PrivateKey: leafKey, OCSPStaple: tc.staple}},
					}
					_, _, err := testHandshake(t, client, server)
					if tc.wantErr {
						if err == nil || !strings.Contains(err.Error(), "OCSP") {
							t.Fatalf("handshake error = %v, want an OCSP error", err)
						}
					} else if err != nil {
						t.Fatal(err)
					}
				})
			}

			t.Run("expired session staple", func(t *testing.T) {
				currentTime := now
				client := &Config{
					MinVersion: version, MaxVersion: version,
					Time: func() time.Time { return currentTime }, ServerName: hostname, RootCAs: roots,
					ClientSessionCache: NewLRUClientSessionCache(1),
				}
				server := &Config{
					MinVersion: version, MaxVersion: version,
					Certificates: []Certificate{{Certificate: [][]byte{leaf.Raw}, PrivateKey: leafKey, OCSPStaple: good}},
				}
				if _, _, err := testHandshake(t, client, server); err != nil {
					t.Fatal(err)
				}
				if _, state, err := testHandshake(t, client, server); err != nil || !state.DidResume {
					t.Fatalf("handshake with a current cached staple: resumed = %t, err = %v", state.DidResume, err)
				}
				currentTime = now.Add(2 * time.Minute)
				server.Certificates[0].OCSPStaple = makeStaple(ocsp.Good, now.Add(5*time.Minute))
				if _, state, err := testHandshake(t, client, server); err != nil || state.DidResume {
					t.Fatalf("handshake with an expired cached staple: resumed = %t, err = %v", state.DidResume, err)
				}
			})
		})
	}
}

func newMustStapleTestCertificate(t *testing.T, template, issuer *x509.Certificate, key, signer *ecdsa.PrivateKey) *x509.Certificate {
	t.Helper()
	if issuer == nil {
		issuer = template
	}
	der, err := x509.CreateCertificate(rand.Reader, template, issuer, &key.PublicKey, signer)
	if err != nil {
		t.Fatal(err)
	}
	cert, err := x509.ParseCertificate(der)
	if err != nil {
		t.Fatal(err)
	}
	return cert
}
