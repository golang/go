// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package tls

import (
	"bytes"
	"crypto/sha1"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/asn1"
	"errors"
	"math/big"
	"slices"
	"time"

	"golang.org/x/crypto/ocsp"
)

var oidTLSFeature = asn1.ObjectIdentifier{1, 3, 6, 1, 5, 5, 7, 1, 24}

// checkMustStaple enforces the status_request TLS feature from RFC 7633
// on the verified server's leaf certificate.
func (config *Config) checkMustStaple(chains [][]*x509.Certificate, staple []byte) error {
	if len(chains) == 0 {
		return nil
	}
	leaf := chains[0][0]
	for _, ext := range leaf.Extensions {
		if !ext.Id.Equal(oidTLSFeature) {
			continue
		}
		var features []int
		rest, err := asn1.Unmarshal(ext.Value, &features)
		if err != nil || len(rest) != 0 || len(features) == 0 {
			return errors.New("invalid TLS Feature certificate extension")
		}
		if slices.Contains(features, 5) { // status_request
			return config.verifyOCSPStaple(chains, staple)
		}
	}
	return nil
}

func (config *Config) verifyOCSPStaple(chains [][]*x509.Certificate, staple []byte) error {
	if len(staple) == 0 {
		return errors.New("missing OCSP response for Must-Staple certificate")
	}
	leaf := chains[0][0]
	response, err := ocsp.ParseResponseForCert(staple, leaf, nil)
	if err != nil {
		return errors.New("invalid OCSP response for Must-Staple certificate: " + err.Error())
	}
	if response.Status != ocsp.Good {
		return errors.New("OCSP response does not attest to a valid Must-Staple certificate")
	}
	now := config.time()
	if response.ProducedAt.After(now) || response.ThisUpdate.After(now) || !response.NextUpdate.After(now) {
		return errors.New("OCSP response for Must-Staple certificate is not current")
	}
	id, err := ocspResponseCertID(response)
	if err != nil {
		return err
	}
	for _, chain := range chains {
		if len(chain) < 2 {
			continue
		}
		issuer := chain[1]
		if ocspCertIDMatchesIssuer(id, response, issuer) &&
			ocspResponseVerified(response, issuer, now) {
			return nil
		}
	}
	return errors.New("OCSP response for Must-Staple certificate did not validate with a verified issuer")
}

type ocspCertID struct {
	HashAlgorithm pkix.AlgorithmIdentifier
	NameHash      []byte
	KeyHash       []byte
	SerialNumber  *big.Int
}

// ParseResponseForCert selects by serial number. Also check the issuer hashes
// from the signed CertID, which the ocsp package doesn't expose.
func ocspResponseCertID(response *ocsp.Response) (ocspCertID, error) {
	var data struct {
		Version     int `asn1:"optional,explicit,tag:0,default:0"`
		ResponderID asn1.RawValue
		ProducedAt  time.Time
		Responses   []struct{ CertID ocspCertID }
	}
	if rest, err := asn1.Unmarshal(response.TBSResponseData, &data); err == nil && len(rest) == 0 {
		for _, status := range data.Responses {
			if response.SerialNumber.Cmp(status.CertID.SerialNumber) == 0 {
				return status.CertID, nil
			}
		}
	}
	return ocspCertID{}, errors.New("invalid certificate ID in OCSP response")
}

func ocspPublicKey(cert *x509.Certificate) (asn1.BitString, error) {
	var info struct {
		Algorithm pkix.AlgorithmIdentifier
		PublicKey asn1.BitString
	}
	_, err := asn1.Unmarshal(cert.RawSubjectPublicKeyInfo, &info)
	return info.PublicKey, err
}

func ocspCertIDMatchesIssuer(id ocspCertID, response *ocsp.Response, issuer *x509.Certificate) bool {
	key, err := ocspPublicKey(issuer)
	if err != nil {
		return false
	}
	h := response.IssuerHash.New()
	if _, err := h.Write(issuer.RawSubject); err != nil {
		return false
	}
	if !bytes.Equal(h.Sum(nil), id.NameHash) {
		return false
	}
	h.Reset()
	if _, err := h.Write(key.RightAlign()); err != nil {
		return false
	}
	return bytes.Equal(h.Sum(nil), id.KeyHash)
}

func ocspResponseVerified(response *ocsp.Response, issuer *x509.Certificate, now time.Time) bool {
	signer := issuer
	if cert := response.Certificate; cert != nil &&
		(!bytes.Equal(cert.RawSubject, issuer.RawSubject) ||
			!bytes.Equal(cert.RawSubjectPublicKeyInfo, issuer.RawSubjectPublicKeyInfo)) {
		// RFC 6960 requires a delegated signer to be issued directly by
		// the certificate issuer and explicitly authorized to sign OCSP.
		if !slices.Contains(cert.ExtKeyUsage, x509.ExtKeyUsageOCSPSigning) ||
			(cert.KeyUsage != 0 && cert.KeyUsage&x509.KeyUsageDigitalSignature == 0) {
			return false
		}
		roots := x509.NewCertPool()
		roots.AddCert(issuer)
		if _, err := cert.Verify(x509.VerifyOptions{
			Roots: roots, CurrentTime: now,
			KeyUsages: []x509.ExtKeyUsage{x509.ExtKeyUsageOCSPSigning},
		}); err != nil {
			return false
		}
		signer = cert
	}
	if len(response.RawResponderName) > 0 {
		if !bytes.Equal(response.RawResponderName, signer.RawSubject) {
			return false
		}
	} else {
		key, err := ocspPublicKey(signer)
		if err != nil {
			return false
		}
		hash := sha1.New() // RFC 6960 ResponderID byKey.
		if _, err := hash.Write(key.RightAlign()); err != nil {
			return false
		}
		if !bytes.Equal(response.ResponderKeyHash, hash.Sum(nil)) {
			return false
		}
	}
	return response.CheckSignatureFrom(signer) == nil
}
