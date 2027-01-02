// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package tls

import (
	"crypto"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/fips140"
	"crypto/mldsa"
	"crypto/rsa"
	"crypto/x509"
	"fmt"
	"internal/godebug"
)

// tlskex and tlsauth restrict the key exchanges and the authentication
// algorithms that can be negotiated, regardless of the Config.
var (
	kexPolicy  = policySetting("tlskex", "all")
	authPolicy = policySetting("tlsauth", "all")
)

func policySetting(name, defaultValue string) string {
	switch v := godebug.New(name).Value(); v {
	case "":
		return defaultValue
	case "all", "no256ecc":
		return v
	case "pq":
		// ML-DSA is not available in FIPS 140-3 module v1.0.0, so nothing
		// could satisfy tlsauth=pq.
		if name == "tlsauth" && fips140.Version() == "v1.0.0" {
			panic("crypto/tls: GODEBUG setting tlsauth=pq requires ML-DSA, which is not available in FIPS 140-3 module v1.0.0")
		}
		return v
	default:
		panic("crypto/tls: unknown GODEBUG setting " + name + "=" + v)
	}
}

// kexPolicyAllowsCurve reports whether the tlskex GODEBUG setting allows the
// key exchange c.
func kexPolicyAllowsCurve(c CurveID) bool {
	switch kexPolicy {
	case "all":
		return true
	case "no256ecc":
		switch c {
		case CurveP384, CurveP521,
			X25519MLKEM768, SecP256r1MLKEM768, SecP384r1MLKEM1024, MLKEM1024:
			return true
		}
		return false
	case "pq":
		switch c {
		case X25519MLKEM768, SecP256r1MLKEM768, SecP384r1MLKEM1024, MLKEM1024:
			return true
		}
		return false
	default:
		panic("tls: internal error: unknown tlskex policy")
	}
}

// kexPolicyAllowsKEM reports whether the tlskex GODEBUG setting allows the HPKE
// KEM with the given ID to be used for Encrypted Client Hello.
func kexPolicyAllowsKEM(id uint16) bool {
	switch kexPolicy {
	case "all":
		return true
	case "no256ecc":
		switch id {
		case 0x0011, // DHKEM(P-384, HKDF-SHA384)
			0x0012, // DHKEM(P-521, HKDF-SHA512)
			0x0041, // ML-KEM-768
			0x0042, // ML-KEM-1024
			0x0050, // MLKEM768-P256
			0x0051, // MLKEM1024-P384
			0x647a: // MLKEM768-X25519
			return true
		}
		return false
	case "pq":
		switch id {
		case 0x0041, // ML-KEM-768
			0x0042, // ML-KEM-1024
			0x0050, // MLKEM768-P256
			0x0051, // MLKEM1024-P384
			0x647a: // MLKEM768-X25519
			return true
		}
		return false
	default:
		panic("tls: internal error: unknown tlskex policy")
	}
}

// authPolicyAllowsSignatureAlgorithm reports whether the tlsauth GODEBUG
// setting allows the signature algorithm s at the given protocol version.
func authPolicyAllowsSignatureAlgorithm(version uint16, s SignatureScheme) bool {
	switch authPolicy {
	case "all":
		return true
	case "no256ecc":
		switch s {
		case MLDSA44, MLDSA65, MLDSA87,
			PSSWithSHA256, PSSWithSHA384, PSSWithSHA512,
			PKCS1WithSHA256, PKCS1WithSHA384, PKCS1WithSHA512,
			ECDSAWithP384AndSHA384, ECDSAWithP521AndSHA512:
			return true
		case ECDSAWithP256AndSHA256:
			// Before TLS 1.3, ECDSA algorithms are not constrained to a
			// curve, so this might be P-384 with SHA-256. The curve is
			// checked by authPolicyAllowsPublicKey.
			return version < VersionTLS13
		case PKCS1WithSHA1, ECDSAWithSHA1:
			// SHA-1 is not the concern of this setting: it is left to the
			// tlssha1 GODEBUG setting, and the ECDSA curve is checked by
			// authPolicyAllowsPublicKey.
			return true
		}
		return false
	case "pq":
		switch s {
		case MLDSA44, MLDSA65, MLDSA87:
			return true
		}
		return false
	default:
		panic("tls: internal error: unknown tlsauth policy")
	}
}

// authPolicyAllowsPublicKey reports whether the tlsauth GODEBUG setting allows
// certificates with the public key pub.
func authPolicyAllowsPublicKey(pub crypto.PublicKey) bool {
	switch authPolicy {
	case "all":
		return true
	case "no256ecc":
		switch pub := pub.(type) {
		case *rsa.PublicKey, *mldsa.PublicKey:
			return true
		case *ecdsa.PublicKey:
			return pub.Curve == elliptic.P384() || pub.Curve == elliptic.P521()
		}
		return false
	case "pq":
		_, ok := pub.(*mldsa.PublicKey)
		return ok
	default:
		panic("tls: internal error: unknown tlsauth policy")
	}
}

// policyError is the error for something rejected by the tlskex or tlsauth
// GODEBUG setting.
type policyError struct {
	setting string // "tlskex" or "tlsauth"
	value   string
	msg     string // what was rejected, such as "tls: certificate"
	tls13   bool   // whether it was rejected because value requires TLS 1.3
}

func (e *policyError) Error() string {
	if e.tls13 {
		return fmt.Sprintf("%s (GODEBUG setting %s=%s requires TLS 1.3)", e.msg, e.setting, e.value)
	}
	return fmt.Sprintf("%s is not allowed by GODEBUG setting %s=%s", e.msg, e.setting, e.value)
}

// authPolicyAllowedChains returns the chains in which every certificate has a
// public key allowed by the tlsauth GODEBUG setting. If this results in no
// chains it returns an error.
func authPolicyAllowedChains(chains [][]*x509.Certificate) ([][]*x509.Certificate, error) {
	if authPolicy == "all" {
		return chains, nil
	}

	permittedChains := make([][]*x509.Certificate, 0, len(chains))
chains:
	for _, chain := range chains {
		for _, cert := range chain {
			if !authPolicyAllowsPublicKey(cert.PublicKey) {
				continue chains
			}
		}
		permittedChains = append(permittedChains, chain)
	}

	if len(permittedChains) == 0 {
		return nil, &policyError{setting: "tlsauth", value: authPolicy, msg: "tls: certificate chain"}
	}

	return permittedChains, nil
}

// kexPolicyAllowsSession reports whether the tlskex GODEBUG setting allows
// resuming a session of the given version that was established with the
// key exchange curveID.
//
// Up to TLS 1.2, resumption reuses the master secret of the original
// connection, so the original key exchange must be allowed. A zero curveID
// is the RSA key exchange, which is allowed.
//
// In TLS 1.3, resumption runs a new key exchange, subject to tlskex, so
// sessions are always resumed. Two things still rest on the original key
// exchange, through the PSK:
//
//   - Early data. It is protected only by the original key exchange, not
//     the fresh key exchange subject to tlskex. We accept this.
//
//   - Authentication. The PSK replaces the certificate, and tickets from
//     resumed connections extend the session indefinitely, so breaking the
//     original key exchange allows impersonating the peer. We accept this.
//
// TODO(filippo, nealpatel): Determine what the acceptable tradeoff is here.
func kexPolicyAllowsSession(version uint16, curveID CurveID) bool {
	if version >= VersionTLS13 || curveID == 0 {
		return true
	}
	return kexPolicyAllowsCurve(curveID)
}

// authPolicySession returns a session with only the verified chains allowed by
// tlsauth, or nil if the session cannot be resumed. Filter before rechecking
// trust so that the chain that is still trusted must also satisfy tlsauth.
func authPolicySession(s *SessionState) *SessionState {
	if authPolicy == "all" || len(s.peerCertificates) == 0 {
		return s
	}
	if !authPolicyAllowsPublicKey(s.peerCertificates[0].PublicKey) {
		return nil
	}
	if len(s.verifiedChains) == 0 {
		return s // The certificate was not verified.
	}
	chains, err := authPolicyAllowedChains(s.verifiedChains)
	if err != nil {
		return nil
	}
	if len(chains) == len(s.verifiedChains) {
		return s
	}
	// The cache or UnwrapSession may share this state across connections.
	filtered := *s
	filtered.verifiedChains = chains
	return &filtered
}
