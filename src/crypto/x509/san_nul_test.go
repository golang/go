// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package x509

import (
	"strings"
	"testing"

	"golang.org/x/crypto/cryptobyte"
	cryptobyte_asn1 "golang.org/x/crypto/cryptobyte/asn1"
)

func TestParseSANExtensionRejectsNULInDNSName(t *testing.T) {
	build := func(name string) []byte {
		var b cryptobyte.Builder
		b.AddASN1(cryptobyte_asn1.SEQUENCE, func(b *cryptobyte.Builder) {
			b.AddASN1(cryptobyte_asn1.Tag(2).ContextSpecific(), func(b *cryptobyte.Builder) {
				b.AddBytes([]byte(name))
			})
		})
		der, err := b.Bytes()
		if err != nil {
			t.Fatal(err)
		}
		return der
	}

	if _, _, _, _, err := parseSANExtension(build("example.test")); err != nil {
		t.Fatalf("unexpected error for valid dNSName: %v", err)
	}
	_, _, _, _, err := parseSANExtension(build("a\x00bc.example.test"))
	if err == nil || !strings.Contains(err.Error(), "SAN dNSName is malformed") {
		t.Fatalf("expected malformed dNSName error for NUL byte, got %v", err)
	}
}
