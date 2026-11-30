// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.27 && !fips140v1.0

// The implementation is adapted from filippo.io/torchwood v0.10.0.

package note

import (
	"crypto/mldsa"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
	"time"

	"golang.org/x/mod/sumdb/tlog"
)

func mldsa44Verify(name string, key []byte) (func(msg, sig []byte) bool, error) {
	pub, err := mldsa.NewPublicKey(mldsa.MLDSA44(), key)
	if err != nil {
		return nil, errVerifierID
	}
	return func(msg, sig []byte) bool {
		if len(sig) != 8+mldsa.MLDSA44SignatureSize {
			return false
		}
		t := binary.BigEndian.Uint64(sig)
		if t > math.MaxInt64 {
			return false
		}
		sig = sig[8:]
		m, err := formatSubtreeV1(name, t, msg)
		if err != nil {
			return false
		}
		return mldsa.Verify(pub, m, sig, nil) == nil
	}, nil
}

func mldsa44Sign(name string, key []byte) ([]byte, func(msg []byte) ([]byte, error), error) {
	priv, err := mldsa.NewPrivateKey(mldsa.MLDSA44(), key)
	if err != nil {
		return nil, nil, errSignerID
	}
	pubkey := append([]byte{algMLDSA44}, priv.PublicKey().Bytes()...)
	sign := func(msg []byte) ([]byte, error) {
		t := uint64(time.Now().Unix())
		m, err := formatSubtreeV1(name, t, msg)
		if err != nil {
			return nil, err
		}
		s, err := priv.Sign(nil, m, nil)
		if err != nil {
			return nil, err
		}
		// The signature itself is encoded as timestamp || signature.
		sig := make([]byte, 0, 8+mldsa.MLDSA44SignatureSize)
		sig = binary.BigEndian.AppendUint64(sig, t)
		sig = append(sig, s...)
		return sig, nil
	}
	return pubkey, sign, nil
}

func formatSubtreeV1(name string, t uint64, msg []byte) ([]byte, error) {
	c, err := parseCheckpoint(string(msg))
	if err != nil {
		return nil, fmt.Errorf("message being signed is not a valid checkpoint: %w", err)
	}
	// Unsigned extension lines are dangerous, for now don't support them,
	// unless and until someone suggests a good/safe use case.
	if c.extension != "" {
		return nil, errors.New("ML-DSA cosignatures do not support checkpoints with extension lines")
	}
	if string(msg) != c.String() {
		return nil, errors.New("message being signed does not match parsed checkpoint")
	}
	return subtreeCosignedMessage(name, t, c.origin, 0, c.N, c.Hash)
}

// emptyHash is the hash of the empty tree and of empty subtrees, per
// RFC 6962, Section 2.1. It is the hash of the empty string.
var emptyHash = tlog.Hash(sha256.Sum256(nil))

func subtreeCosignedMessage(name string, t uint64, origin string, start, end int64, hash tlog.Hash) ([]byte, error) {
	// The signed message is in the following format
	//
	//	struct {
	//	    uint8 label[12] = "subtree/v1\n\0";
	//	    opaque cosigner_name<1..2^8-1>;
	//	    uint64 timestamp;
	//	    opaque log_origin<1..2^8-1>;
	//	    uint64 start;
	//	    uint64 end;
	//	    uint8 hash[32];
	//	} cosigned_message;
	if len(name) == 0 || len(name) > 255 {
		return nil, errors.New("cosigner name must be 1-255 bytes")
	}
	if t > math.MaxInt64 {
		return nil, errors.New("timestamp is too large")
	}
	if t != 0 && start != 0 {
		return nil, errors.New("timestamp must be zero for non-root subtrees")
	}
	if len(origin) == 0 || len(origin) > 255 {
		return nil, errors.New("log origin must be 1-255 bytes")
	}
	if start == end && hash != emptyHash {
		return nil, errors.New("the hash of an empty subtree must be the hash of the empty string")
	}

	b := make([]byte, 0, 12+1+len(name)+8+1+len(origin)+8+8+tlog.HashSize)
	b = append(b, "subtree/v1\n\x00"...)
	b = append(b, byte(len(name)))
	b = append(b, name...)
	b = binary.BigEndian.AppendUint64(b, t)
	b = append(b, byte(len(origin)))
	b = append(b, origin...)
	b = binary.BigEndian.AppendUint64(b, uint64(start))
	b = binary.BigEndian.AppendUint64(b, uint64(end))
	b = append(b, hash[:]...)
	return b, nil
}

const maxCheckpointSize = 1e6

// A checkpoint is a tree head to be formatted according to c2sp.org/tlog-checkpoint.
//
// A checkpoint looks like this:
//
//	example.com/origin
//	923748
//	nND/nri/U0xuHUrYSy0HtMeal2vzD9V4k/BO79C+QeI=
//
// It can be followed by extra extension lines.
type checkpoint struct {
	origin string
	tlog.Tree

	// Extension is empty or a sequence of non-empty lines,
	// each terminated by a newline character.
	extension string
}

// parseCheckpoint parses a c2sp.org/tlog-checkpoint payload without signatures.
func parseCheckpoint(text string) (checkpoint, error) {
	// This is an extended version of tlog.ParseTree.

	if strings.Count(text, "\n") < 3 || len(text) > maxCheckpointSize {
		return checkpoint{}, errors.New("malformed checkpoint")
	}
	if !strings.HasSuffix(text, "\n") {
		return checkpoint{}, errors.New("malformed checkpoint")
	}

	lines := strings.SplitN(text, "\n", 4)

	n, err := strconv.ParseInt(lines[1], 10, 64)
	if err != nil || n < 0 || lines[1] != strconv.FormatInt(n, 10) {
		return checkpoint{}, errors.New("malformed checkpoint")
	}

	h, err := base64.StdEncoding.DecodeString(lines[2])
	if err != nil || len(h) != tlog.HashSize {
		return checkpoint{}, errors.New("malformed checkpoint")
	}

	rest := lines[3]
	for rest != "" {
		before, after, found := strings.Cut(rest, "\n")
		if before == "" || !found {
			return checkpoint{}, errors.New("malformed checkpoint")
		}
		rest = after
	}

	var hash tlog.Hash
	copy(hash[:], h)
	return checkpoint{lines[0], tlog.Tree{N: n, Hash: hash}, lines[3]}, nil
}

func (c checkpoint) String() string {
	return fmt.Sprintf("%s\n%d\n%s\n%s",
		c.origin,
		c.N,
		base64.StdEncoding.EncodeToString(c.Hash[:]),
		c.extension,
	)
}

// generateMLDSA44Key generates an ML-DSA-44 signer and verifier key pair for a named server.
func generateMLDSA44Key(rand io.Reader, name string) (skey, vkey string, err error) {
	seed := make([]byte, mldsa.PrivateKeySize)
	if _, err := io.ReadFull(rand, seed); err != nil {
		return "", "", err
	}
	priv, err := mldsa.NewPrivateKey(mldsa.MLDSA44(), seed)
	if err != nil {
		return "", "", err
	}
	pubkey := append([]byte{algMLDSA44}, priv.PublicKey().Bytes()...)
	privkey := append([]byte{algMLDSA44}, seed...)
	h := keyHash(name, pubkey)

	skey = fmt.Sprintf("PRIVATE+KEY+%s+%08x+%s", name, h, base64.StdEncoding.EncodeToString(privkey))
	vkey = fmt.Sprintf("%s+%08x+%s", name, h, base64.StdEncoding.EncodeToString(pubkey))
	return skey, vkey, nil
}

// newMLDSA44VerifierKey returns an encoded verifier key using the given name
// and ML-DSA-44 public key.
func newMLDSA44VerifierKey(name string, key *mldsa.PublicKey) (string, error) {
	if key == nil || key.Parameters() != mldsa.MLDSA44() {
		return "", fmt.Errorf("invalid ML-DSA-44 public key")
	}

	pubkey := append([]byte{algMLDSA44}, key.Bytes()...)
	hash := keyHash(name, pubkey)

	b64Key := base64.StdEncoding.EncodeToString(pubkey)
	return fmt.Sprintf("%s+%08x+%s", name, hash, b64Key), nil
}
