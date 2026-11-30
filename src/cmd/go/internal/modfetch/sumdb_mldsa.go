// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !cmd_go_bootstrap && !fips140v1.0

// ML-DSA-44 note signing and verification for Go 1.26, where crypto/mldsa is
// not yet a public package and golang.org/x/mod/sumdb/note cannot import
// crypto/internal/fips140/mldsa.
//
// The key-parsing wrappers (newNoteVerifier, newNoteSigner, and helpers) are
// adapted from golang.org/x/mod/sumdb/note/note.go to handle algMLDSA44 while
// delegating other algorithms to the vendored note package.
//
// The ML-DSA-44 signing, verification, and checkpoint formatting code below
// (starting at mldsa44Verify) is copied verbatim from
// golang.org/x/mod/sumdb/note/mldsa.go (adapted from filippo.io/torchwood
// v0.10.0), with only crypto/mldsa calls renamed to crypto/internal/fips140/mldsa
// and unused test helpers omitted.

package modfetch

import (
	"crypto/internal/fips140/mldsa"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"golang.org/x/mod/sumdb/note"
	"golang.org/x/mod/sumdb/tlog"
)

var (
	errNoteVerifierID = errors.New("malformed verifier id")
	errNoteSignerHash = errors.New("invalid verifier hash")
)

const algMLDSA44 = 6

type mldsa44PrivateKey = mldsa.PrivateKey

func generateMLDSA44Key() (*mldsa44PrivateKey, error) {
	return mldsa.GenerateKey44(), nil
}

// newNoteVerifier wraps note.NewVerifier to add support for ML-DSA-44 keys.
func newNoteVerifier(vkey string) (note.Verifier, error) {
	v, err := note.NewVerifier(vkey)
	if err == nil {
		return v, nil
	}
	name, rest, _ := strings.Cut(vkey, "+")
	hash16, key64, _ := strings.Cut(rest, "+")
	hash, err1 := strconv.ParseUint(hash16, 16, 32)
	key, err2 := base64.StdEncoding.DecodeString(key64)
	if len(hash16) != 8 || err1 != nil || err2 != nil || !isValidNoteName(name) || len(key) == 0 {
		return nil, err
	}
	if uint32(hash) != noteKeyHash(name, key) {
		return nil, err
	}
	if key[0] != algMLDSA44 {
		return nil, err
	}
	verify, err := mldsa44Verify(name, key[1:])
	if err != nil {
		return nil, err
	}
	return &mldsaNoteVerifier{
		name:   name,
		hash:   uint32(hash),
		verify: verify,
	}, nil
}

// newNoteSigner wraps note.NewSigner to add support for ML-DSA-44 keys.
func newNoteSigner(skey string) (note.Signer, error) {
	s, err := note.NewSigner(skey)
	if err == nil {
		return s, nil
	}
	priv1, rest, _ := strings.Cut(skey, "+")
	priv2, rest, _ := strings.Cut(rest, "+")
	name, rest, _ := strings.Cut(rest, "+")
	hash16, key64, _ := strings.Cut(rest, "+")
	hash, err1 := strconv.ParseUint(hash16, 16, 32)
	key, err2 := base64.StdEncoding.DecodeString(key64)
	if priv1 != "PRIVATE" || priv2 != "KEY" || len(hash16) != 8 || err1 != nil || err2 != nil || !isValidNoteName(name) || len(key) == 0 {
		return nil, err
	}
	if key[0] != algMLDSA44 {
		return nil, err
	}
	pubkey, sign, err := mldsa44Sign(name, key[1:])
	if err != nil {
		return nil, err
	}
	if uint32(hash) != noteKeyHash(name, pubkey) {
		return nil, errNoteSignerHash
	}
	return &mldsaNoteSigner{
		name: name,
		hash: uint32(hash),
		sign: sign,
	}, nil
}

type mldsaNoteVerifier struct {
	name   string
	hash   uint32
	verify func([]byte, []byte) bool
}

func (v *mldsaNoteVerifier) Name() string                { return v.name }
func (v *mldsaNoteVerifier) KeyHash() uint32             { return v.hash }
func (v *mldsaNoteVerifier) Verify(msg, sig []byte) bool { return v.verify(msg, sig) }

type mldsaNoteSigner struct {
	name string
	hash uint32
	sign func([]byte) ([]byte, error)
}

func (s *mldsaNoteSigner) Name() string                    { return s.name }
func (s *mldsaNoteSigner) KeyHash() uint32                 { return s.hash }
func (s *mldsaNoteSigner) Sign(msg []byte) ([]byte, error) { return s.sign(msg) }

func noteKeyHash(name string, key []byte) uint32 {
	h := sha256.New()
	h.Write([]byte(name))
	h.Write([]byte("\n"))
	h.Write(key)
	sum := h.Sum(nil)
	return binary.BigEndian.Uint32(sum)
}

func isValidNoteName(name string) bool {
	return name != "" && utf8.ValidString(name) && strings.IndexFunc(name, unicode.IsSpace) < 0 && !strings.Contains(name, "+")
}

// The code below is copied verbatim from golang.org/x/mod/sumdb/note/mldsa.go,
// with only crypto/mldsa calls renamed to crypto/internal/fips140/mldsa.

func mldsa44Verify(name string, key []byte) (func(msg, sig []byte) bool, error) {
	pub, err := mldsa.NewPublicKey44(key)
	if err != nil {
		return nil, errNoteVerifierID
	}
	return func(msg, sig []byte) bool {
		if len(sig) != 8+mldsa.SignatureSize44 {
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
		return mldsa.Verify(pub, m, sig, "") == nil
	}, nil
}

func mldsa44Sign(name string, key []byte) ([]byte, func(msg []byte) ([]byte, error), error) {
	priv, err := mldsa.NewPrivateKey44(key)
	if err != nil {
		return nil, nil, errNoteVerifierID
	}
	pubkey := append([]byte{algMLDSA44}, priv.PublicKey().Bytes()...)
	sign := func(msg []byte) ([]byte, error) {
		t := uint64(time.Now().Unix())
		m, err := formatSubtreeV1(name, t, msg)
		if err != nil {
			return nil, err
		}
		s, err := mldsa.Sign(priv, m, "")
		if err != nil {
			return nil, err
		}
		// The signature itself is encoded as timestamp || signature.
		sig := make([]byte, 0, 8+mldsa.SignatureSize44)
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
