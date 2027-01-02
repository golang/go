// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !js && !wasip1

package modfetch

import (
	"bytes"
	"context"
	"crypto/fips140"
	"crypto/mldsa"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"internal/testenv"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"cmd/go/internal/cfg"

	"golang.org/x/mod/module"
	"golang.org/x/mod/sumdb"
	"golang.org/x/mod/sumdb/dirhash"
	"golang.org/x/mod/sumdb/note"
	"golang.org/x/mod/sumdb/tlog"
	modzip "golang.org/x/mod/zip"
)

func TestUnzipVerify(t *testing.T) {
	var (
		ctx = t.Context()
		src = t.TempDir()
		mod = module.Version{Path: "example.com/unzip", Version: "v1.0.0"}
	)
	if err := os.WriteFile(filepath.Join(src, "go.mod"), []byte("module example.com/unzip\n"), 0o666); err != nil {
		t.Fatal(err)
	}

	zipfile := filepath.Join(t.TempDir(), "v1.0.0.zip")
	zf, err := os.Create(zipfile)
	if err != nil {
		t.Fatal(err)
	}
	if err := modzip.CreateFromDir(zf, mod, src); err != nil {
		t.Fatal(err)
	}
	if err := zf.Close(); err != nil {
		t.Fatal(err)
	}
	ziphash, err := dirhash.HashZip(zipfile, dirhash.DefaultHash)
	if err != nil {
		t.Fatal(err)
	}

	unzip := func(verify func() error) (string, error) {
		dir, err := NewFetcher().Unzip(ctx, mod, zipfile, ziphash, verify)
		if dir != "" {
			t.Cleanup(func() { RemoveAll(dir) })
		}
		return dir, err
	}

	var (
		errVerify      = errors.New("verify failed")
		verifyFnFails  = func() error { return errVerify }
		verifyFnPasses = func() error { return nil }
	)
	if _, err := unzip(verifyFnFails); !errors.Is(err, errVerify) {
		t.Fatalf("unzip with empty cache: got %v, want %v", err, errVerify)
	}
	if _, err := DownloadDir(ctx, mod); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("DownloadDir after failed verify: got %v, want %v", err, fs.ErrNotExist)
	}

	if _, err := unzip(verifyFnPasses); err != nil {
		t.Fatal(err)
	}
	if _, err := DownloadDir(ctx, mod); err != nil {
		t.Fatal(err)
	}
	if ok, err := haveZipHash(ctx, mod, ziphash); err != nil || !ok {
		t.Fatalf("haveZipHash = (%v, %v), want (true, nil)", ok, err)
	}

	if _, err := unzip(verifyFnFails); err != nil {
		t.Fatalf("unzip with cached copy: got %v, want nil", err)
	}

	if err := writeZipHash(ctx, mod, "h1:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="); err != nil {
		t.Fatal(err)
	}
	if _, err := unzip(verifyFnFails); !errors.Is(err, errVerify) {
		t.Fatalf("unzip with mismatched ziphash: got %v, want %v", err, errVerify)
	}
	if _, err := DownloadDir(ctx, mod); err != nil {
		t.Fatal(err)
	}

	if _, err := unzip(verifyFnPasses); err != nil {
		t.Fatal(err)
	}
	if _, err := DownloadDir(ctx, mod); err != nil {
		t.Fatal(err)
	}

	if ok, err := haveZipHash(ctx, mod, ziphash); err != nil || !ok {
		t.Errorf("haveZipHash after re-unpack: got (%v, %v), want (true, nil)", ok, err)
	}
}

func TestKnownGOSUMDB(t *testing.T) {
	for host, keys := range knownGOSUMDB {
		if len(keys) == 0 {
			t.Errorf("knownGOSUMDB[%q] has no keys", host)
		}
		for i, vkey := range keys {
			v, err := note.NewVerifier(vkey)
			if err != nil {
				t.Errorf("knownGOSUMDB[%q][%d]: note.NewVerifier failed: %v", host, i, err)
				continue
			}
			if v.Name() != host {
				t.Errorf("knownGOSUMDB[%q][%d] name = %q, want %q", host, i, v.Name(), host)
			}
		}
	}
}

// multiSignServer wraps sumdb.TestServer to sign tree heads with a
// configurable list of note signers. Changing sumdb.TestServer requires a
// proposal, so we do this for now.
// TODO: support multiple signers in sumdb.TestServer.
type multiSignServer struct {
	*sumdb.TestServer
	url      string
	requests atomic.Int64

	mu      sync.Mutex
	signers []note.Signer
}

func (s *multiSignServer) Signed(ctx context.Context) ([]byte, error) {
	msg, err := s.TestServer.Signed(ctx)
	if err != nil {
		return nil, err
	}
	text, _, _ := bytes.Cut(msg, []byte("\n\n"))
	s.mu.Lock()
	defer s.mu.Unlock()
	return note.Sign(&note.Note{Text: string(text) + "\n"}, s.signers...)
}

func (s *multiSignServer) setSigners(signers ...note.Signer) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.signers = signers
}

// mustMLDSA44TestKey generates an ML-DSA-44 note signer/verifier key pair
// (note.GenerateKey only supports Ed25519).
func mustMLDSA44TestKey(t *testing.T, name string) (skey, vkey string) {
	t.Helper()
	const algMLDSA44 = 6
	priv, err := mldsa.GenerateKey(mldsa.MLDSA44())
	if err != nil {
		t.Fatal(err)
	}
	pub := append([]byte{algMLDSA44}, priv.PublicKey().Bytes()...)
	seed := append([]byte{algMLDSA44}, priv.Bytes()...)
	h := sha256.New()
	fmt.Fprintf(h, "%s\n", name)
	h.Write(pub)
	hash := binary.BigEndian.Uint32(h.Sum(nil))
	skey = fmt.Sprintf("PRIVATE+KEY+%s+%08x+%s", name, hash, base64.StdEncoding.EncodeToString(seed))
	vkey = fmt.Sprintf("%s+%08x+%s", name, hash, base64.StdEncoding.EncodeToString(pub))
	return skey, vkey
}

func TestSumDBKeyTransition(t *testing.T) {
	if strings.HasPrefix(fips140.Version(), "v1.0.") {
		t.Skipf("ML-DSA-44 is unavailable for GOFIPS140=%s", fips140.Version())
	}
	const name = "sum.example.com"
	mustKeyPair := func(skey, vkey string) (note.Signer, note.Verifier) {
		t.Helper()
		s, err := note.NewSigner(skey)
		if err != nil {
			t.Fatal(err)
		}
		v, err := note.NewVerifier(vkey)
		if err != nil {
			t.Fatal(err)
		}
		return s, v
	}
	edSKey, edVKey, err := note.GenerateKey(rand.Reader, name)
	if err != nil {
		t.Fatal(err)
	}
	edSigner, edVerifier := mustKeyPair(edSKey, edVKey)
	mlSKey, mlVKey := mustMLDSA44TestKey(t, name)
	mlSigner, mlVerifier := mustKeyPair(mlSKey, mlVKey)

	edKeys := []string{edVKey}
	hybridKeys := []string{mlVKey, edVKey}
	bothVerifiers := note.VerifierList(edVerifier, mlVerifier)

	modA := module.Version{Path: "example.com/a", Version: "v1.0.0"}
	modB := module.Version{Path: "example.com/b", Version: "v1.0.0"}
	records := map[module.Version]string{
		modA: "example.com/a v1.0.0 h1:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa=\nexample.com/a v1.0.0/go.mod h1:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb=\n",
		modB: "example.com/b v1.0.0 h1:ccccccccccccccccccccccccccccccccccccccccccc=\nexample.com/b v1.0.0/go.mod h1:ddddddddddddddddddddddddddddddddddddddddddd=\n",
	}

	prevGOSUMDB := cfg.GOSUMDB
	t.Cleanup(func() {
		delete(knownGOSUMDB, name)
		cfg.GOSUMDB = prevGOSUMDB
		dbOnce = sync.Once{}
	})

	// cfg.SumdbDir and cfg.GOMODCACHE are temp dirs set by TestMain.
	var (
		latestPath = filepath.Join(cfg.SumdbDir, name, "latest")
		cacheDir   = filepath.Join(cfg.GOMODCACHE, "cache/download/sumdb", name)
	)
	// clearCache makes the go command forget everything about the database.
	clearCache := func(t *testing.T) {
		t.Helper()
		for _, dir := range []string{filepath.Dir(latestPath), cacheDir} {
			if err := os.RemoveAll(dir); err != nil {
				t.Fatal(err)
			}
		}
	}
	newServer := func(t *testing.T, recs map[module.Version]string, signers ...note.Signer) *multiSignServer {
		t.Helper()
		ops := &multiSignServer{
			TestServer: sumdb.NewTestServer(edSKey, func(path, vers string) ([]byte, error) {
				rec, ok := recs[module.Version{Path: path, Version: vers}]
				if !ok {
					return nil, fs.ErrNotExist
				}
				return []byte(rec), nil
			}),
			signers: signers,
		}
		h := sumdb.NewServer(ops)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			ops.requests.Add(1)
			h.ServeHTTP(w, r)
		}))
		t.Cleanup(srv.Close)
		ops.url = srv.URL
		return ops
	}
	// lookup looks up mod like a new go command whose knownGOSUMDB entry for
	// the test database is keys. We need to use knownGOSUMDB since support for
	// multiple keys is only available to knownGOSUMDB currently.
	lookup := func(srv *multiSignServer, keys []string, mod module.Version) (string, []string, error) {
		knownGOSUMDB[name] = keys
		cfg.GOSUMDB = name + " " + srv.url
		dbOnce = sync.Once{}
		return lookupSumDB(mod)
	}
	mustLookup := func(t *testing.T, srv *multiSignServer, keys []string, mod module.Version) {
		t.Helper()
		if _, _, err := lookup(srv, keys, mod); err != nil {
			t.Fatalf("lookupSumDB(%v) = %v, want nil", mod, err)
		}
	}
	verifyDualSigned := func(t *testing.T, msg []byte) {
		t.Helper()
		n, err := note.Open(msg, bothVerifiers)
		if err != nil {
			t.Fatalf("note.Open: %v", err)
		}
		if len(n.Sigs) != 2 {
			t.Errorf("verified %d signatures, want 2", len(n.Sigs))
		}
	}

	t.Run("fresh_lookup", func(t *testing.T) {
		clearCache(t)
		srv := newServer(t, records, edSigner, mlSigner)

		dbname, lines, err := lookup(srv, hybridKeys, modA)
		if err != nil {
			t.Fatalf("lookupSumDB(%v) = %v, want nil", modA, err)
		}
		if dbname != name {
			t.Fatalf("dbname = %q, want %q", dbname, name)
		}
		if len(lines) != 1 || !strings.HasPrefix(lines[0], "example.com/a v1.0.0 h1:") {
			t.Fatalf("lines = %v, want example.com/a hash", lines)
		}
		// Nothing is cached, so the record has to come from the server:
		// one /lookup/ and one /tile/ request in total, not one of each
		// per key.
		if got := srv.requests.Swap(0); got != 2 {
			t.Errorf("remote requests = %d, want 2", got)
		}
		latestData, err := os.ReadFile(latestPath)
		if err != nil {
			t.Fatal(err)
		}
		verifyDualSigned(t, latestData)

		// A second go command finds the dual-signed record in its cache
		// and does not ask the server again.
		mustLookup(t, srv, hybridKeys, modA)
		if got := srv.requests.Swap(0); got != 0 {
			t.Errorf("remote requests on cache hit = %d, want 0", got)
		}
	})

	t.Run("reject_incomplete_remote", func(t *testing.T) {
		for _, tc := range []struct {
			name      string
			signers   []note.Signer
			failedKey note.Verifier
		}{
			{"ed25519_only", []note.Signer{edSigner}, mlVerifier},
			{"mldsa_only", []note.Signer{mlSigner}, edVerifier},
		} {
			t.Run(tc.name, func(t *testing.T) {
				clearCache(t)
				srv := newServer(t, records, tc.signers...)
				wantKey := fmt.Sprintf("using key %s+%08x", tc.failedKey.Name(), tc.failedKey.KeyHash())
				if _, _, err := lookup(srv, hybridKeys, modA); err == nil || !strings.Contains(err.Error(), wantKey) || !strings.Contains(err.Error(), "reading tree note") {
					t.Fatalf("lookupSumDB(%v) = %v, want error mentioning %q and reading tree note", modA, err, wantKey)
				}

				// Neither /lookup/, /tile/, nor /latest should be persisted on failure.
				if _, err := os.Stat(cacheDir); !errors.Is(err, fs.ErrNotExist) {
					t.Errorf("modcache dir exists after failure (err=%v), want not exist", err)
				}
				if _, err := os.Stat(latestPath); !errors.Is(err, fs.ErrNotExist) {
					t.Errorf("/latest exists after failure (err=%v), want not exist", err)
				}

				// Recover cleanly once the server serves dual-signed responses.
				srv.setSigners(edSigner, mlSigner)
				mustLookup(t, srv, hybridKeys, modA)
			})
		}
	})

	t.Run("upgrade_legacy_latest", func(t *testing.T) {
		clearCache(t)
		srv := newServer(t, records, edSigner)

		// Seed an Ed25519-only /latest (N=1) via an older toolchain.
		mustLookup(t, srv, edKeys, modA)

		// A newer toolchain has no record for modB, so it asks the server
		// (one /lookup/ and one /tile/). It checks the answer against the
		// legacy /latest and then saves a dual-signed /latest.
		srv.setSigners(edSigner, mlSigner)
		srv.requests.Store(0)
		mustLookup(t, srv, hybridKeys, modB)
		if got := srv.requests.Swap(0); got != 2 {
			t.Errorf("remote requests on upgrade = %d, want 2", got)
		}
		latestData, err := os.ReadFile(latestPath)
		if err != nil {
			t.Fatal(err)
		}
		verifyDualSigned(t, latestData)

		// An older toolchain can still use the upgraded /latest and the
		// cached record, so it does not ask the server.
		mustLookup(t, srv, edKeys, modB)
		if got := srv.requests.Swap(0); got != 0 {
			t.Errorf("remote requests from older toolchain = %d, want 0", got)
		}
	})

	t.Run("refresh_legacy_cached_lookup", func(t *testing.T) {
		clearCache(t)
		srv := newServer(t, records, edSigner)
		mustLookup(t, srv, edKeys, modA)

		// The cached /lookup/ has no ML-DSA signature, so a newer toolchain
		// must not trust it: it fetches the record again (one /lookup/, the
		// cached tile is reused) and saves the dual-signed response.
		srv.setSigners(edSigner, mlSigner)
		srv.requests.Store(0)
		mustLookup(t, srv, hybridKeys, modA)
		if got := srv.requests.Swap(0); got != 1 {
			t.Errorf("remote requests on stale cache refresh = %d, want 1", got)
		}
		updated, err := os.ReadFile(filepath.Join(cacheDir, "lookup/example.com/a@v1.0.0"))
		if err != nil {
			t.Fatal(err)
		}
		_, _, treeMsg, err := tlog.ParseRecord(updated)
		if err != nil {
			t.Fatal(err)
		}
		verifyDualSigned(t, treeMsg)

		// The next go command finds the dual-signed record in its cache
		// and does not ask the server again.
		mustLookup(t, srv, hybridKeys, modA)
		if got := srv.requests.Swap(0); got != 0 {
			t.Errorf("remote requests on cache hit = %d, want 0", got)
		}
	})

	t.Run("detect_forked_latest", func(t *testing.T) {
		forkedRecords := map[module.Version]string{
			modA: "example.com/a v1.0.0 h1:zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz=\n",
		}
		for _, tc := range []struct {
			name        string
			seedSigners []note.Signer
			seedKeys    []string
		}{
			{"legacy_ed25519", []note.Signer{edSigner}, edKeys},
			{"dual_signed", []note.Signer{edSigner, mlSigner}, hybridKeys},
		} {
			t.Run(tc.name, func(t *testing.T) {
				if os.Getenv("GO_TEST_SUMDB_FORK") == "" {
					// The go command exits the process when it detects a
					// fork, so the case below runs in a child: this test
					// binary, re-run for just this case with
					// GO_TEST_SUMDB_FORK=1. Here in the parent we only check
					// that the child exits with SECURITY ERROR. The child
					// exits without cleaning up, so give it its own temp dir.
					tmp := t.TempDir()
					cmd := testenv.Command(t, testenv.Executable(t), "-test.run=^"+t.Name()+"$")
					cmd.Env = append(cmd.Environ(), "GO_TEST_SUMDB_FORK=1", "TMPDIR="+tmp, "TMP="+tmp)
					if out, err := cmd.CombinedOutput(); err == nil || !bytes.Contains(out, []byte("SECURITY ERROR")) {
						t.Fatalf("lookup after fork: err = %v, want exit with SECURITY ERROR\n%s", err, out)
					}
					return
				}
				clearCache(t)

				// Seed a forked /latest (N=1, wrong hash for modA).
				forked := newServer(t, forkedRecords, tc.seedSigners...)
				mustLookup(t, forked, tc.seedKeys, modA)

				// The honest server has a different record for modA, so its
				// tree does not extend the forked /latest.
				honest := newServer(t, records, edSigner, mlSigner)
				if _, err := honest.Lookup(t.Context(), modA); err != nil {
					t.Fatal(err)
				}

				// The go command must exit here with SECURITY ERROR, which
				// the parent checks for. If this returned, the child would
				// pass and the parent would fail.
				lookup(honest, hybridKeys, modB)
			})
		}
	})

	t.Run("corrupted_latest", func(t *testing.T) {
		clearCache(t)
		srv := newServer(t, records, edSigner, mlSigner)

		if err := os.MkdirAll(filepath.Dir(latestPath), 0o777); err != nil {
			t.Fatal(err)
		}
		const corrupt = "not a valid signed tree head\n"
		if err := os.WriteFile(latestPath, []byte(corrupt), 0o666); err != nil {
			t.Fatal(err)
		}

		// The go command must fail on the unreadable /latest without hitting
		// the server and must not overwrite it.
		if _, _, err := lookup(srv, hybridKeys, modA); err == nil || !strings.Contains(err.Error(), "reading tree note") {
			t.Fatalf("lookupSumDB(%v) = %v, want note verification error", modA, err)
		}
		if got := srv.requests.Load(); got != 0 {
			t.Errorf("remote requests = %d, want 0", got)
		}
		got, err := os.ReadFile(latestPath)
		if err != nil {
			t.Fatal(err)
		}
		if string(got) != corrupt {
			t.Errorf("corrupted /latest was overwritten: got %q, want %q", got, corrupt)
		}
	})
}
