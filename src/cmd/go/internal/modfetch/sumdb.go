// Copyright 2019 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Go checksum database lookup

//go:build !cmd_go_bootstrap

package modfetch

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"cmd/go/internal/base"
	"cmd/go/internal/cfg"
	"cmd/go/internal/lockedfile"
	"cmd/go/internal/web"

	"golang.org/x/mod/module"
	"golang.org/x/mod/sumdb"
	"golang.org/x/mod/sumdb/note"
	"golang.org/x/mod/sumdb/tlog"
)

// useSumDB reports whether to use the Go checksum database for the given module.
func useSumDB(mod module.Version) bool {
	if mod.Path == "golang.org/toolchain" {
		must := true
		// Toolchain downloads must be verified against the checksum database,
		// even if GOSUMDB=off or GONOSUMDB matches the pattern.
		// If GOSUMDB=off, then the eventual lookup will fail
		// with a good error message.

		// Exception #1: using GOPROXY=file:// to test a distpack.
		if strings.HasPrefix(cfg.GOPROXY, "file://") && !strings.ContainsAny(cfg.GOPROXY, ",|") {
			must = false
		}
		// Exception #2: the Go proxy+checksum database cannot check itself
		// while doing the initial download.
		if strings.Contains(os.Getenv("GIT_HTTP_USER_AGENT"), "proxy.golang.org") {
			must = false
		}

		// Another potential exception would be GOPROXY=direct,
		// but that would make toolchain downloads only as secure
		// as HTTPS, and in particular they'd be susceptible to MITM
		// attacks on systems with less-than-trustworthy root certificates.
		// The checksum database provides a stronger guarantee,
		// so we don't make that exception.

		// Otherwise, require the checksum database.
		if must {
			return true
		}
	}
	return cfg.GOSUMDB != "off" && !module.MatchPrefixPatterns(cfg.GONOSUMDB, mod.Path)
}

// lookupSumDB returns the Go checksum database's go.sum lines for the given module,
// along with the name of the database.
func lookupSumDB(mod module.Version) (dbname string, lines []string, err error) {
	dbOnce.Do(func() {
		dbName, dbs, dbErr = dbDial()
	})
	if dbErr != nil {
		return "", nil, dbErr
	}
	if len(dbs) == 0 {
		return dbName, nil, fmt.Errorf("no checksum database verifiers for %s", dbName)
	}
	for i, db := range dbs {
		l, err := db.Lookup(mod.Path, mod.Version)
		if err != nil {
			if len(dbs) > 1 {
				return dbName, nil, fmt.Errorf("using key %s: %w", db.keyID, err)
			}
			return dbName, nil, err
		}
		if i == 0 {
			lines = l
			continue
		}
		if !slices.Equal(lines, l) {
			return dbName, nil, fmt.Errorf("inconsistent checksum database responses for %s@%s", mod.Path, mod.Version)
		}
	}
	return dbName, lines, nil
}

var (
	dbOnce sync.Once
	dbName string
	dbs    []*dbClient
	dbErr  error
)

func dbDial() (dbName string, dbs []*dbClient, err error) {
	// $GOSUMDB can be "key" or "key url",
	// and the key can be a full verifier key
	// or a host on our list of known keys.

	// Special case: sum.golang.google.cn
	// is an alias, reachable inside mainland China,
	// for sum.golang.org. If there are more
	// of these we should add a map like knownGOSUMDB.
	gosumdb := cfg.GOSUMDB
	if gosumdb == "sum.golang.google.cn" {
		gosumdb = "sum.golang.org https://sum.golang.google.cn"
	}

	if gosumdb == "off" {
		return "", nil, fmt.Errorf("checksum database disabled by GOSUMDB=off")
	}

	fields := strings.Fields(gosumdb)
	if len(fields) == 0 {
		return "", nil, fmt.Errorf("missing GOSUMDB")
	}
	if len(fields) > 2 {
		return "", nil, fmt.Errorf("invalid GOSUMDB: too many fields")
	}
	keys, ok := knownGOSUMDB[fields[0]]
	if !ok {
		keys = []string{fields[0]}
	}
	vkey, err := newNoteVerifier(keys[len(keys)-1])
	if err != nil {
		return "", nil, fmt.Errorf("invalid GOSUMDB: %v", err)
	}
	name := vkey.Name()

	// No funny business in the database name.
	direct, err := url.Parse("https://" + name)
	if err != nil || strings.HasSuffix(name, "/") || *direct != (url.URL{Scheme: "https", Host: direct.Host, Path: direct.Path, RawPath: direct.RawPath}) || direct.RawPath != "" || direct.Host == "" {
		return "", nil, fmt.Errorf("invalid sumdb name (must be host[/path]): %s %+v", name, *direct)
	}

	// Determine how to get to database.
	var base *url.URL
	if len(fields) >= 2 {
		// Use explicit alternate URL listed in $GOSUMDB,
		// bypassing both the default URL derivation and any proxies.
		u, err := url.Parse(fields[1])
		if err != nil {
			return "", nil, fmt.Errorf("invalid GOSUMDB URL: %v", err)
		}
		base = u
	}

	dbs, err = newDBClients(&dbBase{name: name, direct: direct, base: base}, keys)
	if err != nil {
		return "", nil, err
	}
	return name, dbs, nil
}

// newDBClients returns one dbClient per key in keys, in sequential
// verification order (newest to oldest). Clients for newer keys must run first
// so they can potentially refresh stale cached /lookup/ responses that do not
// include all the signatures. This avoids duplicative HTTP calls to SumDB.
//
// TODO: GOSUMDB env variable currently does not support specifying multiple
// keys. Adding support for this seems reasonable.
func newDBClients(shared *dbBase, keys []string) ([]*dbClient, error) {
	clients := make([]*dbClient, len(keys))
	for i, k := range keys {
		v, err := newNoteVerifier(k)
		if err != nil {
			return nil, fmt.Errorf("invalid GOSUMDB: %v", err)
		}
		c := &dbClient{
			dbBase:      shared,
			key:         k,
			keyID:       fmt.Sprintf("%s+%08x", v.Name(), v.KeyHash()),
			verifiers:   note.VerifierList(v),
			isOldestKey: i == len(keys)-1,
		}
		c.sumdbClient = newSumDBClient(c)
		clients[i] = c
	}
	return clients, nil
}

// dbBase holds state shared across dbClients for the same database, such as
// proxy probing (/supported) and in-memory caching of freshly fetched
// responses between clients.
type dbBase struct {
	name   string
	direct *url.URL

	once    sync.Once
	base    *url.URL
	baseErr error

	// remoteCache maps cache file names (c.name + path) to /lookup/ and /tile/
	// responses verified by newer keys, so the oldest key can reuse them
	// without duplicate HTTP calls and persist them to disk only after all
	// keys have verified them.
	remoteCache sync.Map // map[string][]byte
}

type dbClient struct {
	*sumdbClient
	*dbBase
	key       string
	keyID     string
	verifiers note.Verifiers
	// isOldestKey is true for the oldest / final key in keys.
	// The oldest key runs last, owns writing on-disk caches (/latest,
	// /lookup/, and /tile/), and verifies /latest and /lookup/ normally.
	// Newer keys run first, treat missing signatures in cached /latest and
	// /lookup/ as cache misses, and pass freshly fetched responses to
	// subsequent clients via remoteCache instead of writing to disk.
	isOldestKey bool
}

func (c *dbClient) ReadRemote(path string) ([]byte, error) {
	if v, ok := c.remoteCache.Load(c.name + path); ok {
		return v.([]byte), nil
	}
	c.once.Do(c.initBase)
	if c.baseErr != nil {
		return nil, c.baseErr
	}

	var data []byte
	start := time.Now()
	targ := web.Join(c.base, path)
	data, err := web.GetBytes(targ)
	if false {
		fmt.Fprintf(os.Stderr, "%.3fs %s\n", time.Since(start).Seconds(), targ.Redacted())
	}
	return data, err
}

// initBase determines the base URL for connecting to the database.
// Determining the URL requires sending network traffic to proxies,
// so this work is delayed until we need to download something from
// the database. If everything we need is in the local cache and
// c.ReadRemote is never called, we will never do this work.
func (c *dbBase) initBase() {
	if c.base != nil {
		return
	}

	// Try proxies in turn until we find out how to connect to this database.
	//
	// Before accessing any checksum database URL using a proxy, the proxy
	// client should first fetch <proxyURL>/sumdb/<sumdb-name>/supported.
	//
	// If that request returns a successful (HTTP 200) response, then the proxy
	// supports proxying checksum database requests. In that case, the client
	// should use the proxied access method only, never falling back to a direct
	// connection to the database.
	//
	// If the /sumdb/<sumdb-name>/supported check fails with a “not found” (HTTP
	// 404) or “gone” (HTTP 410) response, or if the proxy is configured to fall
	// back on errors, the client will try the next proxy. If there are no
	// proxies left or if the proxy is "direct" or "off", the client should
	// connect directly to that database.
	//
	// Any other response is treated as the database being unavailable.
	//
	// See https://golang.org/design/25530-sumdb#proxying-a-checksum-database.
	err := TryProxies(func(proxy string) error {
		switch proxy {
		case "noproxy":
			return errUseProxy
		case "direct", "off":
			return errProxyOff
		default:
			proxyURL, err := url.Parse(proxy)
			if err != nil {
				return err
			}
			if _, err := web.GetBytes(web.Join(proxyURL, "sumdb/"+c.name+"/supported")); err != nil {
				return err
			}
			// Success! This proxy will help us.
			c.base = web.Join(proxyURL, "sumdb/"+c.name)
			return nil
		}
	})
	if errors.Is(err, fs.ErrNotExist) {
		// No proxies, or all proxies failed (with 404, 410, or were allowed
		// to fall back), or we reached an explicit "direct" or "off".
		c.base = c.direct
	} else if err != nil {
		c.baseErr = err
	}
}

// ReadConfig reads the key from c.key
// and otherwise reads the config (a latest tree head) from GOPATH/pkg/sumdb/<file>.
func (c *dbClient) ReadConfig(file string) (data []byte, err error) {
	if file == "key" {
		return []byte(c.key), nil
	}

	if cfg.SumdbDir == "" {
		return nil, fmt.Errorf("could not locate sumdb file: missing $GOPATH: %s",
			cfg.GoPathError)
	}
	targ := filepath.Join(cfg.SumdbDir, file)
	data, err = lockedfile.Read(targ)
	if errors.Is(err, fs.ErrNotExist) {
		// Treat non-existent as empty, to bootstrap the "latest" file
		// the first time we connect to a given database.
		return []byte{}, nil
	}
	if err == nil && !c.isOldestKey && c.missingTreeNoteSig(data) {
		// A cached /latest written by an older toolchain may not contain the
		// signature of newer keys. Therefore, for all keys that are not the
		// oldest key that we support, treat a missing signature as empty here.
		// The oldest key that we support is responsible for checking the
		// cached tree consistency against the newly fetched tree from SumDB.
		return []byte{}, nil
	}
	return data, err
}

// WriteConfig rewrites the latest tree head.
func (c *dbClient) WriteConfig(file string, old, new []byte) error {
	if file == "key" {
		// Should not happen.
		return fmt.Errorf("cannot write key")
	}
	// The oldest key is the only one required to check the consistency of
	// cached /latest against the newly fetched tree. It is therefore the only
	// one that should update the cached /latest.
	if !c.isOldestKey {
		return nil
	}
	if cfg.SumdbDir == "" {
		return fmt.Errorf("could not locate sumdb file: missing $GOPATH: %s",
			cfg.GoPathError)
	}
	targ := filepath.Join(cfg.SumdbDir, file)
	os.MkdirAll(filepath.Dir(targ), 0777)
	f, err := lockedfile.Edit(targ)
	if err != nil {
		return err
	}
	defer f.Close()
	data, err := io.ReadAll(f)
	if err != nil {
		return err
	}
	if len(data) > 0 && !bytes.Equal(data, old) {
		return sumdb.ErrWriteConflict
	}
	if _, err := f.Seek(0, 0); err != nil {
		return err
	}
	if err := f.Truncate(0); err != nil {
		return err
	}
	if _, err := f.Write(new); err != nil {
		return err
	}
	return f.Close()
}

// ReadCache reads cached lookups or tiles from
// GOPATH/pkg/mod/cache/download/sumdb,
// which will be deleted by "go clean -modcache".
func (c *dbClient) ReadCache(file string) ([]byte, error) {
	targ := filepath.Join(cfg.GOMODCACHE, "cache/download/sumdb", file)
	// A newer key fetched a fresh response into remoteCache.
	// Treat it as a cache miss so sumdb.Client reads it via ReadRemote
	// and so the oldest key updates the cache on-disk after verification.
	if _, ok := c.remoteCache.Load(file); ok {
		return nil, &fs.PathError{Op: "read", Path: targ, Err: fs.ErrNotExist}
	}
	data, err := lockedfile.Read(targ)
	// lockedfile.Write does not atomically create the file with contents.
	// There is a moment between file creation and locking the file for writing,
	// during which the empty file can be locked for reading.
	// Treat observing an empty file as file not found.
	if err == nil && len(data) == 0 {
		err = &fs.PathError{Op: "read", Path: targ, Err: fs.ErrNotExist}
	}
	if err == nil && !c.isOldestKey && strings.HasPrefix(file, c.name+"/lookup/") {
		// Cached /lookup response from older toolchains may only carry the
		// oldest key's signature. For keys that are not the oldest supported
		// key, treat a missing signature as a cache miss, so re-verification
		// can be done against a fresh /lookup response.
		if _, _, treeMsg, err := tlog.ParseRecord(data); err == nil && c.missingTreeNoteSig(treeMsg) {
			return nil, &fs.PathError{Op: "read", Path: targ, Err: fs.ErrNotExist}
		}
	}
	return data, err
}

// missingTreeNoteSig reports whether msg is a syntactically valid note
// that has no signature from c.key.
func (c *dbClient) missingTreeNoteSig(msg []byte) bool {
	_, err := note.Open(msg, c.verifiers)
	_, ok := errors.AsType[*note.UnverifiedNoteError](err)
	return ok
}

// WriteCache updates cached lookups or tiles.
func (c *dbClient) WriteCache(file string, data []byte) {
	if !c.isOldestKey {
		// Hold verified responses in memory for subsequent clients instead of
		// writing to disk before every key has verified them.
		c.remoteCache.Store(file, data)
		return
	}
	targ := filepath.Join(cfg.GOMODCACHE, "cache/download/sumdb", file)
	os.MkdirAll(filepath.Dir(targ), 0777)
	lockedfile.Write(targ, bytes.NewReader(data), 0666)
	c.remoteCache.Delete(file)
}

func (*dbClient) Log(msg string) {
	// nothing for now
}

func (*dbClient) SecurityError(msg string) {
	base.Fatalf("%s", msg)
}
