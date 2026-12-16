// Copyright 2019 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !cmd_go_bootstrap

package modfetch

import (
	"crypto/fips140"
	"strings"
)

// knownGOSUMDB maps known checksum database names to their verifier keys. Each
// key in the slice performs independent sequential verification of every
// lookup. If any verification by a single key fails, subsequent verifications
// are not done, and we consider the whole process a failure.
//
// The order of keys in the slice matters: newer keys must be at the front of
// the slice, while older keys must be at the end of the slice.
//
// When verifying the checksum of a module, the Go toolchain queries SumDB's
// /lookup/ endpoint and verifies the signatures in the response using the keys
// it has. Assuming that the signature is valid, it will cache the /lookup/
// response on-disk. If the signed tree head in the /lookup/ response is also
// the highest it has seen, the tree head will additionally be cached as a
// /latest file.
//
// When future module checksum verification occurs, these caches come into
// play. The toolchain always verifies the signature that is already in the
// cache, which can avoid extraneous SumDB queries in some cases. On receiving
// a response from SumDB, the toolchain also looks at its existing /latest
// cache to ensure that the tree is still consistent and has not diverged from
// the last time a module checksum verification occurred.
//
// This caching behavior introduces an edge case: a user might update their Go
// toolchain to a newer version which includes a new key, but has stale
// /lookup/ and /latest caches that do not yet include the signature
// corresponding to the new key. To handle this, we must do our sequential
// verification from the newest key to the oldest key, and treat them slightly
// differently.
//
// For signature verification of cached /lookup/ and /latest, the oldest key
// must treat failure as a hard failure. However, any other key treats a
// missing signature as a cache miss (since it might just be a stale cache
// written by an older toolchain): starting with an empty /latest, or doing a
// fresh /lookup/ against the SumDB.
//
// Similarly, updating the on-disk caches (/latest, /lookup/, and /tile/) must
// be left to the oldest key, after it has finished verifying the signature of
// the cached /latest and the consistency of the cached tree against the newly
// fetched tree. For /lookup/ and /tile/, newer keys pass freshly fetched
// responses in memory so we do not write unverified responses to disk before
// all keys have verified them, while still avoiding duplicate HTTP calls.
//
// This is unfortunately somewhat convoluted, but doing this gives us the
// following desired properties:
//   - We only accept SumDB records that contain signatures for ALL keys.
//   - When a user has a cached /latest that does not contain the newest key, we
//     do not have to throw it out and skip the tree consistency check in trying
//     to transition to additionally use the newest key.
//   - The addition of new keys does not require users to clean their mod cache
//     and manually delete their cached /latest files (which is not cleared by
//     "go clean -modcache").
//
// This setup would also work reasonably well if we ever decide to start
// rotating our keys at some point in the future.
var knownGOSUMDB = map[string][]string{
	"sum.golang.org": {
		// ML-DSA-44 key, required alongside Ed25519 for post-quantum security.
		// In use since Go 1.28, and backported to Go 1.27.5 and Go 1.26.12.
		"sum.golang.org+c987407f+BjyK38Wvx91l/CPqPVRHgDgf+rabx7zGT36P7NdCmNXM6+rCZk6v9WdNxHntHWHwZAB5lDBTv3uxgOl8mpeDbKX/VXY991yo62slcnoNhfjIR6gT5oxK2KxOwZMDeLPhvh+G0Ny8ehSKrRvZYZ2XNZUvEUmN/jU++vV+/Ts035az2yRTt4s0Io1LKK+tvfQ22T6734wPEDrV1ZcPwQv9kADPjQn/FxUowpn3OMdmQP0IG0rfhZEXCoG84/xd0ayEOl8nldLxfLsPxXbN2QbRKRiDj4A44F+BuaoxAd8WHtt51U7ilFG5QMn23Vgmx2DBnG47TWo2RRCdpWax88SQEmMYJHP1t7n7ktqBNWstR3G90hYoVYuX9cxOcjy+p2aUHTtCAvQ+MKGJX3q5eOnHipOfI7sLCI8IC3QeTwVld5nXqXe/6OH+txkT1OASnZuHQHI81J8HresXzyszoINLcRDPFRUpan9Q1hZFpn0luDhA1x2jmby5Y7Gl7wHM/xACBy3GRI2XRwJQhnaEOLJS6cuAp4SYyjyK835rlHMqfJOx6qm/Qy2TBhaDiyS9r+JH3nKb+xVVn6rGL+38XN7uNVPnjQMKcwv3d5uNuRtuozRUTeEQ1DvVJn18iT6tq8pae6CIQCbu2aIinDD5WaKylu7hy4DZDzZEhZwzzliTsNL2tIdApwTwF/k2D6/Q1KvV/xdxBkMn+Q8vTbX9ls30vdDrqnGDpdlxVY3dNJBNsVzA5PrpSlaSnNBlxS8ZXM1xJA+HYzqHXxY6rVxL3Sd4A83htY3vAPF00JdFqvI7NUMmAyoIE0Bpa0rWlcoW/6+AO30z0B3GGnAMiz/j99ZdfD6bOktFDs+ARSqI22hFe7kUR7lpjYe7dGV/0LlOBODY6d+8zQ/4c1PujCsngXPteB2iyxWiBzcpFIXl+MRSPUC4QWLMuiyz6+6h5ldC0Ojkfoi+Xrrdnywjmfc3IxWVxIioOl6EepIJ8Eu/y4YL2Bw4VlFiJCMeMOboBEQbkf2VI90K+u8CC6KHwg4QPIa3HSChFtvQJemiT9RyiR6bXJLNtY15HhSLsxLCxwgvtcUP5U7i5xiM+f4SrXykb7fCbCKOu9BidtYHsiDKfu6xKnopDSpCP4qv+eo38lfyJx1hqXhwH3Wlp+GAX2tTkFlhcIkhRSwrMN86OFuRMsMhPLVGuVNJM8knVMmIDKrneM5J05H4gCzzFGKg9ybW+3sZGLHw4bCphv4qI+QxE3OqQ7jhtmor4mZi2RVerllNHbGkqeBXUuEYry+ibkhyGT6+VnF11+EIiFq0KJK7JuDQOC/916vHbLQrSAQOG5eci5sb+tUodS3ISLnKCYMVzPbjRYfU2f1N0XrWZGsxb4UXeAm7YVBQMvXiJQY7krMXFURBc+6KuN4/VBNjgjZIj+XhG78EjKni4wLiAn1SGV0AQQyhSrjjkSRu8C3tLmxRKmsqyepm/GAQdAGO6+M43eER2JwDgGQLXGUdF3WZ/ziBkIaTGE2mp84yXdeFjqArBQ8TPtdwwCHyvpx7MuFd2IZRx1K/oFX9JwWOkcE1N7V3tXpKZKwcar715OdvGYKDQlcqz7uZRgjU+LRv4FqEjTmRccsYX52nkhYNXHOYyAdODq1SkFErCYwIpf+HxaJRWDG/ovO8nUnYB6umC/vnJ4KUoFRxFtflXquGP6EwsEQAamWlWXsgvd3vsEkpT7UB+N4TGfL9Z7yLydgU2LaKunwRAtA=",
		// Ed25519 key, in use since Go 1.13.
		"sum.golang.org+033de0ae+Ac4zctda0e5eza+HJyk9SxEdh+s3Ux18htTTAD8OuAn8",
	},
}

func init() {
	// ML-DSA-44 is unavailable in FIPS 140-3 Go Cryptographic Module v1.0.x.
	if strings.HasPrefix(fips140.Version(), "v1.0.") {
		knownGOSUMDB["sum.golang.org"] = knownGOSUMDB["sum.golang.org"][1:]
	}
}
