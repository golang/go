// Copyright 2024 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package http_test

import (
	"context"
	"crypto/tls"
	"errors"
	"internal/nettest"
	"io"
	"net"
	"net/http"
	"net/http/httptrace"
	"strconv"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"
)

// Successive requests use the same HTTP/1 connection.
func TestTransportPoolConnReusePriorConnection(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http1Mode)

		// First request creates a new connection.
		rt1 := dt.roundTrip()
		c1 := dt.wantDial()
		c1.finish(nil)
		rt1.wantDone(c1, "HTTP/1.1")
		rt1.finish()

		// Second request reuses the first connection.
		rt2 := dt.roundTrip()
		rt2.wantDone(c1, "HTTP/1.1")
		rt2.finish()
	})
}

// Two HTTP/1 requests made at the same time use different connections.
func TestTransportPoolConnCannotReuseConnectionInUse(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http1Mode)

		// First request creates a new connection.
		rt1 := dt.roundTrip()
		c1 := dt.wantDial()
		c1.finish(nil)
		rt1.wantDone(c1, "HTTP/1.1")

		// Second request is made while the first request is still using its connection,
		// so it goes on a new connection.
		rt2 := dt.roundTrip()
		c2 := dt.wantDial()
		c2.finish(nil)
		rt2.wantDone(c2, "HTTP/1.1")
	})
}

// When an HTTP/2 connection is at its stream limit
// a new request is made on a new connection.
func TestTransportPoolConnHTTP2NoStrictMaxConcurrentRequests(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http2UnencryptedMode, func(srv *http.Server) {
			srv.HTTP2 = &http.HTTP2Config{
				MaxConcurrentStreams: 2,
			}
		})

		// First request dials an HTTP/2 connection.
		rt1 := dt.roundTrip()
		c1 := dt.wantDial()
		c1.finish(nil)
		rt1.wantDone(c1, "HTTP/2.0")

		// Second request uses the existing connection.
		rt2 := dt.roundTrip()
		rt2.wantDone(c1, "HTTP/2.0")

		// Third request creates a new connection
		rt3 := dt.roundTrip()
		c2 := dt.wantDial()
		c2.finish(nil)
		rt3.wantDone(c2, "HTTP/2.0")

		rt1.finish()
		rt2.finish()
		rt3.finish()

		// With slots available on both connections, we prefer the one most recently
		// added to the idle list.
		rt4 := dt.roundTrip()
		rt4.wantDone(c1, "HTTP/2.0")
		rt5 := dt.roundTrip()
		rt5.wantDone(c1, "HTTP/2.0")
		rt6 := dt.roundTrip()
		rt6.wantDone(c2, "HTTP/2.0")
		rt4.finish()
		rt5.finish()
		rt6.finish()
	})
}

// When an HTTP/2 connection is at its stream limit
// and StrictMaxConcurrentRequests = true,
// a new request waits for a slot on the existing connection.
func TestTransportPoolConnHTTP2StrictMaxConcurrentRequests(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http2UnencryptedMode, func(srv *http.Server) {
			srv.HTTP2 = &http.HTTP2Config{
				MaxConcurrentStreams: 2,
			}
		}, func(tr *http.Transport) {
			tr.HTTP2 = &http.HTTP2Config{
				StrictMaxConcurrentRequests: true,
			}
		})

		// First request dials an HTTP/2 connection.
		rt1 := dt.roundTrip()
		c1 := dt.wantDial()
		c1.finish(nil)
		rt1.wantDone(c1, "HTTP/2.0")

		// Second request uses the existing connection.
		rt2 := dt.roundTrip()
		rt2.wantDone(c1, "HTTP/2.0")

		// Third request blocks waiting for a slot on the existing connection.
		rt3 := dt.roundTrip()
		dt.wantIdle()

		// First request finishing unblocks the thirrd.
		rt1.finish()
		rt3.wantDone(c1, "HTTP/2.0")

		rt2.finish()
		rt3.finish()
	})
}

// HTTP/1-only dials never coalesce.
func TestTransportPoolConnHTTP1CoalescedDial(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http1Mode, func(tr *http.Transport) {
			tr.MaxConnsPerHost = 2
		})

		// Three requests start.
		// The first two start dials, but the third is blocked by MaxConnsPerHost.
		rt1 := dt.roundTrip()
		c1 := dt.wantDial()
		rt2 := dt.roundTrip()
		c2 := dt.wantDial()
		rt3 := dt.roundTrip()
		dt.wantIdle()

		// A dial fails.
		// The error is delivered only to the RoundTrip associated with the dial.
		// The third request can dial now.
		c1.finish(errors.New("failed"))
		rt1.wantError()
		c3 := dt.wantDial()

		// The other dials succeed.
		c2.finish(nil)
		rt2.wantDone(c2, "HTTP/1.1")
		c3.finish(nil)
		rt3.wantDone(c3, "HTTP/1.1")
		// The error is delivered to the RoundTrip associated with the dial,
		// plus the RoundTrip that has not dialed.
		// The RoundTrip with its own dial keeps going.
	})
}

// A new request made while an HTTP/2 dial is in progress will not start a second dial.
func TestTransportPoolConnHTTP2CoalescedDialSuccess(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http2UnencryptedMode)

		// Two requests start.
		// The second request coalesces behind the first.
		rt1 := dt.roundTrip()
		rt2 := dt.roundTrip()
		c1 := dt.wantDial()

		// Both requests use the new HTTP/2 conn.
		c1.finish(nil)
		rt1.wantDone(c1, "HTTP/2.0")
		rt2.wantDone(c1, "HTTP/2.0")

		rt1.finish()
		rt2.finish()
	})
}

func TestTransportPoolConnHTTP2CoalescedDialFailure(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http2UnencryptedMode)

		// Two requests start.
		// The second request coalesces behind the first.
		rt1 := dt.roundTrip()
		rt2 := dt.roundTrip()
		c1 := dt.wantDial()

		// Both requests observe the error.
		c1.finish(errors.New("error"))
		rt1.wantError()
		rt2.wantError()
	})
}

func TestTransportPoolConnHTTP2DialFailureAtConnLimit(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http2UnencryptedMode, func(srv *http.Server) {
			srv.HTTP2 = &http.HTTP2Config{MaxConcurrentStreams: 1}
		}, func(tr *http.Transport) {
			tr.MaxConnsPerHost = 2
		})

		// Hold the only stream on an established connection.
		active := dt.roundTrip()
		c1 := dt.wantDial()
		c1.finish(nil)
		active.wantDone(c1, "HTTP/2.0")

		// The next request dials. The third waits at MaxConnsPerHost
		// even if the outstanding dial could otherwise be shared.
		dialing := dt.roundTrip()
		c2 := dt.wantDial()
		queued := dt.roundTrip()
		dt.wantIdle()

		c2.finish(errors.New("dial failed"))
		dialing.wantError()

		// The failed dial frees capacity for the queued request to dial.
		c3 := dt.wantDial()
		c3.finish(nil)
		queued.wantDone(c3, "HTTP/2.0")

		active.finish()
		queued.finish()
	})
}

func TestTransportPoolConnHTTP2DialFailureWithBusyConnection(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http2UnencryptedMode, func(srv *http.Server) {
			srv.HTTP2 = &http.HTTP2Config{MaxConcurrentStreams: 1}
		})

		active := dt.roundTrip()
		c1 := dt.wantDial()
		c1.finish(nil)
		active.wantDone(c1, "HTTP/2.0")

		dialing := dt.roundTrip()
		c2 := dt.wantDial()
		queued := dt.roundTrip()
		dt.wantIdle()

		errDial := errors.New("dial failed")
		c2.finish(errDial)
		dialing.wantError()
		if !errors.Is(dialing.err, errDial) {
			t.Fatalf("dialing request: got %v; want %v", dialing.err, errDial)
		}

		// The queued request can try its own dial. If the older stream frees
		// first, it can instead reuse that connection while the dial proceeds.
		c3 := dt.wantDial()
		active.finish()
		queued.wantDone(c1, "HTTP/2.0")
		queued.finish()
		c3.finish(nil)
	})
}

func TestTransportPoolConnHTTP2CancelBeforeDialSlotOpens(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http2UnencryptedMode, func(tr *http.Transport) {
			tr.MaxConnsPerHost = 1
		})
		dialing := dt.roundTrip()
		c1 := dt.wantDial()
		canceled := dt.roundTrip()
		dt.wantIdle()
		canceled.cancel()
		canceled.wantError()
		if !errors.Is(canceled.err, context.Canceled) {
			t.Fatalf("canceled waiter: got %v; want %v", canceled.err, context.Canceled)
		}

		next := dt.roundTrip()
		dt.wantIdle()
		c1.finish(errors.New("dial failed"))
		dialing.wantError()
		c2 := dt.wantDial()
		c2.finish(nil)
		next.wantDone(c2, "HTTP/2.0")
		next.finish()
		dt.wantIdle()
	})
}

func TestTransportPoolConnHTTP2CoalescesWhenDialSlotOpens(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http2UnencryptedMode, func(tr *http.Transport) {
			tr.MaxConnsPerHost = 2
		})
		dialing := dt.roundTrip()
		c1 := dt.wantDial()
		exclusive := dt.roundTrip(func(req *http.Request) { req.Close = true })
		c2 := dt.wantDial()

		queued := dt.roundTrip()
		dt.wantIdle()
		c2.finish(errors.New("exclusive dial failed"))
		exclusive.wantError()
		dt.wantIdle()
		if queued.returned {
			t.Fatalf("queued request returned while its shared dial is pending: %v", queued.err)
		}

		// Once the exclusive dial leaves, the queued request can coalesce.
		// With no usable connection yet, both receive the same dial error.
		errDial := errors.New("shared dial failed")
		c1.finish(errDial)
		for _, w := range []*transportDialTesterRoundTrip{dialing, queued} {
			w.wantError()
			if !errors.Is(w.err, errDial) {
				t.Fatalf("RoundTrip %v: got %v; want %v", w.roundTripID, w.err, errDial)
			}
		}
	})
}

func TestTransportPoolHTTP1IdleConnTimeout(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const timeout = 1 * time.Minute
		dt := newTransportDialTester(t, http1Mode, func(tr *http.Transport) {
			tr.IdleConnTimeout = timeout
		})

		rt1 := dt.roundTrip()
		c1 := dt.wantDial()
		c1.finish(nil)
		rt1.wantDone(c1, "HTTP/1.1")
		rt1.finish()

		// Second request should reuse c1.
		rt2 := dt.roundTrip()
		rt2.wantDone(c1, "HTTP/1.1")
		rt2.finish()

		synctest.Sleep(timeout - time.Nanosecond)
		c1.wantAlive()
		synctest.Sleep(time.Nanosecond)
		c1.wantClosed()
	})
}

// A new request on an HTTP/2 connection with available streams must not be closed
// by IdleConnTimeout due to an uninitialized idleAt timestamp.
func TestTransportPoolHTTP2IdleConnTimeout(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const timeout = 1 * time.Minute
		dt := newTransportDialTester(t, http2UnencryptedMode, func(tr *http.Transport) {
			tr.IdleConnTimeout = timeout
		})

		rt1 := dt.roundTrip()
		c1 := dt.wantDial()
		c1.finish(nil)
		rt1.wantDone(c1, "HTTP/2.0")

		// Second request should reuse c1 since it has available concurrent streams.
		rt2 := dt.roundTrip()
		rt2.wantDone(c1, "HTTP/2.0")

		rt1.finish()
		rt2.finish()

		synctest.Sleep(timeout - time.Nanosecond)
		c1.wantAlive()
		synctest.Sleep(time.Nanosecond)
		c1.wantClosed()
	})
}

// Issue 16208: Go 1.7 crashed after Transport.IdleConnTimeout if an
// HTTP/2 connection was established but its caller no longer
// wanted it. (Assuming the connection cache was enabled, which it is
// by default)
//
// This test replicates these circumstances.
func TestTransportPoolUnwantedIdleConn(t *testing.T) {
	runSynctest(t, func(t *testing.T, mode testMode) {
		const timeout = 1 * time.Minute
		dt := newTransportDialTester(t, mode, func(tr *http.Transport) {
			tr.IdleConnTimeout = timeout
		})

		rt1 := dt.roundTrip()
		c1 := dt.wantDial()
		rt1.cancel()
		synctest.Wait()
		rt1.wantError()
		c1.finish(nil)
		c1.wantAlive()

		synctest.Sleep(timeout - time.Nanosecond)
		c1.wantAlive()
		synctest.Sleep(time.Nanosecond)
		c1.wantClosed()
	}, []testMode{http1Mode, http2UnencryptedMode})
}

// When a request finishes using an HTTP/1 connection,
// a pending request attempting to dial a new connection will use the newly-available one.
func TestTransportPoolConnConnectionBecomesAvailableDuringDial(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http1Mode)

		// First request creates a new connection.
		rt1 := dt.roundTrip()
		c1 := dt.wantDial()
		c1.finish(nil)
		rt1.wantDone(c1, "HTTP/1.1")

		// Second request is made while the first request is still using its connection.
		// The first connection completes while the second Dial is in progress, so the
		// second request uses the first connection.
		rt2 := dt.roundTrip()
		c2 := dt.wantDial()
		rt1.finish()
		rt2.wantDone(c1, "HTTP/1.1")

		// This section is a bit overfitted to the current Transport implementation:
		// A third request starts. We have an in-progress dial that was started by rt2,
		// but this new request (rt3) is going to ignore it and make a dial of its own.
		// rt3 will use the first of these dials that completes.
		rt3 := dt.roundTrip()
		c3 := dt.wantDial()
		c2.finish(nil)
		rt3.wantDone(c2, "HTTP/1.1")

		c3.finish(nil)
	})
}

// Connections are not reused when DisableKeepAlives = true.
func TestTransportPoolDisableKeepAlives(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http1Mode, func(tr *http.Transport) {
			tr.DisableKeepAlives = true
		})

		// Two requests, each uses a separate connection.
		for range 2 {
			rt := dt.roundTrip()
			c := dt.wantDial()
			c.finish(nil)
			rt.wantDone(c, "HTTP/1.1")
			rt.finish()
		}
	})
}

// Canceling a request before its connection is created returns the conn to the pool.
func TestTransportPoolCancelRequestReusesConn(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http1Mode)

		// First request is canceled before its connection is created.
		rt1 := dt.roundTrip()
		c1 := dt.wantDial()
		rt1.cancel()
		rt1.wantError()

		// Second request uses the first connection.
		rt2 := dt.roundTrip()
		c2 := dt.wantDial()
		c1.finish(nil) // first dial finishes
		rt2.wantDone(c1, "HTTP/1.1")
		rt2.finish()

		c2.finish(nil) // second dial finishes
	})
}

// Connections are not reused when DisableKeepAlives = true.
func TestTransportPoolCancelRequestWithDisableKeepAlives(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http1Mode, func(tr *http.Transport) {
			tr.DisableKeepAlives = true
		})

		// First request is canceled before its connection is created.
		rt1 := dt.roundTrip()
		c1 := dt.wantDial()
		rt1.cancel()
		rt1.wantError()

		// Dial finishes. DisableKeepAlives = true, so we discard the connection.
		c1.finish(nil)

		// Second request is made on a new connection.
		rt2 := dt.roundTrip()
		c2 := dt.wantDial()
		c2.finish(nil)
		rt2.wantDone(c2, "HTTP/1.1")
		rt2.finish()
	})
}

// Canceling requests does not leak MaxConnsPerHost capacity.
func TestTransportPoolCancelRequestWithMaxConnsPerHost(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http1Mode, func(tr *http.Transport) {
			tr.MaxConnsPerHost = 1
		})

		// First request is canceled while its dial is in progress.
		rt1 := dt.roundTrip()
		c1 := dt.wantDial()
		rt1.cancel()
		rt1.wantError()

		// Second request can't dial, because the first dial is still in progress.
		rt2 := dt.roundTrip()
		dt.wantIdle()

		// The first dial fails, which frees up capacity for the second request to dial.
		c1.finish(errors.New("dial failed"))
		c2 := dt.wantDial()
		c2.finish(nil)
		rt2.wantDone(c2, "HTTP/1.1")

		// Third request can't dial, because the second request is using the only connection.
		// It is canceled while waiting.
		rt3 := dt.roundTrip()
		dt.wantIdle()
		rt3.cancel()
		rt3.wantError()

		// Fourth request uses the connection after the second request finishes.
		rt2.finish()
		rt4 := dt.roundTrip()
		rt4.wantDone(c2, "HTTP/1.1")
		rt4.finish()
	})
}

// Connections are not reused after an error.
func TestTransportPoolConnectionBroken(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http1Mode)

		// First request creates a new connection.
		// The connection breaks while sending the response.
		rt1 := dt.roundTrip()
		c1 := dt.wantDial()
		c1.finish(nil)
		rt1.wantDone(c1, "HTTP/1.1")
		c1.Conn.Close() // break the connection
		rt1.finish()

		// Second request is made on a new connection, since the first is broken.
		rt2 := dt.roundTrip()
		c2 := dt.wantDial()
		c2.finish(nil)
		rt2.wantDone(c2, "HTTP/1.1")
		c2.Conn.Close()
		rt2.finish()
	})
}

// MaxIdleConnsPerHost limits the number of idle connections.
func TestTransportPoolClosesConnsPastMaxIdleConnsPerHost(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http1Mode, func(tr *http.Transport) {
			tr.MaxIdleConnsPerHost = 1
		})

		// First request creates a new connection.
		rt1 := dt.roundTrip("host1.fake.tld")
		c1 := dt.wantDial()
		c1.finish(nil)
		rt1.wantDone(c1, "HTTP/1.1")

		// Second request also creates a new connection.
		rt2 := dt.roundTrip("host1.fake.tld")
		c2 := dt.wantDial()
		c2.finish(nil)
		rt2.wantDone(c2, "HTTP/1.1")

		// Third request is to a different host.
		rt3 := dt.roundTrip("host2.fake.tld")
		c3 := dt.wantDial()
		c3.finish(nil)
		rt3.wantDone(c3, "HTTP/1.1")

		// All requests finish. One conn is in excess of MaxIdleConnsPerHost, and is closed.
		rt3.finish()
		rt2.finish()
		rt1.finish()
		c1.wantClosed()

		// Additional requests reuse the remaining connections.
		rt4 := dt.roundTrip("host1.fake.tld")
		rt4.wantDone(c2, "HTTP/1.1")
		rt4.finish()
		rt5 := dt.roundTrip("host2.fake.tld")
		rt5.wantDone(c3, "HTTP/1.1")
		rt5.finish()
	})
}

func TestTransportPoolMaxIdleConnsPerHostHTTP2(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http2UnencryptedMode, func(srv *http.Server) {
			srv.HTTP2 = &http.HTTP2Config{
				MaxConcurrentStreams: 1,
			}
		}, func(tr *http.Transport) {
			tr.MaxIdleConnsPerHost = 1
		})

		// First request creates a new connection.
		rt1 := dt.roundTrip()
		c1 := dt.wantDial()
		c1.finish(nil)
		rt1.wantDone(c1, "HTTP/2.0")

		// Second request also creates a new connection.
		rt2 := dt.roundTrip()
		c2 := dt.wantDial()
		c2.finish(nil)
		rt2.wantDone(c2, "HTTP/2.0")

		// Both requests finish.
		// We have two idle conns for this host, so we discard one.
		rt1.finish()
		rt2.finish()

		c1.wantAlive()
		c2.wantClosed()

		// Two new requests use the existing connection and a new one.
		rt3 := dt.roundTrip()
		rt3.wantDone(c1, "HTTP/2.0")
		rt4 := dt.roundTrip()
		c3 := dt.wantDial()
		c3.finish(nil)
		rt4.wantDone(c3, "HTTP/2.0")
	})
}

func TestTransportPoolMaxIdleConnsPositive(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const maxIdleConns = 4
		dt := newTransportDialTester(t, http1Mode, func(tr *http.Transport) {
			tr.MaxIdleConns = maxIdleConns
			tr.MaxIdleConnsPerHost = maxIdleConns * 2
			tr.MaxConnsPerHost = maxIdleConns * 2
		})

		// Several requests create new connections.
		var rts []*transportDialTesterRoundTrip
		var conns []*transportDialTesterConn
		for range maxIdleConns + 2 {
			rt := dt.roundTrip()
			conn := dt.wantDial()
			conn.finish(nil)
			rt.wantDone(conn, "HTTP/1.1")
			rts = append(rts, rt)
			conns = append(conns, conn)
		}

		// All requests finish.
		for _, rt := range rts {
			rt.finish()
			synctest.Sleep(1 * time.Millisecond)
		}

		// Only maxIdleConns conns should remain open.
		conns[0].wantClosed()
		conns[1].wantClosed()
		conns[2].wantAlive()
		conns[3].wantAlive()
		conns[4].wantAlive()
		conns[5].wantAlive()
	})
}

func TestTransportPoolMaxIdleConnsNegative(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http1Mode, func(tr *http.Transport) {
			tr.MaxIdleConns = -1
		})

		// First request creates a new connection.
		rt1 := dt.roundTrip()
		c1 := dt.wantDial()
		c1.finish(nil)
		rt1.wantDone(c1, "HTTP/1.1")
		rt1.finish()

		// Connection is closed, because MaxIdleConns disallows keeping idle conns.
		c1.wantClosed()
	})
}

// Issue #81010: HTTP/2 disagrees with net/http about the authority addr.
func TestTransportPoolHTTP2CachedIDNAConnection(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http2UnencryptedMode)

		// First request dials an HTTP/2 connection.
		rt1 := dt.roundTrip("g\u200bo.dev")
		c1 := dt.wantDial()
		c1.finish(nil)
		rt1.wantDone(c1, "HTTP/2.0")
		rt1.finish()
		if got, want := c1.addr, "go.dev:80"; got != want {
			t.Errorf("got dial address %q, want %q", got, want)
		}

		// Second request uses the cached connection.
		rt2 := dt.roundTrip("g\u200bo.dev")
		rt2.wantDone(c1, "HTTP/2.0")
		rt1.finish()
	})
}

func TestTransportPoolIDNAConversions(t *testing.T) {
	for _, test := range []struct {
		hostname string
		wantDial string
	}{{
		// Unicode name converted to ASCII.
		hostname: "gö.dev",
		wantDial: "xn--g-1ga.dev",
	}, {
		// Unicode name case folded and converted to ASCII.
		hostname: "Gö.dev",
		wantDial: "xn--g-1ga.dev",
	}, {
		// ASCII name left alone.
		hostname: "xn--g-1ga.dev",
		wantDial: "xn--g-1ga.dev",
	}, {
		// Invalid ASCII name left alone.
		// Matches WHATWG URL Standard behavior.
		hostname: "xn--go-.dev",
		wantDial: "xn--go-.dev",
	}, {
		// Invalid Unicode name left alone.
		// TODO: Weird. Should reject this.
		hostname: "a⒈com",
		wantDial: "a⒈com",
	}, {
		// Unicode name converted to the empty string.
		// Conversion rejected, and we leave the name alone.
		// TODO: Weird. Should reject this.
		hostname: "\u00ad",
		wantDial: "\u00ad",
	}} {
		synctest.Test(t, func(t *testing.T) {
			dt := newTransportDialTester(t, http1Mode)
			rt1 := dt.roundTrip(test.hostname)
			c1 := dt.wantDial()
			c1.finish(nil)
			rt1.wantDone(c1, "HTTP/1.1")
			rt1.finish()
			if got, want := c1.addr, test.wantDial+":80"; got != want {
				t.Errorf("RoundTrip to %v: got dial address %v, want %v",
					strconv.QuoteToASCII(test.hostname),
					strconv.QuoteToASCII(got),
					strconv.QuoteToASCII(want))
			}
		})
	}
}

// CloseIdleConnections closes idle connections and rejects connections returned
// from in-flight requests until a new request starts.
func TestTransportPoolCloseIdleConnsThenReturn(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http1Mode)

		// Start four requests on four connections.
		rt1 := dt.roundTrip()
		c1 := dt.wantDial()
		c1.finish(nil)
		rt1.wantDone(c1, "HTTP/1.1")

		rt2 := dt.roundTrip()
		c2 := dt.wantDial()
		c2.finish(nil)
		rt2.wantDone(c2, "HTTP/1.1")

		rt3 := dt.roundTrip()
		c3 := dt.wantDial()
		c3.finish(nil)
		rt3.wantDone(c3, "HTTP/1.1")

		rt4 := dt.roundTrip()
		c4 := dt.wantDial()
		c4.finish(nil)
		rt4.wantDone(c4, "HTTP/1.1")

		// Two requests finish, putting c1 and c2 in the idle pool.
		rt1.finish()
		rt2.finish()

		// CloseIdleConnections closes c1 and c2.
		dt.cst.tr.CloseIdleConnections()
		c1.wantClosed()
		c2.wantClosed()

		// rt3 finishes before any new request starts; c3 is closed rather than pooled.
		rt3.finish()
		c3.wantClosed()

		// A new request starts, re-enabling connection pooling.
		rt5 := dt.roundTrip()
		c5 := dt.wantDial()

		// rt4 finishes; c4 returns to the pool and serves rt5.
		rt4.finish()
		rt5.wantDone(c4, "HTTP/1.1")
		rt5.finish()

		c5.finish(nil)
	})
}

// Ensure that getConn doesn't call the GotConn trace hook on an HTTP/2 idle conn.
// Issue #34282.
func TestTransportPoolTraceGotConnH2IdleConns(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http2UnencryptedMode)

		// First request dials an HTTP/2 connection and leaves it in the idle pool.
		var got1 []httptrace.GotConnInfo
		rt1 := dt.roundTrip(&httptrace.ClientTrace{
			GotConn: func(info httptrace.GotConnInfo) {
				got1 = append(got1, info)
			},
		})
		c1 := dt.wantDial()
		c1.finish(nil)
		rt1.wantDone(c1, "HTTP/2.0")
		rt1.finish()
		if len(got1) != 1 || got1[0].Conn != c1 || got1[0].Reused || got1[0].WasIdle {
			t.Errorf("RoundTrip 1 GotConn = %+v, want [{Conn:%v Reused:false WasIdle:false}]", got1, c1)
		}

		// Second request reuses the HTTP/2 connection from the idle pool.
		// Transport.getConn must not call GotConn itself; the HTTP/2 transport calls it once.
		var got2 []httptrace.GotConnInfo
		rt2 := dt.roundTrip(&httptrace.ClientTrace{
			GotConn: func(info httptrace.GotConnInfo) {
				got2 = append(got2, info)
			},
		})
		rt2.wantDone(c1, "HTTP/2.0")
		rt2.finish()
		synctest.Wait()
		if len(got2) != 1 || got2[0].Conn != c1 || !got2[0].Reused || !got2[0].WasIdle {
			t.Errorf("RoundTrip 2 GotConn = %+v, want [{Conn:%v Reused:true WasIdle:true}]", got2, c1)
		}
	})
}

// Pool entries do not leak after connections close.
// Issue #10427.
func TestTransportPoolEntryCleanup(t *testing.T) {
	for _, disableKeepAlives := range []bool{true, false} {
		synctest.Test(t, func(t *testing.T) {
			dt := newTransportDialTester(t, http1Mode, func(tr *http.Transport) {
				tr.DisableKeepAlives = disableKeepAlives
			})

			const nHosts = 5
			for i := range nHosts {
				rt := dt.roundTrip("host" + strconv.Itoa(i) + ".fake.tld")
				c := dt.wantDial()
				c.finish(nil)
				rt.wantDone(c, "HTTP/1.1")
				rt.finish()
			}
			synctest.Wait()

			if disableKeepAlives {
				if got := dt.cst.tr.PoolEntryCountForTesting(); got != 0 {
					t.Fatalf("with DisableKeepAlives=true, pool entries = %d, want 0", got)
				}
			} else {
				if got := dt.cst.tr.PoolEntryCountForTesting(); got != nHosts {
					t.Fatalf("with DisableKeepAlives=false, pool entries = %d, want %d", got, nHosts)
				}
				dt.cst.tr.CloseIdleConnections()
				synctest.Wait()
				if got := dt.cst.tr.PoolEntryCountForTesting(); got != 0 {
					t.Fatalf("after CloseIdleConnections, pool entries = %d, want 0", got)
				}
			}
		})
	}
}

// TestTransportPoolDialerClosesConnOnCancel tests a user-provided DialContext
// function which expects the dial context to live for as long as the connection.
func TestTransportPoolDialerClosesConnOnCancel(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dt := newTransportDialTester(t, http1Mode)

		dialContext := dt.cst.tr.DialContext
		dt.cst.tr.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
			nc, err := dialContext(ctx, network, addr)
			if err != nil {
				return nil, err
			}
			// Close the connection when the dial context is canceled.
			// (This isn't really something DialContext funcs should do,
			// but we've observed this behavior in practice.)
			context.AfterFunc(ctx, func() {
				nc.Close()
			})
			return nc, nil
		}

		// First request creates a new connection.
		rt1 := dt.roundTrip()
		c1 := dt.wantDial()
		c1.finish(nil)
		rt1.wantDone(c1, "HTTP/1.1")
		rt1.finish()

		// Canceling the first request's context should not prevent another
		// request from using the connection.
		rt1.cancel()
		synctest.Wait()

		rt2 := dt.roundTrip()
		rt2.wantDone(c1, "HTTP/1.1")
		rt2.finish()
	})
}

// A transportDialTester manages a test of a connection's Dials.
type transportDialTester struct {
	t   *testing.T
	cst *clientServerTest

	dialsMu sync.Mutex
	dials   []*transportDialTesterConn

	roundTripCount int
	dialCount      int
}

// A transportDialTesterRoundTrip is a RoundTrip made as part of a dial test.
type transportDialTesterRoundTrip struct {
	t *testing.T

	roundTripID    int                // distinguishes RoundTrips in logs
	cancel         context.CancelFunc // cancels the Request context
	reqBody        io.WriteCloser     // write half of the Request.Body
	respBodyClosed bool               // set when the user calls Response.Body.Close
	returned       bool               // set when RoundTrip returns

	res  *http.Response
	err  error
	conn *transportDialTesterConn
}

// A transportDialTesterConn is a client connection created by the Transport as
// part of a dial test.
type transportDialTesterConn struct {
	t *testing.T

	connID int        // distinguished Dials in logs
	ready  chan error // sent on to complete the Dial
	protos []string
	addr   string

	closemu sync.Mutex
	closed  bool

	*nettest.Conn
}

func newTransportDialTester(t *testing.T, mode testMode, opts ...any) *transportDialTester {
	t.Helper()
	dt := &transportDialTester{
		t: t,
	}
	dialer := func(addr string) (*transportDialTesterConn, error) {
		c := &transportDialTesterConn{
			t:     t,
			ready: make(chan error),
			addr:  addr,
		}
		// Notify the test that a Dial has started,
		// and wait for the test to notify us that it should complete.
		dt.dialsMu.Lock()
		dt.dials = append(dt.dials, c)
		dt.dialsMu.Unlock()

		select {
		case err := <-c.ready:
			if err != nil {
				return nil, err
			}
		case <-t.Context().Done():
			t.Errorf("test finished with dial in progress")
			return nil, errors.New("test finished")
		}

		return c, nil
	}
	dt.cst = newClientServerTest(t, mode, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Write response headers when we receive a request.
		http.NewResponseController(w).EnableFullDuplex()
		w.WriteHeader(200)
		http.NewResponseController(w).Flush()
		// Wait for the client to send the request body,
		// to synchronize with the rest of the test.
		io.ReadAll(r.Body)
	}), append([]any{func(tr *http.Transport) {
		dialContext := tr.DialContext
		tr.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
			c, err := dialer(addr)
			if err != nil {
				return nil, err
			}
			nc, err := dialContext(ctx, network, addr)
			if err != nil {
				return nil, err
			}
			c.Conn = nc.(*nettest.Conn)
			return c, nil
		}
		tr.DialTLSContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
			panic("use unencrypted connections in dial tests")
		}
	}}, opts...)...)
	return dt
}

// roundTrip starts a RoundTrip.
// It returns immediately, without waiting for the RoundTrip call to complete.
func (dt *transportDialTester) roundTrip(opts ...any) *transportDialTesterRoundTrip {
	dt.t.Helper()
	host := "fake.tld"
	var trace *httptrace.ClientTrace
	var config func(*http.Request)
	for _, o := range opts {
		switch o := o.(type) {
		case string:
			host = o
		case *httptrace.ClientTrace:
			trace = o
		case func(*http.Request):
			config = o
		default:
			dt.t.Fatalf("unknown option type %T", o)
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	pr, pw := io.Pipe()
	dt.roundTripCount++
	rt := &transportDialTesterRoundTrip{
		t:           dt.t,
		roundTripID: dt.roundTripCount,
		reqBody:     pw,
		cancel:      cancel,
	}
	dt.t.Logf("RoundTrip %v: started", rt.roundTripID)
	dt.t.Cleanup(func() {
		rt.cancel()
		rt.finish()
	})
	go func() {
		if trace != nil {
			ctx = httptrace.WithClientTrace(ctx, trace)
		}
		ctx = httptrace.WithClientTrace(ctx, &httptrace.ClientTrace{
			GotConn: func(info httptrace.GotConnInfo) {
				c := info.Conn
				if tlsConn, ok := c.(*tls.Conn); ok {
					c = tlsConn.NetConn()
				}
				rt.conn, _ = c.(*transportDialTesterConn)
			},
		})
		proto, _, _ := strings.Cut(dt.cst.ts.URL, ":")
		req, _ := http.NewRequestWithContext(ctx, "POST", proto+"://"+host, pr)
		req.Header.Set("Content-Type", "text/plain")
		if config != nil {
			config(req)
		}
		rt.res, rt.err = dt.cst.tr.RoundTrip(req)
		dt.t.Logf("RoundTrip %v: done (err:%v)", rt.roundTripID, rt.err)
		rt.returned = true
	}()
	return rt
}

// wantDone indicates that a RoundTrip should have returned.
func (rt *transportDialTesterRoundTrip) wantDone(c *transportDialTesterConn, wantProto string) {
	rt.t.Helper()
	synctest.Wait()
	if !rt.returned {
		rt.t.Fatalf("RoundTrip %v: still running, want to have returned", rt.roundTripID)
	}
	if rt.err != nil {
		rt.t.Fatalf("RoundTrip %v: want success, got err %v", rt.roundTripID, rt.err)
	}
	if rt.conn == nil {
		rt.t.Fatalf("RoundTrip %v: conn is nil (GotConn not called?)", rt.roundTripID)
	}
	if rt.conn != c {
		rt.t.Fatalf("RoundTrip %v: want on conn %v, got conn %v", rt.roundTripID, c.connID, rt.conn.connID)
	}
	if got, want := rt.res.Proto, wantProto; got != want && wantProto != "" {
		rt.t.Fatalf("RoundTrip %v: got protocol %q, want %q", rt.roundTripID, got, want)
	}
}

// wantError indicates that a RoundTrip should have returned with an error.
func (rt *transportDialTesterRoundTrip) wantError() {
	rt.t.Helper()
	synctest.Wait()
	if !rt.returned {
		rt.t.Fatalf("RoundTrip %v: still running, want to have returned", rt.roundTripID)
	}
	if rt.err == nil {
		rt.t.Fatalf("RoundTrip %v: success, want error", rt.roundTripID)
	}
}

// finish completes a RoundTrip by sending the request body, consuming the response body,
// and closing the response body.
func (rt *transportDialTesterRoundTrip) finish() {
	rt.t.Helper()

	synctest.Wait()
	if !rt.returned {
		rt.t.Fatalf("RoundTrip %v: still running, want to have returned", rt.roundTripID)
	}
	if rt.err != nil {
		return
	}

	if rt.respBodyClosed {
		return
	}
	rt.respBodyClosed = true
	rt.reqBody.Close()
	io.ReadAll(rt.res.Body)
	rt.res.Body.Close()
	rt.t.Logf("RoundTrip %v: closed request body", rt.roundTripID)
}

// wantDial waits for the Transport to start a Dial.
func (dt *transportDialTester) wantDial() *transportDialTesterConn {
	dt.t.Helper()
	synctest.Wait()
	dt.dialsMu.Lock()
	defer dt.dialsMu.Unlock()
	if len(dt.dials) == 0 {
		dt.t.Fatalf("no dial started, want one")
	}
	c := dt.dials[0]
	dt.dials = dt.dials[1:]
	dt.dialCount++
	c.connID = dt.dialCount
	dt.t.Logf("Dial %v: started (addr:%v)", c.connID, strconv.QuoteToASCII(c.addr))
	return c
}

func (dt *transportDialTester) wantIdle() {
	dt.t.Helper()
	synctest.Wait()
	dt.dialsMu.Lock()
	defer dt.dialsMu.Unlock()
	if len(dt.dials) > 0 {
		dt.t.Fatalf("%v dials started, want none", len(dt.dials))
	}
}

// finish completes a Dial.
func (c *transportDialTesterConn) finish(err error) {
	c.t.Helper()
	c.t.Logf("Dial %v: finished (err:%v)", c.connID, err)
	c.ready <- err
	close(c.ready)
}

func (c *transportDialTesterConn) wantClosed() {
	c.t.Helper()
	synctest.Wait()
	c.closemu.Lock()
	defer c.closemu.Unlock()
	if !c.closed {
		c.t.Fatalf("Conn %v: not closed (want it to be)", c.connID)
	}
}

func (c *transportDialTesterConn) wantAlive() {
	c.t.Helper()
	synctest.Wait()
	c.closemu.Lock()
	defer c.closemu.Unlock()
	if c.closed {
		c.t.Fatalf("Conn %v: closed (want it to be alive)", c.connID)
	}
}

func (c *transportDialTesterConn) Close() error {
	c.closemu.Lock()
	defer c.closemu.Unlock()
	if !c.closed {
		c.Conn.Close()
		c.t.Logf("Conn %v: closed", c.connID)
		c.closed = true
	}
	return nil
}
