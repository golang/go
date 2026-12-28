// Copyright 2024 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package http3

import (
	"bytes"
	"compress/gzip"
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptrace"
	"net/textproto"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"golang.org/x/net/quic"
)

func TestRoundTripSimple(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		tc := newTestClientConn(t)
		tc.greet()

		req, _ := http.NewRequest("GET", "https://example.tld/", nil)
		req.Header["User-Agent"] = nil
		rt := tc.roundTrip(req)
		st := tc.wantStream(streamTypeRequest)
		st.wantSomeHeaders(http.Header{
			":authority": []string{"example.tld"},
			":method":    []string{"GET"},
			":path":      []string{"/"},
			":scheme":    []string{"https"},
		})
		st.writeHeaders(http.Header{
			":status":       []string{"200"},
			"x-some-header": []string{"value"},
		})
		rt.wantStatus(200)
		rt.wantHeaders(http.Header{
			"X-Some-Header": []string{"value"},
		})
	})
}

func TestRoundTripWithBadHeaders(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		tc := newTestClientConn(t)
		tc.greet()

		req, _ := http.NewRequest("GET", "https://example.tld/", nil)
		req.Header["Invalid\nHeader"] = []string{"x"}
		rt := tc.roundTrip(req)
		rt.wantError("RoundTrip fails when request contains invalid headers")
	})
}

func TestRoundTripWithUnknownFrame(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		tc := newTestClientConn(t)
		tc.greet()

		req, _ := http.NewRequest("GET", "https://example.tld/", nil)
		rt := tc.roundTrip(req)
		st := tc.wantStream(streamTypeRequest)
		st.wantHeaders(nil)

		// Write an unknown frame type before the response HEADERS.
		data := "frame content"
		st.writeVarint(0x1f + 0x21)      // reserved frame type
		st.writeVarint(int64(len(data))) // size
		st.Write([]byte(data))

		st.writeHeaders(http.Header{
			":status": []string{"200"},
		})
		rt.wantStatus(200)
	})
}

func TestRoundTripWithInvalidPushPromise(t *testing.T) {
	// "A client MUST treat receipt of a PUSH_PROMISE frame that contains
	// a larger push ID than the client has advertised as a connection error of H3_ID_ERROR."
	// https://www.rfc-editor.org/rfc/rfc9114.html#section-7.2.5-5
	synctest.Test(t, func(t *testing.T) {
		tc := newTestClientConn(t)
		tc.greet()

		req, _ := http.NewRequest("GET", "https://example.tld/", nil)
		rt := tc.roundTrip(req)
		st := tc.wantStream(streamTypeRequest)
		st.wantHeaders(nil)

		// Write a PUSH_PROMISE frame.
		// Since the client hasn't indicated willingness to accept pushes,
		// this is a connection error.
		st.writePushPromise(0, http.Header{
			":path": []string{"/foo"},
		})
		rt.wantError("RoundTrip fails after receiving invalid PUSH_PROMISE")
		tc.wantClosed(
			"push ID exceeds client's MAX_PUSH_ID",
			errH3IDError,
		)
	})
}

func TestRoundTripResponseContentLength(t *testing.T) {
	for _, test := range []struct {
		name              string
		respHeader        http.Header
		wantContentLength int64
		wantError         bool
	}{{
		name: "valid",
		respHeader: http.Header{
			":status":        []string{"200"},
			"content-length": []string{"100"},
		},
		wantContentLength: 100,
	}, {
		name: "absent",
		respHeader: http.Header{
			":status": []string{"200"},
		},
		wantContentLength: -1,
	}, {
		name: "unparsable",
		respHeader: http.Header{
			":status":        []string{"200"},
			"content-length": []string{"1 1"},
		},
		wantError: true,
	}, {
		name: "duplicated",
		respHeader: http.Header{
			":status":        []string{"200"},
			"content-length": []string{"500", "500", "500"},
		},
		wantContentLength: 500,
	}, {
		name: "inconsistent",
		respHeader: http.Header{
			":status":        []string{"200"},
			"content-length": []string{"1", "2"},
		},
		wantError: true,
	}, {
		// 204 responses aren't allowed to contain a Content-Length header.
		// We just ignore it.
		name: "204",
		respHeader: http.Header{
			":status":        []string{"204"},
			"content-length": []string{"100"},
		},
		wantContentLength: -1,
	}} {
		synctestSubtest(t, test.name, func(t *testing.T) {
			tc := newTestClientConn(t)
			tc.greet()

			req, _ := http.NewRequest("GET", "https://example.tld/", nil)
			rt := tc.roundTrip(req)
			st := tc.wantStream(streamTypeRequest)
			st.wantHeaders(nil)
			st.writeHeaders(test.respHeader)
			if test.wantError {
				rt.wantError("invalid content-length in response")
				return
			}
			if got, want := rt.response().ContentLength, test.wantContentLength; got != want {
				t.Errorf("Response.ContentLength = %v, want %v", got, want)
			}
		})
	}
}

func TestRoundTripMalformedResponses(t *testing.T) {
	for _, test := range []struct {
		name       string
		respHeader http.Header
	}{{
		name: "duplicate :status",
		respHeader: http.Header{
			":status": {"200", "204"},
		},
	}, {
		name: "unparsable :status",
		respHeader: http.Header{
			":status": {"frogpants"},
		},
	}, {
		name: "undefined pseudo-header",
		respHeader: http.Header{
			":status":  {"200"},
			":unknown": {"x"},
		},
	}, {
		name:       "no :status",
		respHeader: http.Header{},
	}, {
		name: "header name with control character",
		respHeader: http.Header{
			":status":             {"200"},
			"name\nevilinjection": {"Value"},
		},
	}, {
		name: "header name with uppercase character",
		respHeader: http.Header{
			":status": {"200"},
			"nAme":    {"Value"},
		},
	}, {
		name:       "pseudo-header name with control character",
		respHeader: http.Header{":status\nevilinjection": {"200"}},
	}, {
		name:       "pseudo-header name with uppercase character",
		respHeader: http.Header{":stAtus": {"200"}},
	}, {
		name: "header value with control character",
		respHeader: http.Header{
			":status": {"200"},
			"name":    {"Value\nEvilInjection"},
		},
	}, {
		name:       "pseudo-header value with control character",
		respHeader: http.Header{":status": {"200\nEvilInjection"}},
	}} {
		synctestSubtest(t, test.name, func(t *testing.T) {
			tc := newTestClientConn(t)
			tc.greet()

			req, _ := http.NewRequest("GET", "https://example.tld/", nil)
			rt := tc.roundTrip(req)
			st := tc.wantStream(streamTypeRequest)
			st.wantHeaders(nil)
			st.writeHeadersRaw(test.respHeader)
			rt.wantError("malformed response")
		})
	}
}

func TestRoundTripCrumbledCookiesInResponse(t *testing.T) {
	// "If a decompressed field section contains multiple cookie field lines,
	// these MUST be concatenated into a single byte string [...]"
	// using the two-byte delimiter of "; "''
	// https://www.rfc-editor.org/rfc/rfc9114.html#section-4.2.1-2
	synctest.Test(t, func(t *testing.T) {
		tc := newTestClientConn(t)
		tc.greet()

		req, _ := http.NewRequest("GET", "https://example.tld/", nil)
		rt := tc.roundTrip(req)
		st := tc.wantStream(streamTypeRequest)
		st.wantHeaders(nil)
		st.writeHeaders(http.Header{
			":status": []string{"200"},
			"cookie":  []string{"a=1", "b=2; c=3", "d=4"},
		})
		rt.wantStatus(200)
		rt.wantHeaders(http.Header{
			"Cookie": []string{"a=1; b=2; c=3; d=4"},
		})
	})
}

func TestRoundTripManyCookiesInResponse(t *testing.T) {
	// Joining the cookie field lines must not take time
	// quadratic in the number of lines.
	synctest.Test(t, func(t *testing.T) {
		tc := newTestClientConn(t)
		tc.greet()

		req, _ := http.NewRequest("GET", "https://example.tld/", nil)
		rt := tc.roundTrip(req)
		st := tc.wantStream(streamTypeRequest)
		st.wantHeaders(nil)
		cookies := slices.Repeat([]string{"a"}, 200000)
		st.writeHeaders(http.Header{
			":status": []string{"200"},
			"cookie":  cookies,
		})
		rt.wantStatus(200)
		if got, want := rt.response().Header["Cookie"], strings.Join(cookies, "; "); len(got) != 1 || got[0] != want {
			t.Errorf("got %d Cookie values, want 1 with all cookies joined", len(got))
		}
	})
}

func TestRoundTripRequestBodySent(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		tc := newTestClientConn(t)
		tc.greet()

		bodyr, bodyw := io.Pipe()

		req, _ := http.NewRequest("GET", "https://example.tld/", bodyr)
		rt := tc.roundTrip(req)
		st := tc.wantStream(streamTypeRequest)
		st.wantHeaders(nil)

		bodyw.Write([]byte{0, 1, 2, 3, 4})
		st.wantData([]byte{0, 1, 2, 3, 4})

		bodyw.Write([]byte{5, 6, 7})
		st.wantData([]byte{5, 6, 7})

		bodyw.Close()
		st.wantClosed("request body sent")

		st.writeHeaders(http.Header{
			":status": []string{"200"},
		})
		rt.wantStatus(200)
		rt.response().Body.Close()
	})
}

func TestRoundTripRequestBodyErrors(t *testing.T) {
	for _, test := range []struct {
		name          string
		body          io.Reader
		contentLength int64
	}{{
		name:          "too short",
		contentLength: 10,
		body:          bytes.NewReader([]byte{0, 1, 2, 3, 4}),
	}, {
		name:          "too long",
		contentLength: 5,
		body:          bytes.NewReader([]byte{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}),
	}, {
		name: "read error",
		body: io.MultiReader(
			bytes.NewReader([]byte{0, 1, 2, 3, 4}),
			&testReader{
				readFunc: func([]byte) (int, error) {
					return 0, errors.New("read error")
				},
			},
		),
	}} {
		synctestSubtest(t, test.name, func(t *testing.T) {
			tc := newTestClientConn(t)
			tc.greet()

			req, _ := http.NewRequest("GET", "https://example.tld/", test.body)
			req.ContentLength = test.contentLength
			rt := tc.roundTrip(req)
			st := tc.wantStream(streamTypeRequest)

			// The Transport should send some number of frames before detecting an
			// error in the request body and aborting the request.
			synctest.Wait()
			for {
				_, err := st.readFrameHeader()
				if err != nil {
					var code quic.StreamError
					if !errors.As(err, &code) {
						t.Fatalf("request stream closed with error %v: want QUIC stream error", err)
					}
					break
				}
				if err := st.discardFrame(); err != nil {
					t.Fatalf("discardFrame: %v", err)
				}
			}

			// RoundTrip returns with an error.
			rt.wantError("request fails due to body error")
		})
	}
}

func TestRoundTripRequestBodyErrorAfterHeaders(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		tc := newTestClientConn(t)
		tc.greet()

		bodyr, bodyw := io.Pipe()
		req, _ := http.NewRequest("GET", "https://example.tld/", bodyr)
		req.ContentLength = 10
		rt := tc.roundTrip(req)
		st := tc.wantStream(streamTypeRequest)

		// Server sends response headers, and RoundTrip returns.
		// The request body hasn't been sent yet.
		st.wantHeaders(nil)
		st.writeHeaders(http.Header{
			":status": []string{"200"},
		})
		rt.wantStatus(200)

		// Write too many bytes to the request body, triggering a request error.
		bodyw.Write(make([]byte, req.ContentLength+1))

		//io.Copy(io.Discard, st)
		st.wantError(quic.StreamError(errH3InternalError))

		if err := rt.response().Body.Close(); err == nil {
			t.Fatalf("Response.Body.Close() = %v, want error", err)
		}
	})
}

func TestRoundTripRequestBodyIgnored(t *testing.T) {
	for _, tt := range []struct {
		name            string
		sendPartialBody bool
	}{{
		name:            "after partial body",
		sendPartialBody: true,
	}, {
		name:            "before any body",
		sendPartialBody: false,
	}} {
		synctestSubtest(t, tt.name, func(t *testing.T) {
			tc := newTestClientConn(t)
			tc.greet()

			bodyr, bodyw := io.Pipe()
			req, _ := http.NewRequest("POST", "https://example.tld/", bodyr)
			rt := tc.roundTrip(req)
			st := tc.wantStream(streamTypeRequest)
			st.wantHeaders(nil)

			if tt.sendPartialBody {
				bodyw.Write([]byte("hello"))
				st.wantData([]byte("hello"))
			}

			// Server stops reading the request because it has enough
			// information already to construct its response.
			st.CloseRead(uint64(errH3NoError))
			st.writeHeaders(http.Header{
				":status": {"200"},
			})
			synctest.Wait()

			// Further writes will fail due to the stream being reset after the
			// server closes its read. In this case, the transport should
			// gracefully stop writing and surface the response it has
			// received, rather than erroring out.
			bodyw.Write([]byte("hello again"))
			synctest.Wait()
			rt.wantStatus(200)
			if err := rt.response().Body.Close(); err != nil {
				t.Fatalf("Response.Body.Close() = %v, want nil", err)
			}
		})
	}
}

// TestRoundTripClosesRequestBodyOnError verifies that a RoundTrip which fails
// closes the request body before returning, rather than leaving the body
// writer goroutine to close it at some later point.
//
// net/http inspects the request body as soon as RoundTrip returns to decide
// whether it needs to close the body itself, so a close which happens
// concurrently with the return is too late. See golang/go#60041.
func TestRoundTripClosesRequestBodyOnError(t *testing.T) {
	for _, tt := range []struct {
		name          string
		sendExpect100 bool
	}{{
		// The body writer has started, and is blocked reading from the body.
		name:          "body writer started",
		sendExpect100: false,
	}, {
		// The body writer never started, because the client is still waiting
		// for the server to send 100 Continue.
		name:          "body writer not started",
		sendExpect100: true,
	}} {
		synctestSubtest(t, tt.name, func(t *testing.T) {
			tc := newTestClientConn(t)
			tc.greet()

			body := newTestRequestBody()
			req, _ := http.NewRequest("POST", "https://example.tld/", body)
			if tt.sendExpect100 {
				req.Header.Set("Expect", "100-continue")
			}
			rt := tc.roundTrip(req)
			st := tc.wantStream(streamTypeRequest)
			st.wantHeaders(nil)

			// The server resets the request stream, failing the request.
			st.Reset(uint64(errH3InternalError))
			rt.wantError("server reset the request stream")

			if got := body.closeCount(); got != 1 {
				t.Errorf("Request.Body closed %v times when RoundTrip returned, want 1", got)
			}
		})
	}
}

func TestRoundTripExpect100Continue(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var callCount1xx, callCount100, callCount100Wait int
		trace := &httptrace.ClientTrace{
			Got1xxResponse: func(code int, header textproto.MIMEHeader) error {
				callCount1xx++
				return nil
			},
			Got100Continue: func() {
				callCount100++
			},
			Wait100Continue: func() {
				callCount100Wait++
			},
		}

		tc := newTestClientConn(t)
		tc.greet()
		clientBody := []byte("client's body that will be sent later")
		serverBody := []byte("server's body")

		// Client sends an Expect: 100-continue request.
		req, _ := http.NewRequestWithContext(httptrace.WithClientTrace(t.Context(), trace), "GET", "https://example.tld/", bytes.NewBuffer(clientBody))
		req.Header = http.Header{"Expect": {"100-continue"}}
		rt := tc.roundTrip(req)
		st := tc.wantStream(streamTypeRequest)

		// Server reads the header.
		st.wantHeaders(nil)
		st.wantIdle("client has yet to send its body")

		// Server responds with HTTP status 100.
		st.writeHeaders(http.Header{
			":status": []string{"100"},
		})

		// Client sends its body after receiving HTTP status 100 response.
		st.wantData(clientBody)

		// The server sends its response after getting the client's body.
		st.writeHeaders(http.Header{
			":status": []string{"200"},
		})
		st.writeData(serverBody)
		st.CloseWrite()

		// Client receives the response from server.
		rt.wantStatus(200)
		rt.wantBody(serverBody)

		gotCount := []int{callCount1xx, callCount100, callCount100Wait}
		if !slices.Equal(gotCount, []int{1, 1, 1}) {
			t.Errorf("Got1xxResponse, Got100Continue, and Wait100Continue was called %v times respectively, want [1 1 1]", gotCount)
		}
	})
}

// TestRoundTripInformationalHeaders verifies that informational 1xx statuses
// are never treated as the final status of a response.
func TestRoundTripInformationalHeaders(t *testing.T) {
	for _, tt := range []struct {
		name          string
		sendExpect100 bool
		infoStatuses  []int
	}{
		{
			name:          "unexpected 100 without expect header",
			sendExpect100: false,
			infoStatuses:  []int{100},
		},
		{
			name:          "duplicate 100 continue",
			sendExpect100: true,
			infoStatuses:  []int{100, 100},
		},
		{
			name:          "interleaved 1xx and 100 continue",
			sendExpect100: true,
			infoStatuses:  []int{103, 100, 102},
		},
		{
			name:          "1xx with no 100 continue",
			sendExpect100: true, // Client sends Expect: 100-continue, but server never sends 100.
			infoStatuses:  []int{103, 102},
		},
	} {
		synctestSubtest(t, tt.name, func(t *testing.T) {
			tc := newTestClientConn(t)
			tc.greet()

			body := []byte("request payload")
			req, _ := http.NewRequest("POST", "https://example.tld/", bytes.NewReader(body))
			if tt.sendExpect100 {
				req.Header.Set("Expect", "100-continue")
			}

			rt := tc.roundTrip(req)
			st := tc.wantStream(streamTypeRequest)
			st.wantHeaders(nil)

			bodySent := !tt.sendExpect100
			if bodySent {
				st.wantData(body)
				st.wantClosed("body sent")
			}

			for _, status := range tt.infoStatuses {
				st.writeHeaders(http.Header{
					":status": {strconv.Itoa(status)},
				})
				if status == 100 && !bodySent {
					bodySent = true
					st.wantData(body)
					st.wantClosed("body sent after 100 continue")
				}
			}

			st.writeHeaders(http.Header{
				":status": {"200"},
			})
			st.writeData([]byte("response payload"))
			st.CloseWrite()

			rt.wantStatus(200)
			rt.wantBody([]byte("response payload"))
		})
	}
}

func TestRoundTripExpect100ContinueRejected(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var callCount1xx, callCount100, callCount100Wait int
		trace := &httptrace.ClientTrace{
			Got1xxResponse: func(code int, header textproto.MIMEHeader) error {
				callCount1xx++
				return nil
			},
			Got100Continue: func() {
				callCount100++
			},
			Wait100Continue: func() {
				callCount100Wait++
			},
		}

		tc := newTestClientConn(t)
		tc.greet()

		// Client sends an Expect: 100-continue request.
		req, _ := http.NewRequestWithContext(httptrace.WithClientTrace(t.Context(), trace), "GET", "https://example.tld/", bytes.NewBufferString("client's body"))
		req.Header = http.Header{"Expect": {"100-continue"}}
		rt := tc.roundTrip(req)
		st := tc.wantStream(streamTypeRequest)

		// Server reads the header.
		st.wantHeaders(nil)
		st.wantIdle("client has yet to send its body")

		// Server rejects it.
		st.writeHeaders(http.Header{
			":status": []string{"200"},
		})
		st.wantIdle("client does not send its body without getting status 100")
		serverBody := []byte("server's body")
		st.writeData(serverBody)
		st.CloseWrite()

		rt.wantStatus(200)
		rt.wantBody(serverBody)

		gotCount := []int{callCount1xx, callCount100, callCount100Wait}
		if !slices.Equal(gotCount, []int{0, 0, 1}) {
			t.Errorf("Got1xxResponse, Got100Continue, and Wait100Continue was called %v times respectively, want [0 0 1]", gotCount)
		}
	})
}

func TestRoundTripNoBodyClosesStream(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		tc := newTestClientConn(t)
		tc.greet()

		req, _ := http.NewRequest("PUT", "https://example.tld/", nil)
		tc.roundTrip(req)
		st := tc.wantStream(streamTypeRequest)

		st.wantHeaders(nil)
		st.wantClosed("no DATA frames to send")
	})
}

func TestRoundTripReadRespWithNoBody(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		tc := newTestClientConn(t)
		tc.greet()

		// Case 1: we know response body is empty because the server closes the
		// write direction of the stream.
		req, _ := http.NewRequest("GET", "https://example.tld/", nil)
		rt := tc.roundTrip(req)
		st := tc.wantStream(streamTypeRequest)
		st.wantHeaders(nil)
		st.writeHeaders(http.Header{
			":status": {"200"},
		})
		st.CloseWrite()
		rt.wantStatus(200)
		st.wantClosed("request is complete")

		// Case 2: we know response body is empty because the server indicates
		// a Content-Length of 0.
		req, _ = http.NewRequest("GET", "https://example.tld/", nil)
		rt = tc.roundTrip(req)
		st = tc.wantStream(streamTypeRequest)
		st.wantHeaders(nil)
		st.writeHeaders(http.Header{
			":status":        {"200"},
			"content-length": {"0"},
		})
		rt.wantStatus(200)
		st.wantClosed("request is complete")

		// Case 3: we know response body is empty because we sent a HEAD
		// request.
		req, _ = http.NewRequest("HEAD", "https://example.tld/", nil)
		rt = tc.roundTrip(req)
		st = tc.wantStream(streamTypeRequest)
		st.wantHeaders(nil)
		st.writeHeaders(http.Header{
			":status":        {"200"},
			"content-length": {"1000"},
		})
		rt.wantStatus(200)
		st.wantClosed("request is complete")
	})
}

func TestRoundTripWriteTrailer(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		tc := newTestClientConn(t)
		tc.greet()

		var req *http.Request
		req, _ = http.NewRequest("POST", "https://example.tld/", io.MultiReader(
			testReader{readFunc: func(_ []byte) (int, error) {
				req.Trailer["Client-Trailer-A"] = []string{"valuea"}
				// Transport should not send undeclared trailer.
				req.Trailer["Undeclared-Trailer"] = []string{"undeclared"}
				return 0, io.EOF
			}},
			strings.NewReader("a body"),
			testReader{readFunc: func(_ []byte) (int, error) {
				req.Trailer["Client-Trailer-B"] = []string{"valueb"}
				// Transport should not send undeclared trailer.
				req.Trailer["Undeclared-Trailer"] = []string{"undeclared"}
				return 0, io.EOF
			}},
		))
		req.Trailer = http.Header{
			"Client-Trailer-A": nil,
			"Client-Trailer-B": nil,
		}
		tc.roundTrip(req)
		st := tc.wantStream(streamTypeRequest)
		st.wantHeaders(nil)
		st.wantData([]byte("a body"))
		st.wantHeaders(http.Header{
			"Client-Trailer-A": {"valuea"},
			"Client-Trailer-B": {"valueb"},
		})
		st.wantClosed("request is complete")
	})
}

func TestRoundTripWriteTrailerNoBody(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		tc := newTestClientConn(t)
		tc.greet()

		var req *http.Request
		req, _ = http.NewRequest("POST", "https://example.tld/", io.MultiReader(
			testReader{readFunc: func(_ []byte) (int, error) {
				req.Trailer["Client-Trailer-A"] = []string{"valuea"}
				// Transport should not send undeclared trailer.
				req.Trailer["Undeclared-Trailer"] = []string{"undeclared"}
				return 0, io.EOF
			}},
			testReader{readFunc: func(_ []byte) (int, error) {
				req.Trailer["Client-Trailer-B"] = []string{"valueb"}
				// Transport should not send undeclared trailer.
				req.Trailer["Undeclared-Trailer"] = []string{"undeclared"}
				return 0, io.EOF
			}},
		))
		req.Trailer = http.Header{
			"Client-Trailer-A": nil,
			"Client-Trailer-B": nil,
		}
		tc.roundTrip(req)
		st := tc.wantStream(streamTypeRequest)
		st.wantHeaders(nil)
		st.wantHeaders(http.Header{
			"Client-Trailer-A": {"valuea"},
			"Client-Trailer-B": {"valueb"},
		})
		st.wantClosed("request is complete")
	})
}

func TestRoundTripReadTrailer(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		tc := newTestClientConn(t)
		tc.greet()

		var req *http.Request
		req, _ = http.NewRequest("GET", "https://example.tld/", nil)
		rt := tc.roundTrip(req)
		st := tc.wantStream(streamTypeRequest)

		st.wantHeaders(nil)
		st.writeHeaders(http.Header{
			":status": {"200"},
			"trailer": {"Server-Trailer-A, Server-Trailer-B", "server-trailer-c"}, // Should be canonicalized.
		})
		body := []byte("body from server")
		st.writeData(body)
		st.writeHeaders(http.Header{
			"server-trailer-a": {"valuea"},
			// Note that Server-Trailer-B is skipped.
			"server-trailer-c":   {"valuec"},
			"undeclared-trailer": {"undeclared"},
		})

		rt.wantStatus(200)
		// Trailer is stripped off from http.Response.Header and given in http.Response.Trailer.
		rt.wantHeaders(http.Header{})
		rt.wantTrailers(http.Header{
			"Server-Trailer-A": nil,
			"Server-Trailer-B": nil,
			"Server-Trailer-C": nil,
		})

		// Trailer updated after reading the body to EOF.
		rt.wantBody(body)
		rt.wantTrailers(http.Header{
			"Server-Trailer-A": {"valuea"},
			"Server-Trailer-B": nil,
			"Server-Trailer-C": {"valuec"},
			// Transport should accept undeclared trailers.
			"Undeclared-Trailer": {"undeclared"},
		})
		st.wantClosed("request is complete")
	})
}

func TestRoundTripReadTrailerNoBody(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		tc := newTestClientConn(t)
		tc.greet()

		var req *http.Request
		req, _ = http.NewRequest("GET", "https://example.tld/", nil)
		rt := tc.roundTrip(req)
		st := tc.wantStream(streamTypeRequest)

		st.wantHeaders(nil)
		st.writeHeaders(http.Header{
			":status":        {"200"},
			"content-length": {"0"},
			"trailer":        {"Server-Trailer-A, Server-Trailer-B", "server-trailer-c"}, // Should be canonicalized.
		})
		st.writeHeaders(http.Header{
			"server-trailer-a": {"valuea"},
			// Note that Server-Trailer-B is skipped.
			"server-trailer-c":   {"valuec"},
			"undeclared-trailer": {"undeclared"},
		})

		rt.wantStatus(200)
		// Trailer is stripped off from http.Response.Header and given in http.Response.Trailer.
		rt.wantHeaders(http.Header{"Content-Length": {"0"}})
		rt.wantTrailers(http.Header{
			"Server-Trailer-A": nil,
			"Server-Trailer-B": nil,
			"Server-Trailer-C": nil,
		})

		// Trailer updated after reading the empty body to EOF.
		rt.wantBody(make([]byte, 0))
		rt.wantTrailers(http.Header{
			"Server-Trailer-A": {"valuea"},
			"Server-Trailer-B": nil,
			"Server-Trailer-C": {"valuec"},
			// Transport should accept undeclared trailers.
			"Undeclared-Trailer": {"undeclared"},
		})
		st.wantClosed("request is complete")
	})
}

func TestRoundTrip103EarlyHints(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		firstHeader := http.Header{
			":status": {"103"},
			"Link":    {"</style.css>; rel=preload; as=style"},
		}
		secondHeader := http.Header{
			":status": {"103"},
			"Link":    {"</style.css>; rel=preload; as=style", "</script.js>; rel=preload; as=script"},
		}

		var respCounter int
		trace := &httptrace.ClientTrace{
			Got1xxResponse: func(code int, header textproto.MIMEHeader) error {
				var wantHeader textproto.MIMEHeader
				switch respCounter {
				case 0:
					wantHeader = textproto.MIMEHeader(firstHeader)
				case 1:
					wantHeader = textproto.MIMEHeader(secondHeader)
				default:
					t.Error("Unexpected 1xx response")
				}
				wantHeader.Del(":status")
				if !reflect.DeepEqual(header, wantHeader) {
					t.Errorf("got %v early hints header, want %v", header, wantHeader)
				}
				respCounter++
				return nil
			},
		}
		req, _ := http.NewRequestWithContext(httptrace.WithClientTrace(t.Context(), trace), "GET", "https://example.tld/", nil)

		tc := newTestClientConn(t)
		tc.greet()
		rt := tc.roundTrip(req)
		st := tc.wantStream(streamTypeRequest)

		st.wantHeaders(nil)
		st.writeHeaders(firstHeader)
		st.writeHeaders(secondHeader)

		st.writeHeaders(http.Header{
			":status": {"200"},
		})
		body := []byte("some body")
		st.writeData(body)
		st.CloseWrite()

		rt.wantStatus(200)
		rt.wantBody(body)
		st.wantClosed("request is complete")
	})
}

func TestRoundTrip101SwitchingProtocols(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		trace := &httptrace.ClientTrace{
			Got1xxResponse: func(code int, header textproto.MIMEHeader) error {
				t.Errorf("Got1xxResponse called with code %v", code)
				return nil
			},
		}
		req, _ := http.NewRequestWithContext(httptrace.WithClientTrace(t.Context(), trace), "GET", "https://example.tld/", nil)

		tc := newTestClientConn(t)
		tc.greet()
		rt := tc.roundTrip(req)
		st := tc.wantStream(streamTypeRequest)

		st.wantHeaders(nil)
		st.writeHeaders({
			":status": {"101"},
		})

		rt.wantError("unsupported 101 response")
		st.wantClosed("closed after error")
	})
}

func TestRoundTripGzipEnabled(t *testing.T) {
	tests := []struct {
		name     string
		explicit bool
	}{
		{
			name:     "transparent",
			explicit: false,
		},
		{
			name:     "explicit",
			explicit: true,
		},
	}
	for _, tt := range tests {
		synctestSubtest(t, tt.name, func(t *testing.T) {
			tc := newTestClientConn(t)
			tc.greet()

			req, _ := http.NewRequest("GET", "https://example.tld/", nil)
			if tt.explicit {
				req.Header.Set("Accept-Encoding", "gzip")
			}
			rt := tc.roundTrip(req)
			st := tc.wantStream(streamTypeRequest)

			// Verify that client sends Accept-Encoding: gzip.
			st.wantSomeHeaders(http.Header{
				"Accept-Encoding": []string{"gzip"},
			})

			// Server responds with gzip.
			var buf bytes.Buffer
			gw := gzip.NewWriter(&buf)
			gw.Write([]byte("hello world"))
			gw.Close()
			st.writeHeaders(http.Header{
				":status":          []string{"200"},
				"content-encoding": []string{"gzip"},
				"content-length":   []string{strconv.Itoa(buf.Len())},
			})
			st.writeData(buf.Bytes())
			st.CloseWrite()

			rt.wantStatus(200)

			if tt.explicit {
				// When user explicitly sets gzip, the server response should
				// be given as is.
				rt.wantBody(buf.Bytes())
				resp, err := rt.result()
				if err != nil {
					t.Fatal(err)
				}
				if resp.Header.Get("Content-Encoding") != "gzip" {
					t.Errorf("Content-Encoding = %q, want gzip", resp.Header.Get("Content-Encoding"))
				}
				if resp.Header.Get("Content-Length") != strconv.Itoa(buf.Len()) {
					t.Errorf("Content-Length = %q, want %d", resp.Header.Get("Content-Length"), buf.Len())
				}
				if resp.ContentLength != int64(buf.Len()) {
					t.Errorf("ContentLength = %d, want %d", resp.ContentLength, buf.Len())
				}
				if resp.Uncompressed {
					t.Errorf("Uncompressed = true, want false")
				}
			} else {
				// When gzip is transparently set, we automatically decode the
				// response body, and make sure stale information about the
				// gzip content length and encoding are updated.
				rt.wantBody([]byte("hello world"))
				resp, err := rt.result()
				if err != nil {
					t.Fatal(err)
				}
				if resp.Header.Get("Content-Encoding") != "" {
					t.Errorf("Content-Encoding = %q, want empty", resp.Header.Get("Content-Encoding"))
				}
				if resp.Header.Get("Content-Length") != "" {
					t.Errorf("Content-Length = %q, want empty", resp.Header.Get("Content-Length"))
				}
				if resp.ContentLength != -1 {
					t.Errorf("ContentLength = %d, want -1", resp.ContentLength)
				}
				if !resp.Uncompressed {
					t.Errorf("Uncompressed = false, want true")
				}
			}
		})
	}
}

func TestRoundTripGzipDisabled(t *testing.T) {
	tests := []struct {
		name  string
		setup func(tc *testClientConn, req *http.Request, wantHeaders http.Header)
	}{
		{
			name: "explicitly disabled",
			setup: func(tc *testClientConn, req *http.Request, wantHeaders http.Header) {
				tc.tr.tr1.DisableCompression = true
			},
		},
		{
			name: "HEAD request",
			setup: func(tc *testClientConn, req *http.Request, wantHeaders http.Header) {
				req.Method = "HEAD"
				wantHeaders.Set(":method", "HEAD")
			},
		},
		{
			name: "contains Range header",
			setup: func(tc *testClientConn, req *http.Request, wantHeaders http.Header) {
				req.Header.Set("Range", "bytes=0-10")
				wantHeaders.Set("Range", "bytes=0-10")
			},
		},
		{
			name: "contains Accept-Encoding-identity header",
			setup: func(tc *testClientConn, req *http.Request, wantHeaders http.Header) {
				req.Header.Set("Accept-Encoding", "identity")
				wantHeaders.Set("Accept-Encoding", "identity")
			},
		},
	}
	for _, tt := range tests {
		synctestSubtest(t, tt.name, func(t *testing.T) {
			tc := newTestClientConn(t)
			req, _ := http.NewRequest("GET", "https://example.tld/", nil)
			wantHeaders := http.Header{
				":authority": []string{"example.tld"},
				":method":    []string{"GET"},
				":path":      []string{"/"},
				":scheme":    []string{"https"},
				"User-Agent": []string{"Go-http-client/3.0"},
			}
			tt.setup(tc, req, wantHeaders)
			tc.greet()

			rt := tc.roundTrip(req)
			st := tc.wantStream(streamTypeRequest)

			// Verify that client does not send Accept-Encoding: gzip.
			st.wantHeaders(wantHeaders)

			st.writeHeaders(http.Header{
				":status": []string{"200"},
			})
			rt.wantStatus(200)
		})
	}
}

func TestRoundTripGzipWithTrailers(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		tc := newTestClientConn(t)
		tc.greet()

		req, _ := http.NewRequest("GET", "https://example.tld/", nil)
		rt := tc.roundTrip(req)
		st := tc.wantStream(streamTypeRequest)

		// Verify that client sends Accept-Encoding: gzip.
		st.wantSomeHeaders(http.Header{
			"Accept-Encoding": []string{"gzip"},
		})

		// Server responds with gzip and trailer declaration.
		var buf bytes.Buffer
		gw := gzip.NewWriter(&buf)
		gw.Write([]byte("hello world"))
		gw.Close()
		st.writeHeaders(http.Header{
			":status":          []string{"200"},
			"content-encoding": []string{"gzip"},
			"trailer":          []string{"Server-Trailer-A"},
		})
		st.writeData(buf.Bytes())
		st.writeHeaders(http.Header{
			"server-trailer-a": {"valuea"},
		})
		st.CloseWrite()

		rt.wantStatus(200)
		rt.wantTrailers(http.Header{
			"Server-Trailer-A": nil,
		})
		rt.wantBody([]byte("hello world"))
		rt.wantTrailers(http.Header{
			"Server-Trailer-A": {"valuea"},
		})
		st.wantClosed("request is complete")
	})
}

func TestRoundTripHeaderLimits(t *testing.T) {
	for _, test := range []struct {
		name                   string
		infoHeaders            []http.Header
		usesGot1xxResponseHook bool
		header                 http.Header
		trailer                http.Header
		maxHeaderBytes         int64
		valid                  bool
	}{{
		name: "within limits",
		header: {
			":status": {"200"},
			"x-foo":   {strings.Repeat("x", 1000)},
		},
		maxHeaderBytes: 1500,
		valid:          true,
	}, {
		name: "too many header bytes",
		header: {
			":status": {"200"},
			"x-foo":   {strings.Repeat("x", 1000)},
			"x-bar":   {strings.Repeat("x", 1000)},
		},
		maxHeaderBytes: 1500,
	}, {
		name: "1xx responses over limit without hook",
		infoHeaders: {{
			":status": {"103"},
			"x-foo":   {strings.Repeat("x", 1000)},
		}, {
			":status": {"103"},
			"x-foo":   {strings.Repeat("x", 1000)},
		}},
		header: {
			":status": {"200"},
		},
		maxHeaderBytes: 1500,
	}, {
		name: "1xx responses within per-response limit with hook",
		infoHeaders: {{
			":status": {"103"},
			"x-foo":   {strings.Repeat("x", 1000)},
		}, {
			":status": {"103"},
			"x-foo":   {strings.Repeat("x", 1000)},
		}},
		usesGot1xxResponseHook: true,
		header: {
			":status": {"200"},
		},
		maxHeaderBytes: 1500,
		valid:          true,
	}, {
		name: "1xx responses over total limit with hook",
		infoHeaders: {{
			":status": {"103"},
			"x-foo":   {strings.Repeat("x", 2000)},
		}},
		usesGot1xxResponseHook: true,
		header: {
			":status": {"200"},
		},
		maxHeaderBytes: 1500,
	}, {
		name: "1xx responses declared trailer over limit without hook",
		infoHeaders: {{
			":status": {"103"},
			"trailer": {strings.Repeat("x", 1000)},
		}, {
			":status": {"103"},
			"trailer": {strings.Repeat("x", 1000)},
		}},
		header: {
			":status": {"200"},
		},
		maxHeaderBytes: 1500,
	}, {
		name: "declared trailer bytes over limit",
		header: {
			":status": {"200"},
			"trailer": {strings.Repeat("a,", 50)},
		},
		maxHeaderBytes: 1500,
	}, {
		name: "sent trailer within limits",
		header: {
			":status": {"200"},
			"trailer": {"x-foo"},
		},
		trailer: {
			"x-foo": {strings.Repeat("x", 1000)},
		},
		maxHeaderBytes: 1500,
		valid:          true,
	}, {
		name: "too many sent trailer bytes",
		header: {
			":status": {"200"},
			"trailer": {"x-foo, x-bar"},
		},
		trailer: {
			"x-foo": {strings.Repeat("x", 1000)},
			"x-bar": {strings.Repeat("x", 1000)},
		},
		maxHeaderBytes: 1500,
	}} {
		synctestSubtest(t, test.name, func(t *testing.T) {
			tc := newTestClientConn(t)
			tc.tr.tr1.MaxResponseHeaderBytes = test.maxHeaderBytes
			tc.greet()

			ctx := t.Context()
			if test.usesGot1xxResponseHook {
				ctx = httptrace.WithClientTrace(ctx, &httptrace.ClientTrace{
					Got1xxResponse: func(code int, header textproto.MIMEHeader) error {
						return nil
					},
				})
			}
			req, _ := http.NewRequestWithContext(ctx, "GET", "https://example.tld/", nil)
			rt := tc.roundTrip(req)
			st := tc.wantStream(streamTypeRequest)
			st.wantHeaders(nil)
			for _, h := range append(test.infoHeaders, test.header) {
				st.writeHeaders(h)
				if rt.done() {
					break
				}
			}

			if test.trailer == nil {
				st.CloseWrite()
				if !test.valid {
					rt.wantError("response headers exceed limit")
					return
				}
				rt.wantStatus(200)
				return
			}

			rt.wantStatus(200)
			st.writeHeaders(test.trailer)
			st.CloseWrite()
			_, err := rt.readBody()
			if (err == nil) != test.valid {
				t.Fatalf("readBody() = %v, want valid=%v", err, test.valid)
			}
		})
	}
}

func TestRoundTripResponseHeaderTimeout(t *testing.T) {
	const timeout = 10 * time.Millisecond
	waitForTimeout := func(rt *testRoundTrip, d time.Duration) {
		rt.t.Helper()
		time.Sleep(d - 1)
		if rt.done() {
			rt.t.Fatal("RoundTrip returned early before timeout")
		}
		time.Sleep(1)
	}
	for _, test := range []struct {
		name    string
		hasBody bool
		fn      func(rt *testRoundTrip, st *testQUICStream, bodyw *io.PipeWriter, cancel context.CancelFunc)
		wantErr error
	}{{
		name: "no body",
		fn: func(rt *testRoundTrip, _ *testQUICStream, _ *io.PipeWriter, _ context.CancelFunc) {
			waitForTimeout(rt, timeout)
		},
		wantErr: errRespHeaderTimeout,
	}, {
		name:    "after body",
		hasBody: true,
		fn: func(rt *testRoundTrip, _ *testQUICStream, bodyw *io.PipeWriter, _ context.CancelFunc) {
			// Uploading longer than ResponseHeaderTimeout does not time out.
			time.Sleep(2 * timeout)
			if rt.done() {
				rt.t.Fatal("RoundTrip timed out while writing request body")
			}
			bodyw.Write([]byte("hello"))
			bodyw.Close()
			waitForTimeout(rt, timeout)
		},
		wantErr: errRespHeaderTimeout,
	}, {
		name:    "server stops reading body",
		hasBody: true,
		fn: func(rt *testRoundTrip, st *testQUICStream, bodyw *io.PipeWriter, _ context.CancelFunc) {
			st.CloseRead(uint64(errH3NoError))
			synctest.Wait()
			bodyw.Write([]byte("ignored"))
			waitForTimeout(rt, timeout)
		},
		wantErr: errRespHeaderTimeout,
	}, {
		name: "1xx before timeout",
		fn: func(rt *testRoundTrip, st *testQUICStream, _ *io.PipeWriter, _ context.CancelFunc) {
			time.Sleep(timeout / 2)
			st.writeHeaders(http.Header{":status": {"103"}})
			waitForTimeout(rt, timeout/2)
		},
		wantErr: errRespHeaderTimeout,
	}, {
		name: "mid-header stall",
		fn: func(rt *testRoundTrip, st *testQUICStream, _ *io.PipeWriter, _ context.CancelFunc) {
			// Server writes a HEADERS frame header without its payload.
			st.writeVarint(int64(frameTypeHeaders))
			st.writeVarint(10)
			st.Flush()
			waitForTimeout(rt, timeout)
		},
		wantErr: errRespHeaderTimeout,
	}, {
		name: "unknown frame stall",
		fn: func(rt *testRoundTrip, st *testQUICStream, _ *io.PipeWriter, _ context.CancelFunc) {
			// Server writes an unknown frame header without its payload.
			st.writeVarint(0x1f + 0x21)
			st.writeVarint(10)
			st.Flush()
			waitForTimeout(rt, timeout)
		},
		wantErr: errRespHeaderTimeout,
	}, {
		name: "response body after headers",
		fn: func(rt *testRoundTrip, st *testQUICStream, _ *io.PipeWriter, _ context.CancelFunc) {
			st.writeHeaders(http.Header{":status": {"200"}})
			rt.wantStatus(200)
			// Timeout does not apply after response headers are received.
			time.Sleep(2 * timeout)
			st.writeData([]byte("response body"))
			st.CloseWrite()
			rt.wantBody([]byte("response body"))
		},
	}, {
		name:    "early headers before body completes",
		hasBody: true,
		fn: func(rt *testRoundTrip, st *testQUICStream, bodyw *io.PipeWriter, _ context.CancelFunc) {
			st.writeHeaders(http.Header{":status": {"200"}})
			rt.wantStatus(200)
			// Finishing the request body after response headers does not start the timeout.
			bodyw.Write([]byte("late body"))
			bodyw.Close()
			time.Sleep(2 * timeout)
			st.writeData([]byte("response body"))
			st.CloseWrite()
			rt.wantBody([]byte("response body"))
		},
	}, {
		name: "request context canceled",
		fn: func(_ *testRoundTrip, _ *testQUICStream, _ *io.PipeWriter, cancel context.CancelFunc) {
			time.Sleep(timeout / 2)
			cancel()
		},
		wantErr: context.Canceled,
	}} {
		synctest.Subtest(t, test.name, func(t *testing.T) {
			tc := newTestClientConn(t)
			tc.tr.tr1.ResponseHeaderTimeout = timeout
			tc.greet()

			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			var body io.Reader
			var bodyw *io.PipeWriter
			if test.hasBody {
				body, bodyw = io.Pipe()
				defer bodyw.Close()
			}
			req, _ := http.NewRequestWithContext(ctx, "GET", "https://example.tld/", body)
			rt := tc.roundTrip(req)
			st := tc.wantStream(streamTypeRequest)
			st.wantHeaders(nil)
			if !test.hasBody {
				st.wantClosed("request has no body")
			}

			test.fn(rt, st, bodyw, cancel)
			if err := rt.err(); err != test.wantErr {
				t.Fatalf("RoundTrip error = %v; want %v", err, test.wantErr)
			}
			if got := tc.cc.InFlight(); got != 0 {
				t.Errorf("cc.InFlight() = %d; want 0", got)
			}
		})
	}
}

func TestRoundTripTrace(t *testing.T) {
	for _, test := range []struct {
		name       string
		fn         func(ctx context.Context, tc *testClientConn)
		wantEvents []string
	}{{
		name: "no body with 103",
		fn: func(ctx context.Context, tc *testClientConn) {
			req, _ := http.NewRequestWithContext(ctx, "GET", "https://example.tld/", nil)
			rt := tc.roundTrip(req)
			st := tc.wantStream(streamTypeRequest)
			st.wantHeaders(nil)
			st.wantClosed("request has no body")

			st.writeHeaders(http.Header{":status": {"103"}})
			st.writeHeaders(http.Header{":status": {"200"}})
			st.CloseWrite()
			rt.wantStatus(200)
			rt.response().Body.Close()
		},
		wantEvents: []string{"WroteHeaders", "WroteRequest(nil)", "GotFirstResponseByte"},
	}, {
		name: "unknown frame before stream reset",
		fn: func(ctx context.Context, tc *testClientConn) {
			req, _ := http.NewRequestWithContext(ctx, "GET", "https://example.tld/", nil)
			rt := tc.roundTrip(req)
			st := tc.wantStream(streamTypeRequest)
			st.wantHeaders(nil)
			st.wantClosed("request has no body")

			// Unknown frame before HEADERS must not trigger GotFirstResponseByte.
			st.writeVarint(0x1f + 0x21)
			st.writeVarint(0)
			st.Flush()
			synctest.Wait()

			st.Reset(uint64(errH3InternalError))
			rt.wantError("server reset stream")
		},
		wantEvents: []string{"WroteHeaders", "WroteRequest(nil)"},
	}, {
		name: "body with 100-continue",
		fn: func(ctx context.Context, tc *testClientConn) {
			req, _ := http.NewRequestWithContext(ctx, "POST", "https://example.tld/", strings.NewReader("hello"))
			req.Header.Set("Expect", "100-continue")
			rt := tc.roundTrip(req)
			st := tc.wantStream(streamTypeRequest)
			st.wantHeaders(nil)

			st.writeHeaders(http.Header{":status": {"100"}})
			st.wantData([]byte("hello"))
			st.wantClosed("request body finished")
			synctest.Wait()

			st.writeHeaders(http.Header{":status": {"200"}})
			st.CloseWrite()
			rt.wantStatus(200)
			rt.response().Body.Close()
		},
		wantEvents: []string{"WroteHeaders", "Wait100Continue", "GotFirstResponseByte", "Got100Continue", "WroteRequest(nil)"},
	}, {
		name: "100-continue rejected with final response",
		fn: func(ctx context.Context, tc *testClientConn) {
			req, _ := http.NewRequestWithContext(ctx, "POST", "https://example.tld/", strings.NewReader("hello"))
			req.Header.Set("Expect", "100-continue")
			rt := tc.roundTrip(req)
			st := tc.wantStream(streamTypeRequest)
			st.wantHeaders(nil)

			st.writeHeaders(http.Header{":status": {"403"}})
			st.CloseWrite()
			rt.wantStatus(403)
			rt.response().Body.Close()
		},
		wantEvents: []string{"WroteHeaders", "Wait100Continue", "GotFirstResponseByte", "WroteRequest(nil)"},
	}, {
		name: "100-continue reset before response",
		fn: func(ctx context.Context, tc *testClientConn) {
			req, _ := http.NewRequestWithContext(ctx, "POST", "https://example.tld/", strings.NewReader("hello"))
			req.Header.Set("Expect", "100-continue")
			rt := tc.roundTrip(req)
			st := tc.wantStream(streamTypeRequest)
			st.wantHeaders(nil)

			st.Reset(uint64(errH3InternalError))
			rt.wantError("server reset stream")
		},
		wantEvents: []string{"WroteHeaders", "Wait100Continue", "WroteRequest(err)"},
	}, {
		name: "body read error",
		fn: func(ctx context.Context, tc *testClientConn) {
			bodyr, bodyw := io.Pipe()
			req, _ := http.NewRequestWithContext(ctx, "POST", "https://example.tld/", bodyr)
			rt := tc.roundTrip(req)
			st := tc.wantStream(streamTypeRequest)
			st.wantHeaders(nil)

			bodyw.CloseWithError(errors.New("read failed"))
			rt.wantError("request body read error")
		},
		wantEvents: []string{"WroteHeaders", "WroteRequest(err)"},
	}, {
		name: "body ignored by server",
		fn: func(ctx context.Context, tc *testClientConn) {
			bodyr, bodyw := io.Pipe()
			defer bodyw.Close()
			req, _ := http.NewRequestWithContext(ctx, "POST", "https://example.tld/", bodyr)
			rt := tc.roundTrip(req)
			st := tc.wantStream(streamTypeRequest)
			st.wantHeaders(nil)

			st.CloseRead(uint64(errH3NoError))
			synctest.Wait()
			bodyw.Write([]byte("ignored"))
			synctest.Wait()

			st.writeHeaders(http.Header{":status": {"200"}})
			st.CloseWrite()
			rt.wantStatus(200)
			rt.response().Body.Close()
		},
		wantEvents: []string{"WroteHeaders", "WroteRequest(err)", "GotFirstResponseByte"},
	}, {
		name: "header encode error",
		fn: func(ctx context.Context, tc *testClientConn) {
			req, _ := http.NewRequestWithContext(ctx, "GET", "https://example.tld/", nil)
			req.Header.Set("Connection", "invalid")
			rt := tc.roundTrip(req)
			rt.wantError("invalid Connection header")
		},
		wantEvents: []string{"WroteRequest(err)"},
	}} {
		synctest.Subtest(t, test.name, func(t *testing.T) {
			tc := newTestClientConn(t)
			tc.greet()

			var mu sync.Mutex
			var events []string
			add := func(s string) {
				mu.Lock()
				events = append(events, s)
				mu.Unlock()
			}
			trace := &httptrace.ClientTrace{
				WroteHeaders:         func() { add("WroteHeaders") },
				Wait100Continue:      func() { add("Wait100Continue") },
				Got100Continue:       func() { add("Got100Continue") },
				GotFirstResponseByte: func() { add("GotFirstResponseByte") },
				WroteRequest: func(info httptrace.WroteRequestInfo) {
					if info.Err != nil {
						add("WroteRequest(err)")
					} else {
						add("WroteRequest(nil)")
					}
				},
			}
			ctx := httptrace.WithClientTrace(t.Context(), trace)
			test.fn(ctx, tc)
			mu.Lock()
			defer mu.Unlock()
			if !slices.Equal(events, test.wantEvents) {
				t.Errorf("events = %v, want %v", events, test.wantEvents)
			}
		})
	}
}
