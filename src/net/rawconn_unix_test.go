// Copyright 2017 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build unix

package net

import (
	"errors"
	"os"
	"syscall"
	"testing"
	"time"
)

func readRawConn(c syscall.RawConn, b []byte) (int, error) {
	var operr error
	var n int
	err := c.Read(func(s uintptr) bool {
		n, operr = syscall.Read(int(s), b)
		if operr == syscall.EAGAIN {
			return false
		}
		return true
	})
	if err != nil {
		return n, err
	}
	return n, operr
}

func writeRawConn(c syscall.RawConn, b []byte) error {
	var operr error
	err := c.Write(func(s uintptr) bool {
		_, operr = syscall.Write(int(s), b)
		if operr == syscall.EAGAIN {
			return false
		}
		return true
	})
	if err != nil {
		return err
	}
	return operr
}

func controlRawConn(c syscall.RawConn, addr Addr) error {
	var operr error
	fn := func(s uintptr) {
		_, operr = syscall.GetsockoptInt(int(s), syscall.SOL_SOCKET, syscall.SO_REUSEADDR)
		if operr != nil {
			return
		}
		switch addr := addr.(type) {
		case *TCPAddr:
			// There's no guarantee that IP-level socket
			// options work well with dual stack sockets.
			// A simple solution would be to take a look
			// at the bound address to the raw connection
			// and to classify the address family of the
			// underlying socket by the bound address:
			//
			// - When IP.To16() != nil and IP.To4() == nil,
			//   we can assume that the raw connection
			//   consists of an IPv6 socket using only
			//   IPv6 addresses.
			//
			// - When IP.To16() == nil and IP.To4() != nil,
			//   the raw connection consists of an IPv4
			//   socket using only IPv4 addresses.
			//
			// - Otherwise, the raw connection is a dual
			//   stack socket, an IPv6 socket using IPv6
			//   addresses including IPv4-mapped or
			//   IPv4-embedded IPv6 addresses.
			if addr.IP.To16() != nil && addr.IP.To4() == nil {
				operr = syscall.SetsockoptInt(int(s), syscall.IPPROTO_IPV6, syscall.IPV6_UNICAST_HOPS, 1)
			} else if addr.IP.To16() == nil && addr.IP.To4() != nil {
				operr = syscall.SetsockoptInt(int(s), syscall.IPPROTO_IP, syscall.IP_TTL, 1)
			}
		}
	}
	if err := c.Control(fn); err != nil {
		return err
	}
	return operr
}

func controlOnConnSetup(network string, address string, c syscall.RawConn) error {
	var operr error
	var fn func(uintptr)
	switch network {
	case "tcp", "udp", "ip":
		return errors.New("ambiguous network: " + network)
	case "unix", "unixpacket", "unixgram":
		fn = func(s uintptr) {
			_, operr = syscall.GetsockoptInt(int(s), syscall.SOL_SOCKET, syscall.SO_ERROR)
		}
	default:
		switch network[len(network)-1] {
		case '4':
			fn = func(s uintptr) {
				operr = syscall.SetsockoptInt(int(s), syscall.IPPROTO_IP, syscall.IP_TTL, 1)
			}
		case '6':
			fn = func(s uintptr) {
				operr = syscall.SetsockoptInt(int(s), syscall.IPPROTO_IPV6, syscall.IPV6_UNICAST_HOPS, 1)
			}
		default:
			return errors.New("unknown network: " + network)
		}
	}
	if err := c.Control(fn); err != nil {
		return err
	}
	return operr
}

// Issue 73919: retry blocked datagram writes even when the poller does not
// report that the socket is writable again.
func TestRawConnWriteRetry(t *testing.T) {
	if !testableNetwork("udp4") {
		t.Skipf("skipping: udp4 not available")
	}
	// The callback returns false for the first failures calls to simulate
	// EAGAIN. The socket stays writable, so the poller reports nothing new.
	// The socket is unbound so that the write is retried on every system.
	write := func(t *testing.T, failures int, setup func(*UDPConn)) (calls int, err error) {
		s, err := syscall.Socket(syscall.AF_INET, syscall.SOCK_DGRAM, 0)
		if err != nil {
			t.Fatal(err)
		}
		f := os.NewFile(uintptr(s), "udp")
		pc, err := FilePacketConn(f)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		c := pc.(*UDPConn)
		defer c.Close()
		setup(c)
		raw, err := c.SyscallConn()
		if err != nil {
			t.Fatal(err)
		}
		err = raw.Write(func(uintptr) bool {
			calls++
			return calls > failures
		})
		return calls, err
	}
	const never = 1 << 30
	t.Run("Retry", func(t *testing.T) {
		calls, err := write(t, 6, func(c *UDPConn) { c.SetWriteDeadline(time.Now().Add(10 * time.Second)) })
		if err != nil {
			t.Fatalf("Write: %v (callback called %d times)", err, calls)
		}
	})
	t.Run("Deadline", func(t *testing.T) {
		calls, err := write(t, never, func(c *UDPConn) { c.SetWriteDeadline(time.Now().Add(300 * time.Millisecond)) })
		if !isDeadlineExceeded(err) || calls < 3 {
			t.Fatalf("Write: got %v after %d calls, want deadline exceeded after retries", err, calls)
		}
	})
	t.Run("Close", func(t *testing.T) {
		_, err := write(t, never, func(c *UDPConn) { time.AfterFunc(100*time.Millisecond, func() { c.Close() }) })
		if err == nil {
			t.Fatal("Write succeeded on a closed connection")
		}
	})
}
