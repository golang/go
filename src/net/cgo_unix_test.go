// Copyright 2013 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !netgo && ((cgo && unix) || darwin)

package net

import (
	"context"
	"internal/testenv"
	"runtime"
	"testing"
)

func TestCgoLookupIP(t *testing.T) {
	defer dnsWaitGroup.Wait()
	ctx := context.Background()
	_, err := cgoLookupIP(ctx, "ip", "localhost")
	if err != nil {
		t.Error(err)
	}
}

func TestCgoLookupIPWithCancel(t *testing.T) {
	defer dnsWaitGroup.Wait()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	_, err := cgoLookupIP(ctx, "ip", "localhost")
	if err != nil {
		t.Error(err)
	}
}

func TestCgoLookupIPv6Only(t *testing.T) {
	if runtime.GOOS == "solaris" || runtime.GOOS == "illumos" {
		t.Skipf("getaddrinfo is asked for IPv4-mapped addresses on %s", runtime.GOOS)
	}
	if addrs, _ := goLookupIPFiles("ip6", "localhost"); len(addrs) == 0 {
		t.Skip("no IPv6 address for localhost in the hosts file")
	}
	defer dnsWaitGroup.Wait()
	addrs, err := cgoLookupIP(t.Context(), "ip6", "localhost")
	if err != nil {
		t.Fatal(err)
	}
	for _, addr := range addrs {
		if !ipv6only(addr) {
			t.Errorf("got %v; want only IPv6 addresses", addr)
		}
	}
}

func TestCgoLookupPort(t *testing.T) {
	defer dnsWaitGroup.Wait()
	ctx := context.Background()
	_, err := cgoLookupPort(ctx, "tcp", "smtp")
	if err != nil {
		t.Error(err)
	}
}

func TestCgoLookupPortWithCancel(t *testing.T) {
	defer dnsWaitGroup.Wait()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	_, err := cgoLookupPort(ctx, "tcp", "smtp")
	if err != nil {
		t.Error(err)
	}
}

func TestCgoLookupPTR(t *testing.T) {
	defer dnsWaitGroup.Wait()
	ctx := context.Background()
	_, err := cgoLookupPTR(ctx, "127.0.0.1")
	if err != nil {
		t.Error(err)
	}
}

func TestCgoLookupPTRWithCancel(t *testing.T) {
	defer dnsWaitGroup.Wait()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	_, err := cgoLookupPTR(ctx, "127.0.0.1")
	if err != nil {
		t.Error(err)
	}
}

func TestCgoLookupCNAME(t *testing.T) {
	mustHaveExternalNetwork(t)
	testenv.SkipFlakyNet(t)
	defer dnsWaitGroup.Wait()
	if _, err := cgoLookupCNAME(t.Context(), "www.iana.org."); err != nil {
		t.Error(err)
	}
}
