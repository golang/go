// Copyright 2013 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !netgo && ((cgo && unix) || darwin)

package net

import (
	"context"
	"internal/testenv"
	"testing"
	"unsafe"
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

func TestCgoResStateSize(t *testing.T) {
	resStateSize := unsafe.Sizeof(_C_struct___res_state{})
	if resStateSize == 0 {
		t.Skip("cgo resolver does not allocate struct __res_state on this platform")
	}

	const canarySize = 4096
	mem := _C_malloc(resStateSize + canarySize)
	defer _C_free(mem)
	memSlice := unsafe.Slice((*byte)(mem), resStateSize+canarySize)
	stateBuf := memSlice[:resStateSize]
	canary := memSlice[resStateSize:]
	state := (*_C_struct___res_state)(unsafe.Pointer(&memSlice[0]))

	checkCanary := func(stage string, fill byte) {
		t.Helper()
		var past int
		for i, b := range canary {
			if b != fill {
				past = i + 1
			}
		}
		if past > 0 {
			t.Fatalf("%s wrote %d bytes past sizeof(_C_struct___res_state) (%d)", stage, past, resStateSize)
		}
	}

	for _, fill := range []byte{0xa5, 0x5a} {
		clear(stateBuf)
		for i := range canary {
			canary[i] = fill
		}

		err := _C_res_ninit(state)
		checkCanary("res_ninit", fill)
		if err != nil {
			t.Fatalf("res_ninit: %v", err)
		}

		_C_res_nclose(state)
		checkCanary("res_nclose", fill)
	}
}
