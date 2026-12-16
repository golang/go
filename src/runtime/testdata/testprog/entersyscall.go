// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build unix

package main

import (
	"fmt"
	"os"
	"runtime"
	"strconv"
	"sync"
	"syscall"
)

func init() {
	register("EntersyscallSTW", EntersyscallSTW)
}

func read(fd int, p []byte) (int, error) {
	for {
		n, err := syscall.Read(fd, p)
		if err == syscall.EINTR {
			continue
		}
		return n, err
	}
}

func write(fd int, p []byte) (int, error) {
	for {
		n, err := syscall.Write(fd, p)
		if err == syscall.EINTR {
			continue
		}
		return n, err
	}
}

func readEnv(env string) int {
	val, ok := os.LookupEnv(env)
	if !ok {
		panic(fmt.Sprintf("%s not set", env))
	}
	fd, err := strconv.ParseInt(val, 10, 64)
	if err != nil {
		panic(err)
	}
	return int(fd)
}

// Regression test for https://go.dev/issue/81759.
//
// GO_TEST_ENTERSYSCALLSTW_RFD is the FD to read from.
// GO_TEST_ENTERSYSCALLSTW_WFD is the FD to write to.
//
// Each byte read gets an acknowledgment byte written. The parent won't write
// the next byte until the previous is acknowledged.
//
// We have multiple goroutines reading and acknowledging. Since the parent only
// writes one at a time, we expect ~all but one reader to be blocked in the read
// system call at all times (ignoring the time it takes to loop back into read
// after a write).
//
// In the background, we continuously call runtime.GC. These STWs must steal
// the P's from the M's blocked in read. Once STW starts, no one can send
// acknowledgments, so the parent will never unblock the readers.
//
// If entersyscall and STW race and misses the STW request, as in
// https://go.dev/issue/81759, the STW will never complete and the process will
// hang.
func EntersyscallSTW() {
	rfd := readEnv("GO_TEST_ENTERSYSCALLSTW_RFD")
	wfd := readEnv("GO_TEST_ENTERSYSCALLSTW_WFD")

	go func() {
		for {
			runtime.GC()
		}
	}()

	// Readers.
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() {
			for {
				var buf [1]byte
				n, err := read(rfd, buf[:])
				if n == 0 {
					return
				}
				if err != nil {
					panic(err)
				}
				_, err = write(wfd, buf[:])
				if err == syscall.EPIPE {
					return
				}
				if err != nil {
					panic(err)
				}
			}
		})
	}

	wg.Wait()

	println("OK")
}
