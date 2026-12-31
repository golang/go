// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build unix

package main

// Test that a preemption signal that arrives while a thread created by C
// is entering or leaving Go does not disable later preemption signals.

/*
#include <pthread.h>
#include <stddef.h>

extern void goCallbackPreemptNop();
extern void goCallbackPreemptSpin();

static void* callbackPreemptThread(void* arg) {
	int i, j;

	for (i = 0; i < 20; i++) {
		for (j = 0; j < 1000; j++) {
			goCallbackPreemptNop();
		}
		goCallbackPreemptSpin();
	}
	return NULL;
}

static int startCallbackPreemptThread(pthread_t* t) {
	return pthread_create(t, NULL, callbackPreemptThread, NULL);
}

static void joinCallbackPreemptThread(pthread_t* t) {
	pthread_join(*t, NULL);
}
*/
import "C"

import (
	"fmt"
	"os"
	"runtime"
	"sync/atomic"
)

func init() {
	register("CgoCallbackPreempt", CgoCallbackPreempt)
}

// callbackPreemptStops counts completed stop-the-worlds.
var callbackPreemptStops atomic.Uint64

//export goCallbackPreemptNop
func goCallbackPreemptNop() {}

//export goCallbackPreemptSpin
func goCallbackPreemptSpin() {
	// Wait for two more stops, so that at least one of them starts while
	// this loop is running. The loop can only be stopped by a signal.
	n := callbackPreemptStops.Load() + 2
	for callbackPreemptStops.Load() < n {
	}
}

func CgoCallbackPreempt() {
	// The failure symptom is that ReadMemStats never returns. Instead of
	// using an arbitrary timeout, let the test deadline expire.
	var t C.pthread_t
	if C.startCallbackPreemptThread(&t) != 0 {
		fmt.Println("pthread_create failed")
		os.Exit(1)
	}
	var done atomic.Bool
	go func() {
		C.joinCallbackPreemptThread(&t)
		done.Store(true)
	}()
	var ms runtime.MemStats
	for !done.Load() {
		runtime.ReadMemStats(&ms)
		callbackPreemptStops.Add(1)
	}
	fmt.Println("OK")
}
