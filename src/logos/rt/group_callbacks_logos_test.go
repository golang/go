// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package rt

import (
	"context"
	"runtime"
	"sync"
	"testing"
	"time"
)

type groupCallbackContext struct {
	context.Context
	onDone func()
	onErr  func()
}

func (c *groupCallbackContext) Done() <-chan struct{} {
	if c.onDone != nil {
		c.onDone()
	}
	return c.Context.Done()
}

func (c *groupCallbackContext) Err() error {
	if c.onErr != nil {
		c.onErr()
	}
	return c.Context.Err()
}

func boundedGroupJoin(t *testing.T, wait func() error) error {
	t.Helper()
	result := make(chan error, 1)
	go func() { result <- wait() }()
	select {
	case err := <-result:
		return err
	case <-time.After(10 * time.Second):
		buf := make([]byte, 128<<10)
		n := runtime.Stack(buf, true)
		t.Fatalf("group join stalled:\n%s", buf[:n])
		return nil
	}
}

func TestGroupWaitReentrantDone(t *testing.T) {
	g, child := NewGroup(context.Background(), 0)
	ctx := &groupCallbackContext{Context: context.Background(), onDone: func() { g.WaitAbandoned(nil) }}
	if err := boundedGroupJoin(t, func() error { return g.WaitContext(ctx) }); err != nil {
		t.Fatalf("empty join: %v", err)
	}
	if child.Err() != context.Canceled {
		t.Fatal("completed join left the group context live")
	}
}

func TestGroupWaitRegistrationCancellation(t *testing.T) {
	for _, name := range []string{"precanceled", "duringDone"} {
		t.Run(name, func(t *testing.T) {
			g, child := NewGroup(context.Background(), 0)
			release := make(chan struct{})
			unblock := sync.OnceFunc(func() { close(release) })
			defer unblock()
			g.Go(func(context.Context) error { <-release; return nil })
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			wait := &groupCallbackContext{Context: ctx, onErr: func() { g.WaitAbandoned(nil) }}
			if name == "precanceled" {
				cancel()
			} else {
				wait.onDone = cancel
			}
			err := boundedGroupJoin(t, func() error { return g.WaitContext(wait) })
			checkAbandonment(t, err, context.Canceled)
			checkWaitMarker(t, g, err, true)
			if child.Err() != nil {
				t.Fatal("abandoning the wait canceled the child")
			}
			unblock()
			if err := boundedGroupJoin(t, g.Wait); err != nil {
				t.Fatalf("rejoin: %v", err)
			}
			checkWaitMarker(t, g, err, false)
		})
	}
}

func TestGroupFailureReentrantCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	parent := &groupCallbackContext{Context: ctx}
	g, child := NewGroup(parent, 0)
	wait, stop := context.WithCancel(t.Context())
	defer stop()
	release := make(chan struct{})
	finishCancellation := sync.OnceFunc(func() { close(release) })
	defer finishCancellation()
	parent.onDone = func() {
		stop()
		g.WaitAbandoned(nil)
		<-release
	}
	g.Go(func(context.Context) error { <-child.Done(); return context.Canceled })
	g.Go(func(context.Context) error { return errGroupFirst })
	err := boundedGroupJoin(t, func() error { return g.WaitContext(wait) })
	checkAbandonment(t, err, context.Canceled)
	checkWaitMarker(t, g, err, true)
	finishCancellation()
	if got := boundedGroupJoin(t, g.Wait); got != errGroupFirst {
		t.Fatalf("rejoin = %v, want first failure %v", got, errGroupFirst)
	}
	checkWaitMarker(t, g, err, false)
	defer func() {
		if got := recover(); got != "logos: Group.Wait called twice" {
			t.Fatalf("second join panic = %v", got)
		}
	}()
	_ = g.Wait()
}
