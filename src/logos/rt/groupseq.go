// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package rt

import (
	"cmp"
	"context"
	"errors"
	"io"
	"iter"
	"slices"
	"sync"
	"sync/atomic"
)

var ErrNotOwned = errors.New("logos: group stage result is not owned by the stage")

// Discarder disposes of a finished result that the stage owns and does not
// deliver. The lowering names one of the three implementations below as the
// last type argument of a group stage entry.
type Discarder[R any] interface {
	Discard(R)
}

// CloseResult closes every discarded result. The lowering picks it when the
// result type implements io.Closer.
type CloseResult[R io.Closer] struct{}

func (CloseResult[R]) Discard(r R) {
	_ = r.Close()
}

// CloseResultIfCloser closes a discarded result whose dynamic type
// implements io.Closer. The lowering picks it when the result type is an
// interface or a type parameter.
type CloseResultIfCloser[R any] struct{}

func (CloseResultIfCloser[R]) Discard(r R) {
	if c, ok := any(r).(io.Closer); ok {
		_ = c.Close()
	}
}

// LeaveResultOpen leaves every discarded result open. The lowering picks it
// when the result type cannot implement io.Closer.
type LeaveResultOpen[R any] struct{}

func (LeaveResultOpen[R]) Discard(R) {}

type stageClosePanic struct{ value any }

// GroupStageClose distinguishes a worker's cleanup panic from a segment
// lambda panic, which the stage must report as a PanicError.
func GroupStageClose(discard func()) {
	defer func() {
		if p := recover(); p != nil {
			panic(stageClosePanic{p})
		}
	}()
	discard()
}

func GroupSeq[S, R any, D Discarder[R]](ctx context.Context, limit int, src iter.Seq[S], f func(context.Context, S) (R, bool, error)) iter.Seq2[R, error] {
	s := newGroupStage[S, R, D](limit, f)
	return s.ranged(ctx, func() { s.fromSeq(src) })
}

func GroupSeqUnordered[S, R any, D Discarder[R]](ctx context.Context, limit int, src iter.Seq[S], f func(context.Context, S) (R, bool, error)) iter.Seq2[R, error] {
	s := newGroupStage[S, R, D](limit, f)
	s.completion = true
	return s.ranged(ctx, func() { s.fromSeq(src) })
}

func GroupChan[S, R any, D Discarder[R]](ctx context.Context, limit int, src <-chan S, f func(context.Context, S) (R, bool, error)) iter.Seq2[R, error] {
	s := newGroupStage[S, R, D](limit, f)
	s.chanMode = true
	return s.ranged(ctx, func() { s.fromChan(src) })
}

func GroupChanUnordered[S, R any, D Discarder[R]](ctx context.Context, limit int, src <-chan S, f func(context.Context, S) (R, bool, error)) iter.Seq2[R, error] {
	s := newGroupStage[S, R, D](limit, f)
	s.completion = true
	s.chanMode = true
	return s.ranged(ctx, func() { s.fromChan(src) })
}

// GroupSeqStage callbacks return a value, whether to deliver it, whether
// the stage owns it, and any failure. Errors never encode ownership.
func GroupSeqStage[S, R any, D Discarder[R]](ctx context.Context, limit int, src iter.Seq[S], f func(context.Context, S) (R, bool, bool, error)) iter.Seq2[R, error] {
	s := &groupStage[S, R, D]{limit: limit, f: f}
	return s.ranged(ctx, func() { s.fromSeq(src) })
}

func GroupSeqStageUnordered[S, R any, D Discarder[R]](ctx context.Context, limit int, src iter.Seq[S], f func(context.Context, S) (R, bool, bool, error)) iter.Seq2[R, error] {
	s := &groupStage[S, R, D]{limit: limit, completion: true, f: f}
	return s.ranged(ctx, func() { s.fromSeq(src) })
}

func GroupChanStage[S, R any, D Discarder[R]](ctx context.Context, limit int, src <-chan S, f func(context.Context, S) (R, bool, bool, error)) iter.Seq2[R, error] {
	s := &groupStage[S, R, D]{limit: limit, chanMode: true, f: f}
	return s.ranged(ctx, func() { s.fromChan(src) })
}

func GroupChanStageUnordered[S, R any, D Discarder[R]](ctx context.Context, limit int, src <-chan S, f func(context.Context, S) (R, bool, bool, error)) iter.Seq2[R, error] {
	s := &groupStage[S, R, D]{limit: limit, completion: true, chanMode: true, f: f}
	return s.ranged(ctx, func() { s.fromChan(src) })
}

type groupItem[R any] struct {
	idx      int
	slotKey  int
	keep     bool
	owned    bool
	finished bool
	r        R
	err      error
}

type groupJob[S any] struct {
	idx int
	v   S
}

type groupStage[S, R any, D Discarder[R]] struct {
	limit      int
	f          func(context.Context, S) (R, bool, bool, error)
	f3         func(context.Context, S) (R, bool, error)
	workerFn   func(context.Context) error
	completion bool
	chanMode   bool
	failKnown  atomic.Bool
	headReady  atomic.Bool
	endedCache atomic.Bool

	yield   func(R, error) bool
	gdone   <-chan struct{}
	pdone   <-chan struct{}
	sdone   <-chan struct{}
	g       *Group
	cancel  context.CancelFunc
	wake    chan struct{}
	spawned int
	started int
	held    int
	stopped bool
	joined  bool
	err     error
	headErr error

	mu         sync.Mutex
	cond       sync.Cond
	jobs       []groupJob[S]
	jhead      int
	idle       int
	waiting    bool
	closed     bool
	ring       []groupItem[R]
	rmask      int
	buffered   int
	failureIdx int
	failureErr error
	done       int
	next       int
	closePanic any
}

func newGroupStage[S, R any, D Discarder[R]](limit int, f func(context.Context, S) (R, bool, error)) *groupStage[S, R, D] {
	// Only the original three-result API uses ErrNotOwned as a control value.
	return &groupStage[S, R, D]{limit: limit, f3: f}
}

func initialStageRingSize(limit int) int {
	target := min(max(limit, 1), 64)
	n := 1
	for n < target {
		n *= 2
	}
	return n
}

func (s *groupStage[S, R, D]) ranged(ctx context.Context, drive func()) iter.Seq2[R, error] {
	limit := s.limit
	var used atomic.Bool
	return func(yield func(R, error) bool) {
		if limit <= 0 {
			panic("logos: group stage limit must be positive")
		}
		if !used.CompareAndSwap(false, true) {
			panic("logos: group stage sequence ranged twice")
		}
		defer func() { s, ctx, drive = nil, nil, nil }()
		s.start(ctx, yield)
		defer s.join()
		if s.live() {
			drive()
			s.drain()
		}
		s.conclude(ctx)
	}
}

func (s *groupStage[S, R, D]) start(ctx context.Context, yield func(R, error) bool) {
	s.yield = yield
	segCtx, cancel := context.WithCancel(ctx)
	g, gctx := NewGroup(segCtx, 0)
	monitorBounded(g)
	s.g, s.cancel, s.gdone = g, cancel, gctx.Done()
	s.pdone = ctx.Done()
	s.sdone = segCtx.Done()
	s.wake = make(chan struct{}, 1)
	s.cond.L = &s.mu
	s.workerFn = s.work
	initCap := initialStageRingSize(s.limit)
	s.ring = make([]groupItem[R], initCap)
	s.rmask = initCap - 1
	s.jobs = make([]groupJob[S], 0, initCap)
}

func chanClosed(ch <-chan struct{}) bool {
	select {
	case <-ch:
		return true
	default:
		return false
	}
}

func (s *groupStage[S, R, D]) ended() bool {
	if s.endedCache.Load() {
		return true
	}
	if chanClosed(s.gdone) || (s.pdone != nil && chanClosed(s.pdone)) {
		s.endedCache.Store(true)
		return true
	}
	return false
}

func (s *groupStage[S, R, D]) live() bool {
	if s.stopped || s.headErr != nil {
		return false
	}
	return !s.ended()
}

func (s *groupStage[S, R, D]) pulling() bool {
	return s.live() && !s.failKnown.Load()
}

func (s *groupStage[S, R, D]) notifyWake() {
	select {
	case s.wake <- struct{}{}:
	default:
	}
}

func (s *groupStage[S, R, D]) fromSeq(src iter.Seq[S]) {
	src(func(v S) bool {
		if !s.slot() {
			return false
		}
		s.spawn(v)
		return true
	})
}

func (s *groupStage[S, R, D]) fromChan(src <-chan S) {
	for {
		s.flush()
		if !s.pulling() {
			return
		}
		var in <-chan S
		if s.held < s.limit {
			in = src
		}
		select {
		case v, ok := <-in:
			if !ok {
				return
			}
			s.spawn(v)
		case <-s.wake:
		case <-s.gdone:
			return
		case <-s.pdone:
			return
		}
	}
}

func (s *groupStage[S, R, D]) shouldWait(stopOnFail bool) bool {
	s.mu.Lock()
	ready := s.buffered > 0 && s.ring[s.next&s.rmask].finished
	if ready || (stopOnFail && s.failKnown.Load()) || !s.live() {
		s.mu.Unlock()
		return false
	}
	s.waiting = true
	s.mu.Unlock()
	return true
}

func (s *groupStage[S, R, D]) slot() bool {
	for {
		s.flush()
		if !s.pulling() {
			return false
		}
		if s.held < s.limit {
			return true
		}
		if s.shouldWait(true) {
			s.await()
		}
	}
}

func (s *groupStage[S, R, D]) drain() {
	for {
		s.flush()
		if s.held == 0 || !s.live() {
			return
		}
		if s.shouldWait(false) {
			s.await()
		}
	}
}

func (s *groupStage[S, R, D]) await() {
	if s.pdone == nil {
		select {
		case <-s.wake:
		case <-s.gdone:
		}
		return
	}
	select {
	case <-s.wake:
	case <-s.gdone:
	case <-s.pdone:
	}
}

func (s *groupStage[S, R, D]) spawn(v S) {
	idx := s.spawned
	s.spawned++
	s.held++
	if !s.enqueue(groupJob[S]{idx: idx, v: v}) && s.started < s.limit {
		s.started++
		s.g.Go(s.workerFn)
	}
}

func (s *groupStage[S, R, D]) enqueue(j groupJob[S]) bool {
	s.mu.Lock()
	if len(s.jobs) == cap(s.jobs) && s.jhead > 0 {
		n := copy(s.jobs, s.jobs[s.jhead:])
		clear(s.jobs[n:])
		s.jobs, s.jhead = s.jobs[:n], 0
	}
	s.jobs = append(s.jobs, j)
	if s.idle == 0 {
		s.mu.Unlock()
		return false
	}
	s.idle--
	s.mu.Unlock()
	s.cond.Signal()
	return true
}

func (s *groupStage[S, R, D]) work(ctx context.Context) error {
	curIdx := 0
	goexiting := false
	defer func() {
		if goexiting {
			it := groupItem[R]{
				idx: curIdx,
				err: errors.New("logos: group stage callback called runtime.Goexit"),
			}
			s.publishFailure(&it)
		}
	}()
	j, ok := s.take()
	for ok {
		curIdx = j.idx
		goexiting = true
		it := s.callWithFlag(ctx, j, &goexiting)
		goexiting = false
		if it.err != nil && s.completion {
			s.failKnown.Store(true)
			s.notifyWake()
			return it.err
		}
		if !it.finished {
			j, ok = s.finishAndTake(it)
		} else {
			j, ok = s.take()
		}
	}
	return nil
}

func (s *groupStage[S, R, D]) invoke(ctx context.Context, v S) (r R, keep, owned bool, err error) {
	if s.f3 != nil {
		r, keep, err = s.f3(ctx, v)
		if err == ErrNotOwned {
			return r, keep, false, nil
		}
		return r, keep, true, err
	}
	return s.f(ctx, v)
}

func (s *groupStage[S, R, D]) call(ctx context.Context, j groupJob[S]) groupItem[R] {
	goexiting := true
	defer func() {
		if goexiting {
			it := groupItem[R]{
				idx: j.idx,
				err: errors.New("logos: group stage callback called runtime.Goexit"),
			}
			s.publishFailure(&it)
		}
	}()
	it := s.callWithFlag(ctx, j, &goexiting)
	goexiting = false
	return it
}

func (s *groupStage[S, R, D]) callWithFlag(ctx context.Context, j groupJob[S], goexiting *bool) (it groupItem[R]) {
	it.idx = j.idx
	returned := false
	defer func() {
		if returned {
			return
		}
		switch p := recover().(type) {
		case stageClosePanic:
			*goexiting = false
			s.mu.Lock()
			s.closePanic = p.value
			s.mu.Unlock()
			it.owned = false
			s.cancel()
			s.notifyWake()
		default:
			it.err = &PanicError{Value: p, Stack: stackTrace()}
			if p != nil {
				*goexiting = false
				s.publishFailure(&it)
			}
		}
	}()
	it.r, it.keep, it.owned, it.err = s.invoke(ctx, j.v)
	returned = true
	return it
}

func (s *groupStage[S, R, D]) publishFailure(it *groupItem[R]) {
	it.finished = true
	if s.completion {
		s.failKnown.Store(true)
		s.g.fail(it.err)
		s.notifyWake()
	} else {
		s.finish(*it)
	}
}

func (s *groupStage[S, R, D]) popJobLocked() groupJob[S] {
	j := s.jobs[s.jhead]
	s.jobs[s.jhead] = groupJob[S]{}
	s.jhead++
	if s.jhead == len(s.jobs) {
		s.jobs, s.jhead = s.jobs[:0], 0
	}
	return j
}

func (s *groupStage[S, R, D]) takeLocked() (groupJob[S], bool) {
	for s.jhead == len(s.jobs) && !s.closed {
		s.idle++
		s.cond.Wait()
	}
	if s.jhead == len(s.jobs) {
		return groupJob[S]{}, false
	}
	return s.popJobLocked(), true
}

func (s *groupStage[S, R, D]) take() (groupJob[S], bool) {
	s.mu.Lock()
	j, ok := s.takeLocked()
	s.mu.Unlock()
	return j, ok
}

func (s *groupStage[S, R, D]) stopWorkers() {
	s.mu.Lock()
	s.closed = true
	s.mu.Unlock()
	s.cond.Broadcast()
}

func (s *groupStage[S, R, D]) growRingLocked(need int) {
	n := max(len(s.ring)*2, 1)
	for n < need {
		n *= 2
	}
	nextRing := make([]groupItem[R], n)
	mask := n - 1
	for i := range s.ring {
		if s.ring[i].finished {
			k := s.ring[i].slotKey
			nextRing[k&mask] = s.ring[i]
		}
	}
	s.ring = nextRing
	s.rmask = mask
}

func (s *groupStage[S, R, D]) finishLocked(it groupItem[R]) bool {
	if it.err != nil {
		if s.failureErr == nil || it.idx < s.failureIdx {
			if !s.ended() {
				s.failureIdx, s.failureErr = it.idx, it.err
			}
		}
		s.failKnown.Store(true)
	}
	key := it.idx
	if s.completion {
		key = s.done
	}
	s.done++
	if key-s.next >= len(s.ring) {
		s.growRingLocked(key - s.next + 1)
	}
	it.slotKey = key
	it.finished = true
	s.ring[key&s.rmask] = it
	s.buffered++
	if key == s.next {
		s.headReady.Store(true)
	}
	if (key == s.next || it.err != nil) && (s.chanMode || s.waiting) {
		s.waiting = false
		return true
	}
	return false
}

func (s *groupStage[S, R, D]) finish(it groupItem[R]) {
	s.mu.Lock()
	needWake := s.finishLocked(it)
	s.mu.Unlock()
	if needWake {
		s.notifyWake()
	}
}

func (s *groupStage[S, R, D]) finishAndTake(it groupItem[R]) (groupJob[S], bool) {
	s.mu.Lock()
	needWake := s.finishLocked(it)
	if s.jhead < len(s.jobs) {
		j := s.popJobLocked()
		s.mu.Unlock()
		if needWake {
			s.notifyWake()
		}
		return j, true
	}
	if needWake {
		s.notifyWake()
	}
	j, ok := s.takeLocked()
	s.mu.Unlock()
	return j, ok
}

func (s *groupStage[S, R, D]) pop() (groupItem[R], bool) {
	s.mu.Lock()
	if !s.live() {
		s.mu.Unlock()
		return groupItem[R]{}, false
	}
	if s.buffered == 0 {
		s.headReady.Store(false)
		s.mu.Unlock()
		return groupItem[R]{}, false
	}
	slot := &s.ring[s.next&s.rmask]
	if !slot.finished {
		s.headReady.Store(false)
		s.mu.Unlock()
		return groupItem[R]{}, false
	}
	it := *slot
	*slot = groupItem[R]{}
	s.next++
	s.buffered--
	s.headReady.Store(s.buffered > 0 && s.ring[s.next&s.rmask].finished)
	s.mu.Unlock()
	return it, true
}

func (s *groupStage[S, R, D]) flush() {
	for s.held != 0 && s.headReady.Load() {
		it, ok := s.pop()
		if !ok {
			return
		}
		s.process(it)
	}
}

func (s *groupStage[S, R, D]) process(it groupItem[R]) {
	s.held--
	if it.err != nil {
		s.headErr = it.err
		return
	}
	if !it.keep {
		if it.owned {
			s.discard(it.r)
		}
		return
	}
	if !s.yield(it.r, nil) {
		s.stopped = true
	}
}

func (s *groupStage[S, R, D]) conclude(ctx context.Context) {
	err := s.join()
	if s.stopped {
		return
	}
	err = cmp.Or(s.headErr, s.failureErr, err, ctx.Err())
	if err != nil {
		var zero R
		s.yield(zero, err)
	}
}

func (s *groupStage[S, R, D]) join() error {
	if !s.joined {
		s.joined = true
		select {
		case <-s.pdone:
			<-s.sdone
		default:
		}
		s.cancel()
		s.stopWorkers()
		s.err = s.g.Wait()
		s.abandon()
		if s.closePanic != nil {
			panic(s.closePanic)
		}
	}
	return s.err
}

func (s *groupStage[S, R, D]) abandon() {
	if s.buffered == 0 {
		s.ring = nil
		s.workerFn = nil
		return
	}
	lost := make([]groupItem[R], 0, s.buffered)
	for i := range s.ring {
		it := s.ring[i]
		if it.finished && it.err == nil && it.owned {
			lost = append(lost, it)
		}
	}
	s.ring = nil
	s.workerFn = nil
	s.buffered = 0
	slices.SortFunc(lost, func(a, b groupItem[R]) int { return cmp.Compare(b.idx, a.idx) })
	s.discardAll(lost)
}

func (s *groupStage[S, R, D]) discardAll(items []groupItem[R]) {
	if len(items) == 0 {
		return
	}
	defer s.discardAll(items[1:])
	s.discard(items[0].r)
}

func (s *groupStage[S, R, D]) discard(r R) {
	var d D
	d.Discard(r)
}
