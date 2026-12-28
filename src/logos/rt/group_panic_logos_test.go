// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package rt

import (
	"bytes"
	"context"
	"iter"
	"os"
	"os/exec"
	"runtime"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"
)

func TestGroupNilPanic(t *testing.T) {
	mode := os.Getenv("LOGOS_TEST_PANICNIL")
	if mode == "" {
		for _, m := range []string{"0", "1"} {
			t.Run("panicnil="+m, func(t *testing.T) {
				cmd := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^(TestGroupNilPanic|TestGroupGoexitChildJoins)$", "-test.timeout=30s")
				cmd.Env = append(os.Environ(), "LOGOS_TEST_PANICNIL="+m, "GODEBUG="+os.Getenv("GODEBUG")+",panicnil="+m)
				if out, err := cmd.CombinedOutput(); err != nil {
					t.Fatalf("%v\n%s", err, out)
				}
			})
		}
		return
	}

	for _, boundary := range []string{"Group", "GroupSeq", "GroupSeqUnordered", "GroupChan", "GroupChanUnordered"} {
		for _, scenario := range []string{"single", "sibling", "return"} {
			t.Run(boundary+"/"+scenario, func(t *testing.T) {
				synctest.Test(t, func(t *testing.T) {
					checkNilPanic(t, boundary, scenario, mode)
				})
			})
		}
	}
}

func checkNilPanic(t *testing.T, boundary, scenario, mode string) {
	jobs := []int{0}
	ready := make(chan struct{})
	if scenario == "sibling" {
		jobs = append(jobs, 1)
	} else {
		close(ready)
	}
	work := func(ctx context.Context, i int) (int, bool, error) {
		if i == 1 {
			close(ready)
			select {
			case <-ctx.Done():
				return 0, false, ctx.Err()
			case <-time.After(time.Second):
				t.Error("sibling never received cancellation")
				return 0, false, nil
			}
		}
		<-ready
		if scenario == "return" {
			return 42, true, nil
		}
		panic(nil)
	}
	result, err := runPanicJobs(t, boundary, jobs, work)
	if scenario == "return" {
		if result != 42 {
			t.Errorf("result = %d, want 42", result)
		}
		if err != nil {
			t.Fatalf("normal return produced %T", err)
		}
		return
	}
	p, ok := err.(*PanicError)
	if !ok || p == nil || !bytes.Contains(p.Stack, []byte("checkNilPanic")) {
		t.Fatalf("got %T, want PanicError with child stack", err)
	}
	v, _ := p.Value.(*runtime.PanicNilError)
	if mode == "0" && v == nil || mode == "1" && p.Value != nil {
		t.Errorf("panicnil=%s: wrong recovered value %T", mode, p.Value)
	}
}

func runPanicJobs(t *testing.T, boundary string, jobs []int, work func(context.Context, int) (int, bool, error)) (int, error) {
	if boundary == "Group" {
		g, _ := NewGroup(t.Context(), 2)
		var result int
		for _, i := range jobs {
			g.Go(func(ctx context.Context) error {
				v, _, err := work(ctx, i)
				if i == 0 {
					result = v
				}
				return err
			})
		}
		joinErr := g.Wait()
		return result, joinErr
	}
	stage := panicStage(t.Context(), boundary, jobs, work)
	count := 0
	var result int
	var err error
	for v, e := range stage {
		count++
		result = v
		err = e
	}
	if count != 1 {
		t.Fatalf("stage yielded %d times, want once", count)
	}
	return result, err
}

func TestGroupStageGoexitCleanupPanic(t *testing.T) {
	for _, boundary := range []string{"GroupSeq", "GroupSeqUnordered", "GroupChan", "GroupChanUnordered"} {
		t.Run(boundary, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				work := func(ctx context.Context, i int) (int, bool, error) {
					defer panic("cleanup failed")
					runtime.Goexit()
					return 0, false, nil
				}
				_, err := runPanicJobs(t, boundary, []int{0}, work)
				p, ok := err.(*PanicError)
				if !ok || p == nil {
					t.Fatalf("got %T, want *PanicError", err)
				}
				if p.Value != "cleanup failed" {
					t.Errorf("panic value = %v (%T), want %q", p.Value, p.Value, "cleanup failed")
				}
				if !bytes.Contains(p.Stack, []byte("TestGroupStageGoexitCleanupPanic")) {
					t.Errorf("stack does not contain test name:\n%s", p.Stack)
				}
			})
		})
	}
}

func panicStage(ctx context.Context, boundary string, jobs []int, work func(context.Context, int) (int, bool, error)) iter.Seq2[int, error] {
	switch boundary {
	case "GroupSeq", "GroupSeqUnordered":
		start := GroupSeq[int, int, LeaveResultOpen[int]]
		if boundary == "GroupSeqUnordered" {
			start = GroupSeqUnordered[int, int, LeaveResultOpen[int]]
		}
		return start(ctx, 2, slices.Values(jobs), work)
	case "GroupChan", "GroupChanUnordered":
		start := GroupChan[int, int, LeaveResultOpen[int]]
		if boundary == "GroupChanUnordered" {
			start = GroupChanUnordered[int, int, LeaveResultOpen[int]]
		}
		ch := make(chan int, len(jobs))
		for _, i := range jobs {
			ch <- i
		}
		close(ch)
		return start(ctx, 2, ch, work)
	}
	panic("unknown stage: " + boundary)
}

type selfPanickingStringer struct{ calls int }

func (s *selfPanickingStringer) String() string {
	s.calls++
	if s.calls == 1 {
		panic(s)
	}
	return "recursive formatting"
}

func TestGroupPanicRendering(t *testing.T) {
	const prefix = "logos: group child panicked: "
	for _, tc := range []struct {
		name  string
		value any
		want  string
	}{
		{"typedNil", (*panicPtrErr)(nil), ""},
		{"stringer", new(selfPanickingStringer), ""},
		{"both", panicBoth{}, "as-error"},
		{"ordinary", &panicPtrErr{"ordinary"}, "ordinary"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g, _ := NewGroup(t.Context(), 1)
			g.Go(func(context.Context) error { panic(tc.value) })
			p, ok := g.Wait().(*PanicError)
			if !ok || p == nil || p.Value != tc.value || len(p.Stack) == 0 {
				t.Fatal("child panic lost before rendering")
			}
			stack := bytes.Clone(p.Stack)
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("PanicError.Error panicked with %T", r)
				}
			}()
			got := p.Error()
			if tc.want != "" {
				if got != prefix+tc.want {
					t.Errorf("Error() = %q, want %q", got, prefix+tc.want)
				}
			} else if !strings.HasPrefix(got, prefix) || len(got) <= len(prefix) || len(got) > 512 {
				t.Errorf("invalid panic fallback (%d bytes)", len(got))
			}
			if s, ok := tc.value.(*selfPanickingStringer); ok && s.calls != 1 {
				t.Errorf("String called %d times, want once", s.calls)
			}
			if p.Value != tc.value || !bytes.Equal(p.Stack, stack) {
				t.Error("rendering changed panic value or stack")
			}
		})
	}
}
