// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package cache

import (
	"container/list"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
)

const traceOutputBytes int64 = 64 << 20

type admissionRequest struct {
	number int
	key    int
}

func admissionTrace(switchAfter int, request func(admissionRequest)) {
	for round := range 40 {
		for i := range 40 {
			n := round*40 + i + 1
			key := i + 1
			if i >= 32 {
				key = 64 + n
			} else if round >= switchAfter {
				key += 32
			}
			request(admissionRequest{n, key})
		}
	}
}

type admissionResult struct {
	requests, hits, hitsAfter20 int
	retained                    int64
}

func replayAdmissionTrace(switchAfter int, offlineLRULimit int64, admit func(admissionRequest, int64) bool) admissionResult {
	var result admissionResult
	var recent list.List
	resident := make(map[int]*list.Element)
	admissionTrace(switchAfter, func(r admissionRequest) {
		result.requests++
		if e, ok := resident[r.key]; ok {
			result.hits++
			if r.number > 800 {
				result.hitsAfter20++
			}
			if e != nil {
				recent.MoveToFront(e)
			}
			return
		}
		if !admit(r, result.retained) {
			return
		}
		var e *list.Element
		if offlineLRULimit != 0 {
			if result.retained+traceOutputBytes > offlineLRULimit {
				delete(resident, recent.Remove(recent.Back()).(int))
			}
			e = recent.PushFront(r.key)
		}
		resident[r.key] = e
		result.retained = int64(len(resident)) * traceOutputBytes
	})
	return result
}

func traceAdmission(limit int64, slots int) func(admissionRequest, int64) bool {
	fifo := make([]int, slots)
	seen := make(map[int]bool, slots)
	next := 0
	return func(r admissionRequest, retained int64) bool {
		if slots != 0 && !seen[r.key] {
			delete(seen, fifo[next])
			fifo[next] = r.key
			seen[r.key] = true
			next = (next + 1) % slots
			return false
		}
		return traceOutputBytes <= limit-retained
	}
}

func TestAdmissionTrace(t *testing.T) {
	const (
		all          = math.MaxInt64
		budget       = 6 << 30
		branchSwitch = 20
		noSwitch     = 40
		perfect      = 2*32 + 40*8
	)
	for _, tt := range []struct {
		name            string
		switchAfter     int
		limit           int64
		slots           int
		offlineLRULimit int64
		want            admissionResult
	}{
		{"all", branchSwitch, all, 0, 0, admissionResult{1600, 1216, 608, 24 << 30}},
		{"first", branchSwitch, budget, 0, 0, admissionResult{1600, 608, 0, 6 << 30}},
		{"second", branchSwitch, budget, perfect, 0, admissionResult{1600, 1152, 576, 4 << 30}},
		{"fifo39", branchSwitch, budget, 39, 0, admissionResult{1600, 0, 0, 0}},
		{"fifo40", branchSwitch, budget, 40, 0, admissionResult{1600, 1152, 576, 4 << 30}},
		{"lru6GiB", branchSwitch, all, 0, budget, admissionResult{1600, 1216, 608, 6 << 30}},
		{"lru2GiB", branchSwitch, all, 0, 2 << 30, admissionResult{1600, 0, 0, 2 << 30}},
		{"fifo40+lru6GiB", branchSwitch, all, 40, budget, admissionResult{1600, 1152, 576, 4 << 30}},
		{"first/no-switch", noSwitch, budget, 0, 0, admissionResult{1600, 1248, 640, 6 << 30}},
		{"second/no-switch", noSwitch, budget, 40, 0, admissionResult{1600, 1216, 640, 2 << 30}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got := replayAdmissionTrace(tt.switchAfter, tt.offlineLRULimit, traceAdmission(tt.limit, tt.slots))
			if got != tt.want {
				t.Errorf("replay = %+v, want %+v", got, tt.want)
			}
		})
	}
}

func traceActionID(key int) ActionID {
	var id ActionID
	binary.BigEndian.PutUint64(id[:8], uint64(key))
	for i := 8; i < len(id); i++ {
		id[i] = byte(key) + byte(i*31)
	}
	return id
}

func TestAdmissionTraceRealReserve(t *testing.T) {
	const budget = 6 << 30
	for _, tt := range []struct {
		name  string
		slots int
		want  admissionResult
	}{
		{"fifo39", 39, admissionResult{1600, 0, 0, 0}},
		{"fifo40", 40, admissionResult{1600, 1152, 576, 4 << 30}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			c := openTrialCache(t, dir, budget+128*int64(entrySize), tt.slots)
			admit := func(r admissionRequest, retained int64) bool {
				release, admitted := c.reserveOptionalWrite(traceActionID(r.key), traceOutputBytes)
				if !admitted {
					return false
				}
				release(true, traceOutputBytes)
				return true
			}
			got := replayAdmissionTrace(20, 0, admit)
			if got != tt.want {
				t.Errorf("replay with real reserve = %+v, want %+v", got, tt.want)
			}
			// The replay writes no archives. All retained bytes must be
			// represented by committed markers, with no pending writers.
			entries, err := os.ReadDir(filepath.Join(dir, optionalPendingDirName))
			if err != nil && !os.IsNotExist(err) {
				t.Fatal(err)
			}
			var committed int64
			for _, e := range entries {
				m, _, err := parseOptionalMarkerName(e.Name())
				if err != nil {
					t.Fatal(err)
				}
				if !m.committed || m.kind != optionalCopyArchive {
					t.Fatalf("unexpected reservation after replay: %s", e.Name())
				}
				committed += m.payload + m.index
			}
			wantCommitted := got.retained + (got.retained/traceOutputBytes)*int64(entrySize)
			if committed != wantCommitted {
				t.Errorf("budget committed = %d, want %d (retained %d plus one entrySize per admitted key)", committed, wantCommitted, got.retained)
			}
		})
	}
}
