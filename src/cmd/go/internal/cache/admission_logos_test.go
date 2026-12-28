// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package cache

import (
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"internal/testenv"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"
)

func measuredUniqueFiles(dir string) optionalMeasure {
	return func(visit func(string, int64)) error {
		var seen []fs.FileInfo
		return filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() {
				return nil
			}
			info, err := d.Info()
			if err != nil || !info.Mode().IsRegular() {
				return nil
			}
			for _, prev := range seen {
				if os.SameFile(prev, info) {
					return nil
				}
			}
			seen = append(seen, info)
			visit(path, info.Size())
			return nil
		})
	}
}

func measuredUniqueBytes(t *testing.T, dir string) int64 {
	t.Helper()
	var total int64
	if err := measuredUniqueFiles(dir)(func(_ string, size int64) { total += size }); err != nil {
		t.Fatal(err)
	}
	return total
}

func openTrialCache(t *testing.T, dir string, limit int64, slots int) *DiskCache {
	t.Helper()
	c, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	if !c.configureOptionalBudgetTrial(limit, slots, measuredUniqueFiles(dir)) {
		t.Fatalf("configureOptionalBudgetTrial(%d) = false", limit)
	}
	return c
}

func admissionKey(seed byte) ActionID {
	var id ActionID
	for i := range id {
		id[i] = seed + byte(i)*31
	}
	return id
}

func admissionData(size int, seed byte) []byte {
	data := make([]byte, size)
	for i := range data {
		data[i] = seed + byte(i/4096)
	}
	return data
}

func mustReserveWrite(t *testing.T, c *DiskCache, key ActionID, size int64) func(bool, int64) {
	t.Helper()
	release, admitted := c.reserveOptionalWrite(key, size)
	if !admitted {
		t.Fatalf("reserveOptionalWrite(%x, %d) rejected, want admitted", key[:4], size)
	}
	return release
}

func mustRejectWrite(t *testing.T, c *DiskCache, key ActionID, size int64) {
	t.Helper()
	release, admitted := c.reserveOptionalWrite(key, size)
	if admitted {
		release(false, 0)
		t.Fatalf("reserveOptionalWrite(%x, %d) admitted, want rejected", key[:4], size)
	}
}

type failAfterReader struct {
	data   []byte
	pos    int64
	failAt int64
}

var errAdmissionRead = errors.New("admission test read failure")

func (r *failAfterReader) Read(p []byte) (int, error) {
	if r.pos >= r.failAt {
		return 0, errAdmissionRead
	}
	n := copy(p, r.data[r.pos:r.failAt])
	r.pos += int64(n)
	return n, nil
}

func (r *failAfterReader) Seek(offset int64, whence int) (int64, error) {
	switch whence {
	case io.SeekStart:
		r.pos = offset
	case io.SeekEnd:
		r.pos = int64(len(r.data)) + offset
	case io.SeekCurrent:
		r.pos += offset
	}
	return r.pos, nil
}

func TestReserveOptionalWriteUnconfigured(t *testing.T) {
	dir := t.TempDir()
	c, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if c.configureOptionalBudgetTrial(0, 64, nil) {
		t.Fatal("configureOptionalBudgetTrial(0) = true, want false")
	}
	release, admitted := c.reserveOptionalWrite(admissionKey(1), 1<<40)
	if !admitted {
		t.Fatal("unconfigured reserve rejected")
	}
	release(true, 1<<40)
	release(true, 1<<40)

	id := admissionKey(2)
	data := admissionData(4096, 7)
	if _, _, err := c.PutOptional(id, bytes.NewReader(data)); err != nil {
		t.Fatal(err)
	}
	got, _, err := GetBytes(c, id)
	if err != nil || !bytes.Equal(got, data) {
		t.Fatalf("GetBytes after unconfigured PutOptional: err=%v equal=%v", err, bytes.Equal(got, data))
	}
}

func TestReserveOptionalPendingAndActual(t *testing.T) {
	dir := t.TempDir()
	c := openTrialCache(t, dir, 2000, 64)
	k1 := admissionKey(11)
	mustRejectWrite(t, c, k1, 900)
	release := mustReserveWrite(t, c, k1, 900)
	release(true, 900)
	release(true, 900)

	k2 := admissionKey(12)
	mustRejectWrite(t, c, k2, 1000)
	mustRejectWrite(t, c, k2, 1000)
	release = mustReserveWrite(t, c, k2, 750)
	release(false, 0)
	release(false, 0)

	mustReserveWrite(t, c, admissionKey(13), 62)(false, 0)
	mustRejectWrite(t, c, admissionKey(14), 2000)
	mustRejectWrite(t, c, admissionKey(14), 2000)

	k5 := admissionKey(15)
	mustRejectWrite(t, c, k5, 100)
	release = mustReserveWrite(t, c, k5, 100)
	release(false, 0)
	release(true, 5000)
	mustRejectWrite(t, c, admissionKey(16), 100)
	mustReserveWrite(t, c, admissionKey(16), 100)(false, 0)
}

func TestReserveOptionalHistoryBound(t *testing.T) {
	dir := t.TempDir()
	c := openTrialCache(t, dir, 2000, 2)
	base := admissionKey(21)
	mustRejectWrite(t, c, base, 900)
	mustReserveWrite(t, c, base, 900)(true, 900)

	x, y, z := admissionKey(22), admissionKey(23), admissionKey(24)
	mustRejectWrite(t, c, x, 100)
	mustRejectWrite(t, c, y, 100)
	mustRejectWrite(t, c, z, 100)
	mustRejectWrite(t, c, x, 100)
	mustReserveWrite(t, c, z, 100)(false, 0)
}

func TestReserveOptionalExecutableSeparatesOutputs(t *testing.T) {
	dir := t.TempDir()
	c := openTrialCache(t, dir, 1600, 64)
	key := admissionKey(41)
	out1 := OutputID(dummyID(9101))
	out2 := OutputID(dummyID(9102))
	if release, admitted := c.reserveOptionalExecutable(key, 700, &out1); admitted {
		release(false, 0)
		t.Fatal("first-seen executable admitted")
	}
	release1, admitted1 := c.reserveOptionalExecutable(key, 700, &out1)
	if !admitted1 {
		t.Fatal("second sighting of the first output rejected")
	}
	defer release1(false, 0)
	if release2, admitted2 := c.reserveOptionalExecutable(key, 700, &out2); admitted2 {
		release2(false, 0)
		t.Fatal("a distinct concurrent output shared the first output's reservation")
	}
}

func TestReserveOptionalExecutableSharesTotal(t *testing.T) {
	dir := t.TempDir()
	c := openTrialCache(t, dir, 2000, 64)
	execKey := admissionKey(31)
	if release, admitted := c.reserveOptionalExecutable(execKey, 700, nil); admitted {
		release(false, 0)
		t.Fatal("first-seen executable admitted")
	}
	release, admitted := c.reserveOptionalExecutable(execKey, 700, nil)
	if !admitted {
		t.Fatal("second-sight executable rejected")
	}
	wKey := admissionKey(32)
	mustRejectWrite(t, c, wKey, 1000)
	mustRejectWrite(t, c, wKey, 1000)
	release(true, 700)

	mustReserveWrite(t, c, wKey, 750)(false, 0)
	mustRejectWrite(t, c, wKey, 951)
	mustRejectWrite(t, c, wKey, 951)
}

func TestOptionalScanAtAdmission(t *testing.T) {
	const limit = 4096
	dir := t.TempDir()
	c, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	scans := 0
	measure := measuredUniqueFiles(dir)
	if !c.configureOptionalBudgetTrial(limit, 8, func(visit func(string, int64)) error {
		scans++
		return measure(visit)
	}) {
		t.Fatal("could not configure budget")
	}
	if _, _, err := c.PutOptional(admissionKey(1), noVerifyReadSeeker{bytes.NewReader([]byte("archive"))}); err != nil {
		t.Fatal(err)
	}
	if scans != 1 {
		t.Errorf("scans after successful write = %d, want 1", scans)
	}

	// Another writer consumes the remaining budget between admissions.
	if _, _, err := c.Put(admissionKey(2), bytes.NewReader(make([]byte, limit))); err != nil {
		t.Fatal(err)
	}
	mustRejectWrite(t, c, admissionKey(3), 1)
	if scans != 2 {
		t.Errorf("scans after next admission = %d, want 2", scans)
	}
}

func BenchmarkOptionalArchiveAdmission(b *testing.B) {
	c, err := Open(b.TempDir())
	if err != nil {
		b.Fatal(err)
	}
	defer c.Close()
	if !c.configureOptionalBudgetTrial(1<<20, 8, nil) {
		b.Fatal("could not configure budget")
	}
	// Keep the shard population constant and force a fresh index charge.
	key := admissionKey(1)
	index := c.fileName(key, "a")
	data := noVerifyReadSeeker{bytes.NewReader([]byte("archive"))}
	b.ReportAllocs()
	for b.Loop() {
		if _, _, err := c.PutOptional(key, data); err != nil {
			b.Fatal(err)
		}
		if err := os.Remove(index); err != nil {
			b.Fatal(err)
		}
	}
}

func TestPutOptionalBudgetAcrossHandles(t *testing.T) {
	dir := t.TempDir()
	const limit = int64(600 << 10)
	h1 := openTrialCache(t, dir, limit, 1024)
	h2 := openTrialCache(t, dir, limit, 1024)
	h3 := openTrialCache(t, dir, limit, 1024)

	putTwice := func(c *DiskCache, id ActionID, data []byte) {
		t.Helper()
		if _, _, err := c.PutOptional(id, bytes.NewReader(data)); !errors.Is(err, ErrSkipped) {
			t.Fatalf("first PutOptional err=%v, want ErrSkipped", err)
		}
		if _, _, err := c.PutOptional(id, bytes.NewReader(data)); err != nil {
			t.Fatalf("second PutOptional err=%v", err)
		}
		got, _, err := GetBytes(c, id)
		if err != nil || !bytes.Equal(got, data) {
			t.Fatalf("GetBytes err=%v equal=%v", err, bytes.Equal(got, data))
		}
	}

	id1, id2, id3 := admissionKey(41), admissionKey(42), admissionKey(43)
	data1 := admissionData(256<<10, 1)
	data2 := admissionData(256<<10, 2)
	data3 := admissionData(256<<10, 3)
	putTwice(h1, id1, data1)
	putTwice(h2, id2, data2)

	reader := bytes.NewReader(data3)
	for attempt := 0; attempt < 2; attempt++ {
		reader.Seek(0, io.SeekStart)
		if _, _, err := h3.PutOptional(id3, reader); !errors.Is(err, ErrSkipped) {
			t.Fatalf("over-budget PutOptional err=%v, want ErrSkipped", err)
		}
	}
	if _, err := h3.Get(id3); err == nil {
		t.Fatal("over-budget PutOptional left an index entry")
	}
	if _, err := os.Stat(h3.fileName(id3, "a")); !os.IsNotExist(err) {
		t.Fatalf("action file stat err=%v, want not exist", err)
	}
	reader.Seek(0, io.SeekStart)
	rest, err := io.ReadAll(reader)
	if err != nil || !bytes.Equal(rest, data3) {
		t.Fatalf("working file after skip: err=%v equal=%v", err, bytes.Equal(rest, data3))
	}

	smallID := admissionKey(44)
	small := admissionData(1024, 4)
	if _, _, err := h2.PutOptional(smallID, bytes.NewReader(small)); err != nil {
		t.Fatalf("small PutOptional err=%v", err)
	}
	if got, _, err := GetBytes(h2, smallID); err != nil || !bytes.Equal(got, small) {
		t.Fatalf("small GetBytes err=%v equal=%v", err, bytes.Equal(got, small))
	}

	pendingID := admissionKey(45)
	mustRejectWrite(t, h1, pendingID, 80000)
	release := mustReserveWrite(t, h1, pendingID, 80000)
	otherID := admissionKey(46)
	mustRejectWrite(t, h2, otherID, 80000)
	mustRejectWrite(t, h2, otherID, 80000)
	release(false, 0)
	mustReserveWrite(t, h2, otherID, 80000)(false, 0)
}

func TestPutOptionalFailureReleasesReservation(t *testing.T) {
	dir := t.TempDir()
	c := openTrialCache(t, dir, 1<<20, 64)
	id := admissionKey(51)
	data := admissionData(256<<10, 5)
	if _, _, err := c.PutOptional(id, bytes.NewReader(data)); !errors.Is(err, ErrSkipped) {
		t.Fatalf("first PutOptional err=%v, want ErrSkipped", err)
	}
	failing := &failAfterReader{data: data, failAt: 1024}
	if _, _, err := c.PutOptional(id, failing); err == nil || errors.Is(err, ErrSkipped) {
		t.Fatalf("failing PutOptional err=%v", err)
	}
	if _, err := os.Stat(c.fileName(id, "a")); !os.IsNotExist(err) {
		t.Fatalf("failed PutOptional left index: stat err=%v", err)
	}
	probe := admissionKey(52)
	mustRejectWrite(t, c, probe, 900<<10)
	mustReserveWrite(t, c, probe, 900<<10)(false, 0)

	if _, _, err := c.PutOptional(id, bytes.NewReader(data)); err != nil {
		t.Fatalf("retry PutOptional err=%v", err)
	}
	if got, _, err := GetBytes(c, id); err != nil || !bytes.Equal(got, data) {
		t.Fatalf("retry GetBytes err=%v equal=%v", err, bytes.Equal(got, data))
	}
}

type gatedCopyReader struct {
	data    *bytes.Reader
	starts  int
	allow   int64
	blocked chan struct{}
	resume  chan error
}

func (r *gatedCopyReader) Seek(offset int64, whence int) (int64, error) {
	if offset == 0 && whence == io.SeekStart {
		r.starts++
	}
	return r.data.Seek(offset, whence)
}

func (r *gatedCopyReader) Read(p []byte) (int, error) {
	if r.starts == 2 && r.blocked != nil {
		if pos := r.data.Size() - int64(r.data.Len()); pos < r.allow {
			return r.data.Read(p[:min(int64(len(p)), r.allow-pos)])
		}
		close(r.blocked)
		r.blocked = nil
		if err := <-r.resume; err != nil {
			return 0, err
		}
	}
	return r.data.Read(p)
}

func requireDistinctOutputStripes(t *testing.T, a, b []byte) {
	t.Helper()
	if optionalOutputStripe(sha256.Sum256(a)) == optionalOutputStripe(sha256.Sum256(b)) {
		t.Fatal("fixture outputs share an output lock stripe; choose other payload seeds")
	}
}

func requireOptionalHeadroom(t *testing.T, c *DiskCache, probe ActionID, headroom int64) {
	t.Helper()
	mustRejectWrite(t, c, probe, headroom+1)
	mustRejectWrite(t, c, probe, headroom+1)
	mustReserveWrite(t, c, probe, headroom)(false, 0)
}

func pendingOptionalMarkers(t *testing.T, dir string) int {
	t.Helper()
	entries, err := os.ReadDir(filepath.Join(dir, optionalPendingDirName))
	if err != nil && !os.IsNotExist(err) {
		t.Fatal(err)
	}
	return len(entries)
}

type gatedOptionalPut struct {
	resume   chan error
	done     chan error
	finished bool
}

func putOptionalAsync(c *DiskCache, id ActionID, r io.ReadSeeker) chan error {
	done := make(chan error, 1)
	go func() {
		_, _, err := c.PutOptional(id, r)
		done <- err
	}()
	return done
}

func startGatedOptionalPut(t *testing.T, c *DiskCache, id ActionID, data []byte) *gatedOptionalPut {
	t.Helper()
	return startPartialOptionalPut(t, c, id, data, 0)
}

func startPartialOptionalPut(t *testing.T, c *DiskCache, id ActionID, data []byte, stored int64) *gatedOptionalPut {
	t.Helper()
	g := &gatedOptionalPut{resume: make(chan error, 1)}
	reader := &gatedCopyReader{data: bytes.NewReader(data), allow: stored, blocked: make(chan struct{}), resume: g.resume}
	blocked := reader.blocked
	g.done = putOptionalAsync(c, id, reader)
	t.Cleanup(func() {
		if !g.finished {
			g.finish(nil)
		}
	})
	select {
	case <-blocked:
	case err := <-g.done:
		g.finished = true
		t.Fatalf("PutOptional returned before copying: %v", err)
	}
	return g
}

func (g *gatedOptionalPut) finish(err error) error {
	g.finished = true
	g.resume <- err
	return <-g.done
}

type blockedOptionalPut struct {
	*gatedOptionalPut
	cache     *DiskCache
	dir       string
	id        ActionID
	data      []byte
	probe     ActionID
	probeSize int64
}

func startBlockedOptionalPut(t *testing.T) *blockedOptionalPut {
	t.Helper()
	dir := t.TempDir()
	const limit = int64(1 << 20)
	p := &blockedOptionalPut{
		cache:     openTrialCache(t, dir, limit, 64),
		dir:       dir,
		id:        admissionKey(121),
		data:      admissionData(64<<10, 8),
		probe:     admissionKey(123),
		probeSize: limit - 32<<10,
	}
	if _, _, err := p.cache.PutOptional(p.id, bytes.NewReader(p.data)); !errors.Is(err, ErrSkipped) {
		t.Fatalf("first-seen PutOptional err=%v, want ErrSkipped", err)
	}
	p.gatedOptionalPut = startGatedOptionalPut(t, p.cache, p.id, p.data)
	return p
}

func (p *blockedOptionalPut) requireIndependentOutputCompletes(t *testing.T) {
	t.Helper()
	fastID, fastData := admissionKey(122), admissionData(1<<10, 9)
	requireDistinctOutputStripes(t, p.data, fastData)
	if _, _, err := p.cache.PutOptional(fastID, bytes.NewReader(fastData)); err != nil {
		t.Fatalf("PutOptional during blocked copy err=%v", err)
	}
	select {
	case err := <-p.done:
		p.finished = true
		t.Fatalf("blocked copy finished before the independent output: %v", err)
	default:
	}
	if got, _, err := GetBytes(p.cache, fastID); err != nil || !bytes.Equal(got, fastData) {
		t.Fatalf("independent GetBytes err=%v equal=%v", err, bytes.Equal(got, fastData))
	}
	if n := pendingOptionalMarkers(t, p.dir); n != 1 {
		t.Fatalf("pending markers during blocked copy = %d, want 1", n)
	}
	mustRejectWrite(t, p.cache, p.probe, p.probeSize)
	mustRejectWrite(t, p.cache, p.probe, p.probeSize)
}

func TestPutOptionalCopiesOutsideAdmissionLock(t *testing.T) {
	p := startBlockedOptionalPut(t)
	p.requireIndependentOutputCompletes(t)
	if err := p.finish(nil); err != nil {
		t.Fatalf("blocked PutOptional err=%v", err)
	}
	if n := pendingOptionalMarkers(t, p.dir); n != 0 {
		t.Fatalf("pending markers after commit = %d, want 0", n)
	}
	if got, _, err := GetBytes(p.cache, p.id); err != nil || !bytes.Equal(got, p.data) {
		t.Fatalf("blocked GetBytes err=%v equal=%v", err, bytes.Equal(got, p.data))
	}
	mustRejectWrite(t, p.cache, p.probe, p.probeSize)
}

func TestPutOptionalBlockedCopyFailureReleasesCharge(t *testing.T) {
	p := startBlockedOptionalPut(t)
	p.requireIndependentOutputCompletes(t)
	if err := p.finish(errAdmissionRead); !errors.Is(err, errAdmissionRead) {
		t.Fatalf("failed copy err=%v, want %v", err, errAdmissionRead)
	}
	if n := pendingOptionalMarkers(t, p.dir); n != 0 {
		t.Fatalf("pending markers after failure = %d, want 0", n)
	}
	if _, err := p.cache.Get(p.id); err == nil {
		t.Fatal("failed copy left an index entry")
	}
	mustReserveWrite(t, p.cache, p.probe, p.probeSize)(false, 0)
}

func TestPutOptionalSameKeyDistinctPayloads(t *testing.T) {
	for _, firstErr := range []error{nil, errAdmissionRead} {
		t.Run(fmt.Sprintf("first err %v", firstErr), func(t *testing.T) {
			const size = 64 << 10
			dir := t.TempDir()
			c := openTrialCache(t, dir, 3*size/2, 64)
			id := admissionKey(131)
			first, second := admissionData(size, 11), admissionData(size, 12)
			requireDistinctOutputStripes(t, first, second)
			if _, _, err := c.PutOptional(id, bytes.NewReader(first)); !errors.Is(err, ErrSkipped) {
				t.Fatalf("first-seen PutOptional err=%v, want ErrSkipped", err)
			}
			g := startGatedOptionalPut(t, c, id, first)
			if _, _, err := c.PutOptional(id, bytes.NewReader(second)); !errors.Is(err, ErrSkipped) {
				t.Fatalf("distinct payload beside an in-flight reservation err=%v, want ErrSkipped", err)
			}
			if n := pendingOptionalMarkers(t, dir); n != 1 {
				t.Fatalf("pending markers during blocked copy = %d, want 1", n)
			}
			if err := g.finish(firstErr); !errors.Is(err, firstErr) {
				t.Fatalf("first PutOptional err=%v, want %v", err, firstErr)
			}
			if n := pendingOptionalMarkers(t, dir); n != 0 {
				t.Fatalf("pending markers after first writer = %d, want 0", n)
			}
			want := first
			_, _, err := c.PutOptional(id, bytes.NewReader(second))
			switch {
			case firstErr == nil && !errors.Is(err, ErrSkipped):
				t.Fatalf("second payload after first commit err=%v, want ErrSkipped", err)
			case firstErr != nil && err != nil:
				t.Fatalf("second payload after first failure err=%v", err)
			case firstErr != nil:
				want = second
			}
			if got, _, err := GetBytes(c, id); err != nil || !bytes.Equal(got, want) {
				t.Fatalf("surviving GetBytes err=%v equal=%v", err, bytes.Equal(got, want))
			}
			if n := pendingOptionalMarkers(t, dir); n != 0 {
				t.Fatalf("pending markers after second writer = %d, want 0", n)
			}
		})
	}
}

func TestPutOptionalSameOutputConcurrentWriters(t *testing.T) {
	tests := []struct {
		name          string
		sameKey       bool
		firstErr      error
		secondCopyErr error
	}{
		{name: "same key both commit", sameKey: true},
		{name: "same key first fails", sameKey: true, firstErr: errAdmissionRead},
		{name: "duplicate action first fails", firstErr: errAdmissionRead},
		{name: "duplicate action second copy fails", secondCopyErr: errAdmissionRead},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			const limit = int64(1 << 20)
			dir := t.TempDir()
			c := openTrialCache(t, dir, limit, 64)
			data := admissionData(64<<10, 13)
			firstID, secondID := admissionKey(141), admissionKey(141)
			seen := []ActionID{firstID}
			if !tt.sameKey {
				secondID = admissionKey(142)
				seen = append(seen, secondID)
			}
			for _, id := range seen {
				if _, _, err := c.PutOptional(id, bytes.NewReader(data)); !errors.Is(err, ErrSkipped) {
					t.Fatalf("first-seen PutOptional err=%v, want ErrSkipped", err)
				}
			}
			first := startGatedOptionalPut(t, c, firstID, data)
			copyResult := make(chan error, 1)
			copyResult <- tt.secondCopyErr
			second := putOptionalAsync(c, secondID, &gatedCopyReader{data: bytes.NewReader(data), blocked: make(chan struct{}), resume: copyResult})
			if err := first.finish(tt.firstErr); !errors.Is(err, tt.firstErr) {
				t.Fatalf("first PutOptional err=%v, want %v", err, tt.firstErr)
			}
			if err := <-second; err != nil {
				t.Fatalf("second PutOptional err=%v", err)
			}
			if got, _, err := GetBytes(c, secondID); err != nil || !bytes.Equal(got, data) {
				t.Fatalf("second GetBytes err=%v equal=%v", err, bytes.Equal(got, data))
			}
			_, _, err := GetBytes(c, firstID)
			if indexed := tt.firstErr == nil || tt.sameKey; indexed != (err == nil) {
				t.Fatalf("first GetBytes err=%v, want indexed=%v", err, indexed)
			}
			if n := pendingOptionalMarkers(t, dir); n != 0 {
				t.Fatalf("pending markers after both writers = %d, want 0", n)
			}
			probe, probeSize := admissionKey(143), limit-96<<10
			mustRejectWrite(t, c, probe, probeSize)
			mustReserveWrite(t, c, probe, probeSize)(false, 0)
		})
	}
}

func TestPutOptionalPartialCopyChargesOnlyMissingBytes(t *testing.T) {
	const (
		limit      = int64(1 << 20)
		holderSize = 600 << 10
		stored     = 512 << 10
		writerSize = 300 << 10
	)
	for _, holderErr := range []error{nil, errAdmissionRead} {
		t.Run(fmt.Sprintf("holder err %v", holderErr), func(t *testing.T) {
			dir := t.TempDir()
			c := openTrialCache(t, dir, limit, 64)
			holderID, writerID, probe := admissionKey(161), admissionKey(162), admissionKey(163)
			holderData, writerData := admissionData(holderSize, 21), admissionData(writerSize, 22)
			requireDistinctOutputStripes(t, holderData, writerData)
			for _, put := range []struct {
				id   ActionID
				data []byte
			}{{holderID, holderData}, {writerID, writerData}} {
				if _, _, err := c.PutOptional(put.id, bytes.NewReader(put.data)); !errors.Is(err, ErrSkipped) {
					t.Fatalf("first-seen PutOptional err=%v, want ErrSkipped", err)
				}
			}
			holder := startPartialOptionalPut(t, c, holderID, holderData, stored)
			holderFile := c.fileName(sha256.Sum256(holderData), "d")
			if info, err := os.Stat(holderFile); err != nil || info.Size() != stored {
				t.Fatalf("partial output stat = %v, %v; want %d bytes", info, err, stored)
			}
			if _, _, err := c.PutOptional(writerID, bytes.NewReader(writerData)); err != nil {
				t.Fatalf("independent PutOptional beside a partial copy err=%v", err)
			}
			if got, _, err := GetBytes(c, writerID); err != nil || !bytes.Equal(got, writerData) {
				t.Fatalf("independent GetBytes err=%v equal=%v", err, bytes.Equal(got, writerData))
			}
			select {
			case err := <-holder.done:
				holder.finished = true
				t.Fatalf("partial copy finished before the independent output: %v", err)
			default:
			}
			retained := int64(holderSize + writerSize + 2*entrySize)
			requireOptionalHeadroom(t, c, probe, limit-retained-entrySize)

			if err := holder.finish(holderErr); !errors.Is(err, holderErr) {
				t.Fatalf("partial PutOptional err=%v, want %v", err, holderErr)
			}
			if n := pendingOptionalMarkers(t, dir); n != 0 {
				t.Fatalf("pending markers after holder = %d, want 0", n)
			}
			if holderErr == nil {
				if got, _, err := GetBytes(c, holderID); err != nil || !bytes.Equal(got, holderData) {
					t.Fatalf("holder GetBytes err=%v equal=%v", err, bytes.Equal(got, holderData))
				}
			} else {
				if _, err := c.Get(holderID); err == nil {
					t.Fatal("failed partial copy left an index entry")
				}
				retained = writerSize + entrySize
			}
			requireOptionalHeadroom(t, c, probe, limit-retained-entrySize)
		})
	}
}

type contendingCopyReader struct {
	data   *bytes.Reader
	hashed bool
}

func (r *contendingCopyReader) Seek(offset int64, whence int) (int64, error) {
	return r.data.Seek(offset, whence)
}

func (r *contendingCopyReader) Read(p []byte) (int, error) {
	n, err := r.data.Read(p)
	if errors.Is(err, io.EOF) && !r.hashed {
		r.hashed = true
		if _, e := os.Stdout.WriteString("H"); e != nil {
			return n, e
		}
	}
	return n, err
}

func TestPutOptionalSameOutputAcrossProcesses(t *testing.T) {
	const limit = int64(1 << 20)
	holderID, writerID := admissionKey(151), admissionKey(152)
	data := admissionData(16<<10, 17)
	if dir := os.Getenv("LOGOS_OPTIONAL_OUTPUT_DIR"); dir != "" {
		c, err := Open(dir)
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
		if !c.configureOptionalBudgetTrial(limit, 64, measuredUniqueFiles(dir)) {
			t.Fatal("trial not configured")
		}
		r := &contendingCopyReader{data: bytes.NewReader(data)}
		if _, _, err := c.PutOptional(writerID, r); err != nil {
			t.Fatalf("contending PutOptional: %v", err)
		}
		if _, err := os.Stdout.WriteString("P"); err != nil {
			t.Fatal(err)
		}
		return
	}
	dir := t.TempDir()
	c := openTrialCache(t, dir, limit, 64)
	holder := startGatedOptionalPut(t, c, holderID, data)
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	child := exec.CommandContext(ctx, testenv.Executable(t), "-test.run=^TestPutOptionalSameOutputAcrossProcesses$")
	child.Env = append(os.Environ(), "LOGOS_OPTIONAL_OUTPUT_DIR="+dir)
	child.Stderr = os.Stderr
	stdout, err := child.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := child.Start(); err != nil {
		t.Fatal(err)
	}
	hashDone, published := make(chan struct{}), make(chan struct{})
	done := make(chan error, 1)
	go func() {
		defer close(done)
		var signal [1]byte
		for _, event := range []struct {
			tag byte
			ch  chan struct{}
		}{{'H', hashDone}, {'P', published}} {
			if _, err := io.ReadFull(stdout, signal[:]); err != nil || signal[0] != event.tag {
				io.Copy(os.Stderr, stdout)
				done <- fmt.Errorf("waiting for %c: got %q (%v), child: %v", event.tag, signal, err, child.Wait())
				return
			}
			close(event.ch)
		}
		io.Copy(io.Discard, stdout)
		done <- child.Wait()
	}()
	defer func() {
		cancel()
		<-done
	}()
	select {
	case <-hashDone:
	case err := <-done:
		t.Fatalf("child before hash: %v", err)
	}
	select {
	case <-published:
	case <-time.After(time.Second):
	}
	if err := holder.finish(errAdmissionRead); !errors.Is(err, errAdmissionRead) {
		t.Fatalf("holder PutOptional err=%v, want %v", err, errAdmissionRead)
	}
	if err := <-done; err != nil {
		t.Fatalf("contending process: %v", err)
	}
	if got, _, err := GetBytes(c, writerID); err != nil || !bytes.Equal(got, data) {
		t.Fatalf("contending GetBytes err=%v equal=%v", err, bytes.Equal(got, data))
	}
	if _, err := c.Get(holderID); err == nil {
		t.Fatal("failed holder left an index entry")
	}
	if n := pendingOptionalMarkers(t, dir); n != 0 {
		t.Fatalf("pending markers after both writers = %d, want 0", n)
	}
}

func TestPutExecutableMandatoryIgnoresBudget(t *testing.T) {
	dir := t.TempDir()
	c := openTrialCache(t, dir, 1024, 64)
	id := admissionKey(61)
	data := admissionData(128<<10, 6)
	out, size, err := c.PutExecutable(id, "prog", bytes.NewReader(data))
	if err != nil {
		t.Fatalf("first PutExecutable err=%v", err)
	}
	if size != int64(len(data)) {
		t.Fatalf("PutExecutable size=%d", size)
	}
	got, err := os.ReadFile(c.OutputFile(out))
	if err != nil || !bytes.Equal(got, data) {
		t.Fatalf("executable contents err=%v equal=%v", err, bytes.Equal(got, data))
	}
	if _, _, err := c.PutExecutable(admissionKey(62), "prog", bytes.NewReader(data)); err != nil {
		t.Fatalf("second PutExecutable err=%v", err)
	}
	if _, _, err := c.PutOptional(admissionKey(63), bytes.NewReader(data)); !errors.Is(err, ErrSkipped) {
		t.Fatalf("PutOptional err=%v, want ErrSkipped", err)
	}
}

func TestMandatoryPutIgnoresBudget(t *testing.T) {
	dir := t.TempDir()
	c := openTrialCache(t, dir, 1024, 64)
	id := admissionKey(71)
	data := admissionData(64<<10, 7)
	if _, _, err := c.Put(id, bytes.NewReader(data)); err != nil {
		t.Fatalf("mandatory Put err=%v", err)
	}
	if got, _, err := GetBytes(c, id); err != nil || !bytes.Equal(got, data) {
		t.Fatalf("mandatory GetBytes err=%v equal=%v", err, bytes.Equal(got, data))
	}
	if _, _, err := c.PutOptional(admissionKey(72), bytes.NewReader(data)); !errors.Is(err, ErrSkipped) {
		t.Fatalf("PutOptional over tiny budget err=%v, want ErrSkipped", err)
	}
}

func TestReserveOptionalJoinsSharedBudgetAfterOpen(t *testing.T) {
	dir := t.TempDir()
	h1, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { h1.Close() })
	h2, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { h2.Close() })
	if !h1.configureOptionalBudgetTrial(2000, 64, measuredUniqueFiles(dir)) {
		t.Fatal("configureOptionalBudgetTrial(2000) = false")
	}

	held := admissionKey(81)
	mustRejectWrite(t, h1, held, 900)
	release := mustReserveWrite(t, h1, held, 900)

	other := admissionKey(82)
	mustRejectWrite(t, h2, other, 900)
	mustRejectWrite(t, h2, other, 900)

	release(false, 0)
	mustReserveWrite(t, h2, other, 900)(false, 0)
}

func TestReserveOptionalIdenticalKeySingleCharge(t *testing.T) {
	t.Run("both commit", func(t *testing.T) {
		dir := t.TempDir()
		c := openTrialCache(t, dir, 2000, 64)
		key := admissionKey(101)
		mustRejectWrite(t, c, key, 900)
		r1 := mustReserveWrite(t, c, key, 900)
		r2 := mustReserveWrite(t, c, key, 900)
		r1(true, 900)
		r2(true, 900)
		probe := admissionKey(102)
		mustRejectWrite(t, c, probe, 750)
		mustReserveWrite(t, c, probe, 750)(false, 0)
	})
	t.Run("first duplicate fails", func(t *testing.T) {
		dir := t.TempDir()
		c := openTrialCache(t, dir, 2000, 64)
		key := admissionKey(103)
		mustRejectWrite(t, c, key, 900)
		r1 := mustReserveWrite(t, c, key, 900)
		r2 := mustReserveWrite(t, c, key, 900)
		r1(false, 0)
		r2(true, 900)
		probe := admissionKey(104)
		mustRejectWrite(t, c, probe, 750)
		mustReserveWrite(t, c, probe, 750)(false, 0)
	})
}

func TestOptionalAllocatedFootprintUsesBlocks(t *testing.T) {
	dir := t.TempDir()
	c, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	if !c.configureOptionalBudgetTrial(1<<20, 64, nil) {
		t.Fatal("configureOptionalBudgetTrial = false")
	}
	key := admissionKey(118)
	if _, _, err := c.Put(key, bytes.NewReader([]byte{1})); err != nil {
		t.Fatal(err)
	}
	var measured fileMeasurement
	var totalAllocated int64
	if err := listManagedFiles(dir, func(f managedFile) {
		totalAllocated += f.size.allocated
		if !f.action {
			measured = f.size
		}
	}); err != nil {
		t.Fatal(err)
	}
	if measured.estimated {
		t.Skip("filesystem does not report allocated blocks")
	}
	_, _, allocated, _, _, _, err := c.budget.Load().usageLocked(ActionID{}, unknownOutputTag)
	if err != nil {
		t.Fatal(err)
	}
	if allocated != totalAllocated || allocated == measured.logical {
		t.Fatalf("allocated usage = %d, want managed total %d above logical %d", allocated, totalAllocated, measured.logical)
	}
}

func TestOptionalLargeWriteHistorySurvivesProcessMemory(t *testing.T) {
	dir := t.TempDir()
	c := openTrialCache(t, dir, 2000, 64)
	key := admissionKey(117)
	mustRejectWrite(t, c, key, 900)
	b := c.budget.Load()
	b.mu.Lock()
	clear(b.seen)
	for i := range b.ring {
		b.ring[i] = ActionID{}
	}
	b.ringHead = 0
	b.mu.Unlock()
	mustReserveWrite(t, c, key, 900)(false, 0)
}

func TestOptionalBudgetDuplicateReleaseOrder(t *testing.T) {
	c := openTrialCache(t, t.TempDir(), 1000, 64)
	key, probe := admissionKey(110), admissionKey(111)
	first := mustReserveWrite(t, c, key, 31)
	second := mustReserveWrite(t, c, key, 31)
	first(false, 0)
	mustRejectWrite(t, c, probe, 700)
	mustRejectWrite(t, c, probe, 700)
	second(false, 0)
	mustReserveWrite(t, c, probe, 700)(false, 0)
}

func TestOptionalBudgetCommittedCharges(t *testing.T) {
	const limit = 3*entrySize + 30
	if dir := os.Getenv("LOGOS_OPTIONAL_CHARGE_DIR"); dir != "" {
		c, err := Open(dir)
		if err != nil {
			t.Fatal(err)
		}
		if !c.configureOptionalBudgetTrial(limit, 64, nil) {
			t.Fatal("trial not configured")
		}
		if os.Getenv("LOGOS_OPTIONAL_CHARGE_FULL") == "1" {
			if _, _, err := c.PutOptional(admissionKey(116), bytes.NewReader([]byte{1})); !errors.Is(err, ErrSkipped) {
				t.Fatalf("fresh writer exceeded committed budget: %v", err)
			}
			return
		}
		if _, _, err := c.PutOptional(admissionKey(112), bytes.NewReader(admissionData(10, 1))); err != nil {
			t.Fatal(err)
		}
		return
	}
	for _, mode := range []string{"sequential", "concurrent"} {
		t.Run(mode, func(t *testing.T) {
			dir := t.TempDir()
			c := openTrialCache(t, dir, limit, 64)
			exe := testenv.Executable(t)
			child := exec.CommandContext(t.Context(), exe, "-test.run=^TestOptionalBudgetCommittedCharges$")
			child.Env = append(os.Environ(), "LOGOS_OPTIONAL_CHARGE_DIR="+dir)
			child.Stdout, child.Stderr = os.Stdout, os.Stderr
			if err := child.Start(); err != nil {
				t.Fatal(err)
			}
			done := make(chan error, 1)
			go func() { done <- child.Wait() }()
			if mode == "sequential" {
				if err := <-done; err != nil {
					t.Fatal(err)
				}
			}
			put := func(seed byte, data []byte) {
				t.Helper()
				key := admissionKey(seed)
				if _, _, err := c.PutOptional(key, bytes.NewReader(data)); err != nil {
					t.Fatalf("action %d: %v", seed, err)
				}
				if got, _, err := GetBytes(c, key); err != nil || !bytes.Equal(got, data) {
					t.Fatalf("action %d: got %x, err %v", seed, got, err)
				}
			}
			data := admissionData(10, 1)
			put(113, data)
			if mode == "concurrent" {
				if err := <-done; err != nil {
					t.Fatal(err)
				}
			}
			put(112, data)
			put(113, data)
			put(114, admissionData(10, 2))
			put(114, admissionData(10, 3))
			put(112, data)
			probe := exec.CommandContext(t.Context(), exe, "-test.run=^TestOptionalBudgetCommittedCharges$")
			probe.Env = append(child.Env, "LOGOS_OPTIONAL_CHARGE_FULL=1")
			if output, err := probe.CombinedOutput(); err != nil {
				t.Fatalf("fresh writer: %v: %s", err, output)
			}
			if used := measuredUniqueBytes(t, dir); used != limit {
				t.Fatalf("usage = %d, want %d", used, limit)
			}
			for _, id := range []byte{114, 115} {
				if _, _, err := c.PutOptional(admissionKey(id), bytes.NewReader(admissionData(1, 4))); !errors.Is(err, ErrSkipped) {
					t.Fatalf("over-budget action %d: %v", id, err)
				}
			}
			if _, err := c.Get(admissionKey(115)); err == nil {
				t.Fatal("skipped action has an index")
			}
		})
	}
}

func TestOptionalPendingReservationExpires(t *testing.T) {
	dir := t.TempDir()
	c := openTrialCache(t, dir, 1000, 64)
	pendingDir := filepath.Join(dir, optionalPendingDirName)
	if err := os.MkdirAll(pendingDir, 0o777); err != nil {
		t.Fatal(err)
	}
	stalePath := filepath.Join(pendingDir, optionalMarker{key: admissionKey(91), tag: unknownOutputTag, payload: 31, index: entrySize}.name("stale.1"))
	if err := os.WriteFile(stalePath, nil, 0o666); err != nil {
		t.Fatal(err)
	}
	old := time.Now().Add(-2 * optionalPendingTTL)
	if err := os.Chtimes(stalePath, old, old); err != nil {
		t.Fatal(err)
	}
	probe := admissionKey(92)
	mustRejectWrite(t, c, probe, 700)
	mustReserveWrite(t, c, probe, 700)(false, 0)
	if _, err := os.Stat(stalePath); !os.IsNotExist(err) {
		t.Fatalf("stale reservation stat err=%v, want not exist", err)
	}
}

func TestOptionalBudgetRegistryBounded(t *testing.T) {
	for range maxSharedOptionalBudgets + 4 {
		dir := t.TempDir()
		c, err := Open(dir)
		if err != nil {
			t.Fatal(err)
		}
		if !c.configureOptionalBudgetTrial(1000, 1, nil) {
			t.Fatal("configureOptionalBudgetTrial = false")
		}
	}
	optionalBudgetRegistryMu.Lock()
	n := len(optionalBudgetRegistry)
	optionalBudgetRegistryMu.Unlock()
	if n > maxSharedOptionalBudgets {
		t.Fatalf("registry size = %d, want at most %d", n, maxSharedOptionalBudgets)
	}
}

func runOptionalPendingHelper() {
	dir := os.Getenv("LOGOS_OPTIONAL_PENDING_DIR")
	signalDir := os.Getenv("LOGOS_OPTIONAL_PENDING_SIGNAL")
	if dir == "" || signalDir == "" {
		os.Exit(2)
	}
	c, err := Open(dir)
	if err != nil {
		os.Exit(2)
	}
	if !c.configureOptionalBudgetTrial(1000, 64, measuredUniqueFiles(dir)) {
		os.Exit(2)
	}
	release, admitted := c.reserveOptionalWrite(admissionKey(81), 31)
	if !admitted {
		os.Exit(3)
	}
	if err := os.WriteFile(filepath.Join(signalDir, "ready"), nil, 0o666); err != nil {
		os.Exit(2)
	}
	goPath := filepath.Join(signalDir, "go")
	deadline := time.Now().Add(60 * time.Second)
	for {
		if _, err := os.Stat(goPath); err == nil {
			break
		}
		if time.Now().After(deadline) {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	release(false, 0)
	c.Close()
}

func TestOptionalPendingSharedAcrossProcesses(t *testing.T) {
	if os.Getenv("LOGOS_OPTIONAL_PENDING_HELPER") == "1" {
		runOptionalPendingHelper()
		os.Exit(0)
	}
	dir := t.TempDir()
	signalDir := t.TempDir()
	c := openTrialCache(t, dir, 1000, 64)
	exe := testenv.Executable(t)
	cmd := exec.Command(exe, "-test.run", "^TestOptionalPendingSharedAcrossProcesses$", "-test.v")
	cmd.Env = append(os.Environ(),
		"LOGOS_OPTIONAL_PENDING_HELPER=1",
		"LOGOS_OPTIONAL_PENDING_DIR="+dir,
		"LOGOS_OPTIONAL_PENDING_SIGNAL="+signalDir,
	)
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	defer cmd.Process.Kill()
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	ready := filepath.Join(signalDir, "ready")
	deadline := time.Now().Add(30 * time.Second)
	for {
		if _, err := os.Stat(ready); err == nil {
			break
		}
		select {
		case err := <-done:
			t.Fatalf("pending helper exited early: %v", err)
		default:
		}
		if time.Now().After(deadline) {
			t.Fatal("pending helper not ready")
		}
		time.Sleep(10 * time.Millisecond)
	}
	markers, err := os.ReadDir(filepath.Join(dir, optionalPendingDirName))
	if err != nil || len(markers) != 1 {
		t.Fatalf("live reservation markers = %v, err = %v", markers, err)
	}
	old := time.Now().Add(-2 * optionalPendingTTL)
	if err := os.Chtimes(filepath.Join(dir, optionalPendingDirName, markers[0].Name()), old, old); err != nil {
		t.Fatal(err)
	}
	probe := admissionKey(82)
	mustRejectWrite(t, c, probe, 700)
	mustRejectWrite(t, c, probe, 700)
	shared, admitted := c.reserveOptionalWrite(admissionKey(81), 700)
	if !admitted {
		t.Fatal("same-key reserve across processes rejected, want shared")
	}
	shared(false, 0)
	if err := os.WriteFile(filepath.Join(signalDir, "go"), nil, 0o666); err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("pending helper: %v", err)
		}
	case <-time.After(30 * time.Second):
		t.Fatal("pending helper did not exit")
	}
	mustReserveWrite(t, c, probe, 700)(false, 0)
}

func TestRecordOptionalSightingBoundedHistory(t *testing.T) {
	dir := t.TempDir()
	c := openTrialCache(t, dir, 1<<20, 2)
	keys := []ActionID{admissionKey(201), admissionKey(202), admissionKey(203)}
	now := time.Now()
	for i, key := range keys {
		c.recordExecutableSighting(key, 100000)
		matches, err := filepath.Glob(filepath.Join(dir, optionalPendingDirName, fmt.Sprintf("%x-*", key)))
		if err != nil || len(matches) != 1 {
			t.Fatalf("sighting %d files = %v, err = %v, want 1", i, matches, err)
		}
		when := now.Add(time.Duration(i) * time.Minute)
		if err := os.Chtimes(matches[0], when, when); err != nil {
			t.Fatal(err)
		}
	}
	if matches, err := filepath.Glob(filepath.Join(dir, optionalPendingDirName, "*")); err != nil || len(matches) != 2 {
		t.Fatalf("sighting files after bound = %v, err = %v, want 2", matches, err)
	}
	if matches, err := filepath.Glob(filepath.Join(dir, optionalPendingDirName, fmt.Sprintf("%x-*", keys[0]))); err != nil || len(matches) != 0 {
		t.Fatalf("oldest sighting files = %v, err = %v, want none", matches, err)
	}
	release, admitted := c.reserveOptionalExecutable(keys[2], 100000, nil)
	if !admitted {
		t.Fatal("newest sighting did not admit reserve")
	}
	release(false, 0)
}
