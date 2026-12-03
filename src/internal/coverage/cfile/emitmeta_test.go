// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package cfile

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"internal/coverage"
	"internal/coverage/decodemeta"
	"internal/coverage/encodemeta"
	"internal/coverage/rtcov"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"unsafe"
)

var testMetaPayloads = [][]byte{
	[]byte("pkg0-meta-payload"),
	[]byte("pkg1-meta-payload-longer"),
}

func testMetaBlobs() []rtcov.CovMetaBlob {
	blobs := make([]rtcov.CovMetaBlob, len(testMetaPayloads))
	for i, b := range testMetaPayloads {
		blobs[i] = rtcov.CovMetaBlob{
			P:   unsafe.SliceData(b),
			Len: uint32(len(b)),
		}
	}
	return blobs
}

// writeTestMetaFile writes a complete meta-data file for metaHash using
// encodemeta.NewCoverageMetaFileWriter with non-empty package blobs and
// returns its path.
func writeTestMetaFile(t *testing.T, dir string, metaHash [16]byte) string {
	t.Helper()
	fn := fmt.Sprintf("%s.%x", coverage.MetaFilePref, metaHash)
	path := filepath.Join(dir, fn)
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	mfw := encodemeta.NewCoverageMetaFileWriter(path, f)
	if err := mfw.Write(metaHash, testMetaPayloads, coverage.CtrModeSet, coverage.CtrGranularityPerBlock); err != nil {
		f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestMetaFileReusable(t *testing.T) {
	var hash [16]byte
	copy(hash[:], "0123456789abcdef")
	dir := t.TempDir()

	if metaFileReusable(filepath.Join(dir, "covmeta.doesnotexist"), hash) {
		t.Error("metaFileReusable(missing) = true, want false")
	}

	garbage := filepath.Join(dir, "covmeta.garbage")
	if err := os.WriteFile(garbage, []byte("not a meta file"), 0666); err != nil {
		t.Fatal(err)
	}
	if metaFileReusable(garbage, hash) {
		t.Error("metaFileReusable(garbage) = true, want false")
	}

	path := writeTestMetaFile(t, dir, hash)
	if !metaFileReusable(path, hash) {
		t.Error("metaFileReusable(valid) = false, want true")
	}

	var other [16]byte
	copy(other[:], "fedcba9876543210")
	if metaFileReusable(path, other) {
		t.Error("metaFileReusable(wrong hash) = true, want false")
	}

	validData, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}

	writeVariant := func(name string, data []byte) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, data, 0666); err != nil {
			t.Fatal(err)
		}
		return p
	}

	// Wrong magic bytes.
	badMagic := bytes.Clone(validData)
	badMagic[0] ^= 0xff
	if metaFileReusable(writeVariant("covmeta.badmagic", badMagic), hash) {
		t.Error("metaFileReusable(wrong magic) = true, want false")
	}

	// Wrong file format version.
	var mh coverage.MetaFileHeader
	if err := binary.Read(bytes.NewReader(validData), binary.LittleEndian, &mh); err != nil {
		t.Fatal(err)
	}
	mh.Version = coverage.MetaFileVersion + 1
	var hdrBuf bytes.Buffer
	if err := binary.Write(&hdrBuf, binary.LittleEndian, &mh); err != nil {
		t.Fatal(err)
	}
	badVersion := append(hdrBuf.Bytes(), validData[hdrBuf.Len():]...)
	if metaFileReusable(writeVariant("covmeta.badversion", badVersion), hash) {
		t.Error("metaFileReusable(wrong version) = true, want false")
	}

	// Truncated header (smaller than MetaFileHeader).
	truncHeader := validData[:unsafe.Sizeof(coverage.MetaFileHeader{})/2]
	if metaFileReusable(writeVariant("covmeta.truncheader", truncHeader), hash) {
		t.Error("metaFileReusable(truncated header) = true, want false")
	}

	// Truncated payload (valid header, file shorter than TotalLength).
	truncPayload := validData[:len(validData)-1]
	if metaFileReusable(writeVariant("covmeta.truncpayload", truncPayload), hash) {
		t.Error("metaFileReusable(truncated payload) = true, want false")
	}

	// Trailing garbage (valid header, file longer than TotalLength).
	extended := append(bytes.Clone(validData), 0)
	if metaFileReusable(writeVariant("covmeta.extended", extended), hash) {
		t.Error("metaFileReusable(extended) = true, want false")
	}
}

func TestOpenMetaFileReusesCompleteFile(t *testing.T) {
	var hash [16]byte
	copy(hash[:], "0123456789abcdef")

	t.Run("complete", func(t *testing.T) {
		dir := t.TempDir()
		writeTestMetaFile(t, dir, hash)

		s := &emitState{outdir: dir}
		if err := s.openMetaFile(hash); err != nil {
			t.Fatal(err)
		}
		if s.mf != nil || s.mftmp != "" {
			t.Errorf("openMetaFile opened a new temp file for a reusable meta file (mftmp=%q)", s.mftmp)
			if s.mf != nil {
				s.mf.Close()
			}
		}
	})

	t.Run("partial", func(t *testing.T) {
		dir := t.TempDir()
		path := writeTestMetaFile(t, dir, hash)
		fi, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.Truncate(path, fi.Size()-1); err != nil {
			t.Fatal(err)
		}

		s := &emitState{outdir: dir, metalist: testMetaBlobs()}
		if err := s.openMetaFile(hash); err != nil {
			t.Fatal(err)
		}
		if s.mf == nil || s.mftmp == "" {
			t.Fatal("openMetaFile reused a truncated meta file")
		}
		if err := s.emitMetaDataFile(hash); err != nil {
			t.Fatalf("emitMetaDataFile failed replacing truncated file: %v", err)
		}
		if !metaFileReusable(path, hash) {
			t.Error("replaced meta file is not reusable")
		}
	})
}

func TestOpenMetaFileUniqueTempNames(t *testing.T) {
	var hash [16]byte
	copy(hash[:], "0123456789abcdef")
	dir := t.TempDir()

	// Concurrent callers emitting to the same directory must get distinct
	// temp files (issue #82911) whose names are ignored by pod collection.
	const workers = 16
	states := make([]*emitState, workers)
	errs := make([]error, workers)
	start := make(chan struct{})
	var wg sync.WaitGroup
	for i := range workers {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			<-start
			s := &emitState{outdir: dir}
			errs[i] = s.openMetaFile(hash)
			states[i] = s
		}(i)
	}
	close(start)
	wg.Wait()

	wantPref := "tmp." + coverage.MetaFilePref + "."
	seen := make(map[string]bool, workers)
	for i, s := range states {
		if s != nil && s.mf != nil {
			defer s.mf.Close()
		}
		if errs[i] != nil {
			t.Fatalf("worker %d: openMetaFile failed: %v", i, errs[i])
		}
		if s.mf == nil {
			t.Fatalf("worker %d: openMetaFile did not open a temp file", i)
		}
		if filepath.Dir(s.mftmp) != dir {
			t.Errorf("worker %d: temp file %q not in %q", i, s.mftmp, dir)
		}
		if base := filepath.Base(s.mftmp); !strings.HasPrefix(base, wantPref) {
			t.Errorf("worker %d: temp file base %q does not start with %q", i, base, wantPref)
		}
		if seen[s.mftmp] {
			t.Errorf("worker %d: duplicate temp file name %q", i, s.mftmp)
		}
		seen[s.mftmp] = true
	}
}

func TestEmitMetaDataFileRenameFailure(t *testing.T) {
	var hash [16]byte
	copy(hash[:], "0123456789abcdef")

	t.Run("writeErrorCleansUpTemp", func(t *testing.T) {
		dir := t.TempDir()
		s := &emitState{outdir: dir, metalist: testMetaBlobs()}
		if err := s.openMetaFile(hash); err != nil {
			t.Fatal(err)
		}
		tmp := s.mftmp
		// Close s.mf early so writeMetaData fails.
		if err := s.mf.Close(); err != nil {
			t.Fatal(err)
		}
		if err := s.emitMetaDataFile(hash); err == nil {
			t.Fatal("emitMetaDataFile succeeded on closed temp file, want error")
		}
		if _, err := os.Stat(tmp); !errors.Is(err, os.ErrNotExist) {
			t.Errorf("temp file %q was not removed after write error (stat err=%v)", tmp, err)
		}
	})

	t.Run("renameErrorCleansUpTemp", func(t *testing.T) {
		dir := t.TempDir()
		s := &emitState{outdir: dir, metalist: testMetaBlobs()}
		if err := s.openMetaFile(hash); err != nil {
			t.Fatal(err)
		}
		tmp := s.mftmp
		// Put a directory at s.mfname so os.Rename fails and metaFileReusable is false.
		if err := os.Mkdir(s.mfname, 0777); err != nil {
			t.Fatal(err)
		}
		if err := s.emitMetaDataFile(hash); err == nil {
			t.Fatal("emitMetaDataFile succeeded when target is a directory, want error")
		}
		if _, err := os.Stat(tmp); !errors.Is(err, os.ErrNotExist) {
			t.Errorf("temp file %q was not removed after rename error (stat err=%v)", tmp, err)
		}
	})

	t.Run("renameErrorReusesCompleteFile", func(t *testing.T) {
		dir := t.TempDir()
		s := &emitState{outdir: dir, metalist: testMetaBlobs()}
		if err := s.openMetaFile(hash); err != nil {
			t.Fatal(err)
		}
		realTmp := s.mftmp
		defer os.Remove(realTmp)

		// Install a valid complete meta file at s.mfname, then force
		// os.Rename to fail to simulate a concurrent Windows/Plan 9 rename race.
		writeTestMetaFile(t, dir, hash)
		// use a different directory so the non-atomic rename will fail on Plan 9
		s.mftmp = filepath.Join(t.TempDir(), "missing-tmp")
		if err := s.emitMetaDataFile(hash); err != nil {
			t.Fatalf("emitMetaDataFile failed despite complete file at target: %v", err)
		}
	})

	t.Run("renameErrorRejectsPartialFile", func(t *testing.T) {
		dir := t.TempDir()
		s := &emitState{outdir: dir, metalist: testMetaBlobs()}
		if err := s.openMetaFile(hash); err != nil {
			t.Fatal(err)
		}
		realTmp := s.mftmp
		defer os.Remove(realTmp)

		path := writeTestMetaFile(t, dir, hash)
		fi, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.Truncate(path, fi.Size()-1); err != nil {
			t.Fatal(err)
		}
		// use a different directory so the non-atomic rename will fail on Plan 9
		s.mftmp = filepath.Join(t.TempDir(), "missing-tmp")
		if err := s.emitMetaDataFile(hash); err == nil {
			t.Fatal("emitMetaDataFile succeeded when target is truncated, want error")
		}
	})
}

func TestConcurrentEmitMetaDataFile(t *testing.T) {
	var hash [16]byte
	copy(hash[:], "0123456789abcdef")
	blobs := testMetaBlobs()
	wantName := fmt.Sprintf("%s.%x", coverage.MetaFilePref, hash)

	const iters = 5
	const workers = 16
	for iter := range iters {
		dir := t.TempDir()
		errs := make([]error, workers)
		start := make(chan struct{})
		var wg sync.WaitGroup
		for i := range workers {
			wg.Add(1)
			go func(i int) {
				defer wg.Done()
				<-start
				s := &emitState{outdir: dir, metalist: blobs}
				if err := s.openMetaFile(hash); err != nil {
					errs[i] = err
					return
				}
				if s.needMetaDataFile() {
					if err := s.emitMetaDataFile(hash); err != nil {
						errs[i] = err
					}
				}
			}(i)
		}
		close(start)
		wg.Wait()

		for i, err := range errs {
			if err != nil {
				t.Fatalf("iter %d worker %d: %v", iter, i, err)
			}
		}

		entries, err := os.ReadDir(dir)
		if err != nil {
			t.Fatal(err)
		}
		if len(entries) != 1 || entries[0].Name() != wantName {
			names := make([]string, len(entries))
			for i, e := range entries {
				names[i] = e.Name()
			}
			t.Fatalf("iter %d: dir entries = %v, want [%s]", iter, names, wantName)
		}

		mfPath := filepath.Join(dir, wantName)
		if !metaFileReusable(mfPath, hash) {
			t.Fatalf("iter %d: emitted meta file %q is not reusable", iter, mfPath)
		}
		f, err := os.Open(mfPath)
		if err != nil {
			t.Fatal(err)
		}
		r, err := decodemeta.NewCoverageMetaFileReader(f, nil)
		if err != nil {
			f.Close()
			t.Fatalf("iter %d: NewCoverageMetaFileReader: %v", iter, err)
		}
		if got := r.FileHash(); got != hash {
			f.Close()
			t.Fatalf("iter %d: FileHash = %x, want %x", iter, got, hash)
		}
		if got := r.NumPackages(); got != uint64(len(testMetaPayloads)) {
			f.Close()
			t.Fatalf("iter %d: NumPackages = %d, want %d", iter, got, len(testMetaPayloads))
		}
		for k, wantPayload := range testMetaPayloads {
			gotPayload, err := r.GetPackagePayload(uint32(k), nil)
			if err != nil {
				f.Close()
				t.Fatalf("iter %d: GetPackagePayload(%d): %v", iter, k, err)
			}
			if !bytes.Equal(gotPayload, wantPayload) {
				f.Close()
				t.Fatalf("iter %d: payload %d = %q, want %q", iter, k, gotPayload, wantPayload)
			}
		}
		f.Close()
	}
}
