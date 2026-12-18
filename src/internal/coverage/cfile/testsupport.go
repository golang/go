// Copyright 2022 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package cfile

import (
	"bytes"
	"encoding/json"
	"fmt"
	"internal/coverage"
	"internal/coverage/calloc"
	"internal/coverage/cformat"
	"internal/coverage/cmerge"
	"internal/coverage/decodecounter"
	"internal/coverage/decodemeta"
	"internal/coverage/pods"
	"internal/coverage/rtcov"
	"internal/runtime/atomic"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"unsafe"
)

// ProcessCoverTestDir is called from
// testmain code when "go test -cover" is in effect. It is not
// intended to be used other than internally by the Go command's
// generated code.
func ProcessCoverTestDir(dir string, cfile string, cm string, cpkg string, w io.Writer, selpkgs []string) error {
	cmode := coverage.ParseCounterMode(cm)
	if cmode == coverage.CtrModeInvalid {
		return fmt.Errorf("invalid counter mode %q", cm)
	}

	// Emit meta-data and counter data.
	ml := rtcov.Meta.List
	if len(ml) == 0 {
		// This corresponds to the case where we have a package that
		// contains test code but no functions (which is fine). In this
		// case there is no need to emit anything.
	} else {
		if err := emitMetaDataToDirectory(dir, ml); err != nil {
			return err
		}
		if err := emitCounterDataToDirectory(dir); err != nil {
			return err
		}
	}

	// Collect pods from test run. For the majority of cases we would
	// expect to see a single pod here, but allow for multiple pods in
	// case the test harness is doing extra work to collect data files
	// from builds that it kicks off as part of the testing.
	podlist, err := pods.CollectPods([]string{dir}, false)
	if err != nil {
		return fmt.Errorf("reading from %s: %v", dir, err)
	}

	// Open text output file if appropriate.
	var tf *os.File
	var tfClosed bool
	if cfile != "" {
		var err error
		tf, err = os.Create(cfile)
		if err != nil {
			return fmt.Errorf("internal error: opening coverage data output file %q: %v", cfile, err)
		}
		defer func() {
			if !tfClosed {
				tfClosed = true
				tf.Close()
			}
		}()
	}

	// Read/process the pods.
	ts := &tstate{
		cm:       &cmerge.Merger{},
		cf:       cformat.NewFormatter(cmode),
		cmode:    cmode,
		payloads: make(map[string]bool),
	}
	// Generate the expected hash string based on the final meta-data
	// hash for this test, and process first the pods that refer to that
	// hash. Pods with other hashes are of other programs (see below).
	hashstring := fmt.Sprintf("%x", finalHash)
	importpaths := make(map[string]struct{})
	var others []pods.Pod
	for _, p := range podlist {
		if !strings.Contains(p.MetaFile, hashstring) {
			others = append(others, p)
			continue
		}
		if err := ts.processPod(p, importpaths); err != nil {
			return err
		}
	}

	metafilespath := filepath.Join(dir, coverage.MetaFilesFileName)
	if _, err := os.Stat(metafilespath); err == nil {
		if err := ts.readAuxMetaFiles(metafilespath, importpaths); err != nil {
			return err
		}
	}

	// Programs which the tests run inherit GOCOVERDIR, so if dir is that
	// directory, it also has their coverage data.
	if isGoCoverDirAtStart(dir) {
		for _, p := range others {
			// Coverage data of another program never makes the report
			// fail, because the program can be unrelated to the tests,
			// like an instrumented Go toolchain (see issue #57924).
			_ = ts.processOtherPod(p)
		}
	}

	// Emit percent.
	if err := ts.cf.EmitPercent(w, selpkgs, cpkg, true, true); err != nil {
		return err
	}

	// Emit text output.
	if tf != nil {
		if err := ts.cf.EmitTextual(selpkgs, tf); err != nil {
			return err
		}
		tfClosed = true
		if err := tf.Close(); err != nil {
			return fmt.Errorf("closing %s: %v", cfile, err)
		}
	}

	return nil
}

type tstate struct {
	calloc.BatchCounterAlloc
	cm    *cmerge.Merger
	cf    *cformat.Formatter
	cmode coverage.CounterMode
	cgran coverage.CounterGranularity
	// payloads has the encoded meta-data of each package in the report.
	payloads map[string]bool
}

// processPod reads coverage counter data for a specific pod.
func (ts *tstate) processPod(p pods.Pod, importpaths map[string]struct{}) error {
	// Open meta-data file
	f, err := os.Open(p.MetaFile)
	if err != nil {
		return fmt.Errorf("unable to open meta-data file %s: %v", p.MetaFile, err)
	}
	defer func() {
		f.Close()
	}()
	var mfr *decodemeta.CoverageMetaFileReader
	mfr, err = decodemeta.NewCoverageMetaFileReader(f, nil)
	if err != nil {
		return fmt.Errorf("error reading meta-data file %s: %v", p.MetaFile, err)
	}
	newmode := mfr.CounterMode()
	if newmode != ts.cmode {
		return fmt.Errorf("internal error: counter mode clash: %q from test harness, %q from data file %s", ts.cmode.String(), newmode.String(), p.MetaFile)
	}
	newgran := mfr.CounterGranularity()
	if err := ts.cm.SetModeAndGranularity(p.MetaFile, cmode, newgran); err != nil {
		return err
	}
	ts.cgran = newgran

	// Read counter data files.
	pmm, err := ts.readCounterFiles(ts.cm, p.CounterDataFiles, nil)
	if err != nil {
		return err
	}

	// Visit meta-data file.
	np := uint32(mfr.NumPackages())
	payload := []byte{}
	for pkIdx := uint32(0); pkIdx < np; pkIdx++ {
		var pd *decodemeta.CoverageMetaDataDecoder
		pd, payload, err = mfr.GetPackageDecoder(pkIdx, payload)
		if err != nil {
			return fmt.Errorf("reading pkg %d from meta-file %s: %s", pkIdx, p.MetaFile, err)
		}
		importpaths[pd.PackagePath()] = struct{}{}
		ts.payloads[string(payload)] = true
		if err := ts.addPackageUnits(p.MetaFile, pd, pkIdx, pmm); err != nil {
			return err
		}
	}
	return nil
}

// processOtherPod adds to the report the coverage data in pod p of a
// program other than this test binary, which a test ran. It uses only
// the counter data files which the program wrote during the test, and
// only for packages which the report already includes with identical
// meta-data, so the report has the same statements as without the
// program, and only more of them can be covered.
func (ts *tstate) processOtherPod(p pods.Pod) error {
	var cdfs []string
	for _, cdf := range p.CounterDataFiles {
		if !goCoverDirAtStart.counterFiles[filepath.Base(cdf)] {
			cdfs = append(cdfs, cdf)
		}
	}
	if len(cdfs) == 0 {
		return nil
	}
	f, err := os.Open(p.MetaFile)
	if err != nil {
		return err
	}
	defer f.Close()
	mfr, err := decodemeta.NewCoverageMetaFileReader(f, nil)
	if err != nil {
		return err
	}
	if mfr.CounterGranularity() != ts.cgran {
		return nil
	}

	// Identical meta-data means that the program was built from the same
	// source of the package, so its counters belong to the same units.
	type pkg struct {
		idx uint32
		pd  *decodemeta.CoverageMetaDataDecoder
	}
	var pkgs []pkg
	np := uint32(mfr.NumPackages())
	for pkIdx := uint32(0); pkIdx < np; pkIdx++ {
		payload, err := mfr.GetPackagePayload(pkIdx, nil)
		if err != nil {
			return err
		}
		if !ts.payloads[string(payload)] {
			continue
		}
		pd, err := decodemeta.NewCoverageMetaDataDecoder(payload, false)
		if err != nil {
			return err
		}
		pkgs = append(pkgs, pkg{pkIdx, pd})
	}
	if len(pkgs) == 0 {
		return nil
	}

	// The program can use another counter mode than the test binary.
	// Counters of a program are merged in its own mode, and the report
	// then records only whether a unit ran if it is in set mode.
	cm := &cmerge.Merger{}
	cm.SetModeMergePolicy(cmerge.ModeMergeRelaxed)
	if err := cm.SetModeAndGranularity(p.MetaFile, mfr.CounterMode(), mfr.CounterGranularity()); err != nil {
		return err
	}
	pmm, err := ts.readCounterFiles(cm, cdfs, func(pkIdx uint32) bool {
		return slices.ContainsFunc(pkgs, func(pk pkg) bool { return pk.idx == pkIdx })
	})
	if err != nil {
		return err
	}
	for _, pk := range pkgs {
		if err := ts.addPackageUnits(p.MetaFile, pk.pd, pk.idx, pmm); err != nil {
			return err
		}
	}
	return nil
}

// readCounterFiles reads the counter data files cdfs and returns their
// counters indexed by package and function, merging counters of the
// same function with cm. If keep is not nil, it returns only counters of
// the packages for which keep reports true.
func (ts *tstate) readCounterFiles(cm *cmerge.Merger, cdfs []string, keep func(pkIdx uint32) bool) (map[pkfunc][]uint32, error) {
	// A map to store counter data, indexed by pkgid/fnid tuple.
	pmm := make(map[pkfunc][]uint32)

	// Helper to read a single counter data file.
	readcdf := func(cdf string) error {
		// The reader reads the file in many small pieces, so it reads
		// from memory.
		content, err := os.ReadFile(cdf)
		if err != nil {
			return fmt.Errorf("opening counter data file %s: %s", cdf, err)
		}
		var cdr *decodecounter.CounterDataReader
		cdr, err = decodecounter.NewCounterDataReader(cdf, bytes.NewReader(content))
		if err != nil {
			return fmt.Errorf("reading counter data file %s: %s", cdf, err)
		}
		var data decodecounter.FuncPayload
		for {
			ok, err := cdr.NextFunc(&data)
			if err != nil {
				return fmt.Errorf("reading counter data file %s: %v", cdf, err)
			}
			if !ok {
				break
			}
			if keep != nil && !keep(data.PkgIdx) {
				continue
			}

			// NB: sanity check on pkg and func IDs?
			key := pkfunc{pk: data.PkgIdx, fcn: data.FuncIdx}
			if prev, found := pmm[key]; found {
				// Note: no overflow reporting here.
				if err, _ := cm.MergeCounters(data.Counters, prev); err != nil {
					return fmt.Errorf("processing counter data file %s: %v", cdf, err)
				}
			}
			c := ts.AllocateCounters(len(data.Counters))
			copy(c, data.Counters)
			pmm[key] = c
		}
		return nil
	}

	for _, cdf := range cdfs {
		if err := readcdf(cdf); err != nil {
			return nil, err
		}
	}
	return pmm, nil
}

// addPackageUnits adds to the report the coverable units of the package
// which pd decodes, with index pkIdx in meta-data file mf, and their
// counters from pmm.
func (ts *tstate) addPackageUnits(mf string, pd *decodemeta.CoverageMetaDataDecoder, pkIdx uint32, pmm map[pkfunc][]uint32) error {
	ts.cf.SetPackage(pd.PackagePath())
	var fd coverage.FuncDesc
	nf := pd.NumFuncs()
	for fnIdx := uint32(0); fnIdx < nf; fnIdx++ {
		if err := pd.ReadFunc(fnIdx, &fd); err != nil {
			return fmt.Errorf("reading meta-data file %s: %v",
				mf, err)
		}
		key := pkfunc{pk: pkIdx, fcn: fnIdx}
		counters, haveCounters := pmm[key]
		for i := 0; i < len(fd.Units); i++ {
			u := fd.Units[i]
			// Skip units with non-zero parent (no way to represent
			// these in the existing format).
			if u.Parent != 0 {
				continue
			}
			count := uint32(0)
			// Counter data of another program can be inconsistent with
			// the meta-data.
			if haveCounters && i < len(counters) {
				count = counters[i]
			}
			ts.cf.AddUnit(fd.Srcfile, fd.Funcname, fd.Lit, u, count)
		}
	}
	return nil
}

type pkfunc struct {
	pk, fcn uint32
}

func (ts *tstate) readAuxMetaFiles(metafiles string, importpaths map[string]struct{}) error {
	// Unmarshal the information on available aux metafiles into
	// a MetaFileCollection struct.
	var mfc coverage.MetaFileCollection
	data, err := os.ReadFile(metafiles)
	if err != nil {
		return fmt.Errorf("error reading auxmetafiles file %q: %v", metafiles, err)
	}
	if err := json.Unmarshal(data, &mfc); err != nil {
		return fmt.Errorf("error reading auxmetafiles file %q: %v", metafiles, err)
	}

	// Walk through each available aux meta-file. If we've already
	// seen the package path in question during the walk of the
	// "regular" meta-data file, then we can skip the package,
	// otherwise construct a dummy pod with the single meta-data file
	// (no counters) and invoke processPod on it.
	for i := range mfc.ImportPaths {
		p := mfc.ImportPaths[i]
		if _, ok := importpaths[p]; ok {
			continue
		}
		var pod pods.Pod
		pod.MetaFile = mfc.MetaFileFragments[i]
		if err := ts.processPod(pod, importpaths); err != nil {
			return err
		}
	}
	return nil
}

// Snapshot returns a snapshot of coverage percentage at a moment of
// time within a running test, so as to support the testing.Coverage()
// function. This version doesn't examine coverage meta-data, so the
// result it returns will be less accurate (more "slop") due to the
// fact that we don't look at the meta data to see how many statements
// are associated with each counter.
func Snapshot() float64 {
	cl := getCovCounterList()
	if len(cl) == 0 {
		// no work to do here.
		return 0.0
	}

	tot := uint64(0)
	totExec := uint64(0)
	for _, c := range cl {
		sd := unsafe.Slice((*atomic.Uint32)(unsafe.Pointer(c.Counters)), c.Len)
		tot += uint64(len(sd))
		for i := 0; i < len(sd); i++ {
			// Skip ahead until the next non-zero value.
			if sd[i].Load() == 0 {
				continue
			}
			// We found a function that was executed.
			nCtrs := sd[i+coverage.NumCtrsOffset].Load()
			cst := i + coverage.FirstCtrOffset

			if cst+int(nCtrs) > len(sd) {
				break
			}
			counters := sd[cst : cst+int(nCtrs)]
			for i := range counters {
				if counters[i].Load() != 0 {
					totExec++
				}
			}
			i += coverage.FirstCtrOffset + int(nCtrs) - 1
		}
	}
	if tot == 0 {
		return 0.0
	}
	return float64(totExec) / float64(tot)
}

// goCoverDirAtStart is the directory in GOCOVERDIR when the test binary
// started, with the names of the counter data files which it had then.
var goCoverDirAtStart struct {
	info         os.FileInfo // nil if GOCOVERDIR was not a directory
	counterFiles map[string]bool
}

// recordGoCoverDir sets goCoverDirAtStart. It is called when a test
// binary starts.
func recordGoCoverDir() {
	dir := os.Getenv("GOCOVERDIR")
	if dir == "" {
		return
	}
	fi, err := os.Stat(dir)
	if err != nil || !fi.IsDir() {
		return
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return
	}
	files := make(map[string]bool)
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), coverage.CounterFilePref+".") {
			files[e.Name()] = true
		}
	}
	goCoverDirAtStart.info = fi
	goCoverDirAtStart.counterFiles = files
}

// isGoCoverDirAtStart reports whether dir is the directory in
// goCoverDirAtStart.
func isGoCoverDirAtStart(dir string) bool {
	if goCoverDirAtStart.info == nil {
		return false
	}
	fi, err := os.Stat(dir)
	return err == nil && os.SameFile(fi, goCoverDirAtStart.info)
}
