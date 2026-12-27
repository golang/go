// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package lsp

import (
	"bytes"
	"cmd/go/internal/cfg"
	"cmd/go/internal/str"
	"context"
	"encoding/json"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
)

type document struct {
	uri       string
	version   int
	text      *text
	publisher string
}

type unit struct {
	dir        string
	dirs       map[string]bool
	paths      map[string]bool
	diags      []Diagnostic
	dirty      bool
	retry      bool
	unresolved bool

	diagVersions map[string]int

	// outsideUsed records mirrors admitted by the latest consumer overlay; guarded by store.mu.
	outsideUsed map[string]bool

	gen    int
	lowGen int

	hints   json.RawMessage
	hintsOK bool
}

type store struct {
	mu               sync.Mutex
	docs             map[string]*document
	oversized        map[string]*document
	units            map[string]*unit
	flights          map[string]chan struct{}
	lastPublishedGen int

	// outside holds compiler-only mirrors of open outside .lgo documents,
	// guarded by mu; never admitted as docs, units, or virtual documents.
	outside map[string]*text
}

func (s *store) init() {
	s.docs = make(map[string]*document)
	s.oversized = make(map[string]*document)
	s.units = make(map[string]*unit)
	s.flights = make(map[string]chan struct{})
	s.outside = make(map[string]*text)
}

func (s *store) open(path string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.docs[path] != nil || s.oversized[path] != nil || s.outside[path] != nil
}

func (s *store) setDoc(uri, path string, version int, t *text) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.putLocked(path, &document{uri: uri, version: version, text: t})
}

func (s *store) putLocked(path string, doc *document) {
	delete(s.outside, path)
	if doc.text == nil {
		s.oversized[path] = doc
		if s.docs[path] != nil {
			delete(s.docs, path)
			s.touchLocked(path)
			s.dropUnitLocked(filepath.Dir(path))
		}
		return
	}
	delete(s.oversized, path)
	doc.publisher = ""
	s.docs[path] = doc
	s.touchLocked(path)
}

func (s *store) change(path string, version int, changes []contentChange) bool {
	_, _, ok := s.changeText(path, version, changes)
	return ok
}

func (s *store) changeText(path string, version int, changes []contentChange) (*text, bool, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	doc := s.docs[path]
	if doc == nil {
		doc = s.oversized[path]
	}
	if doc == nil || version <= doc.version {
		return nil, false, false
	}
	next, ok, bare := applyChangesBareCR(doc.text, changes)
	if !ok {
		return nil, false, false
	}
	if next == nil && !isGoPath(path) {
		return nil, false, false
	}
	doc.text, doc.version = next, version
	s.putLocked(path, doc)
	return next, bare, true
}

func (s *store) forget(path string) bool {
	s.mu.Lock()
	doc := s.docs[path]
	wasOversized := s.oversized[path] != nil
	delete(s.oversized, path)
	delete(s.outside, path)
	if doc == nil {
		if wasOversized && isGoPath(path) {
			s.reviveVirtualLocked(path)
			s.mu.Unlock()
			return true
		}
		s.mu.Unlock()
		return false
	}
	text := doc.text
	s.mu.Unlock()

	saved := isLogosPath(path) && diskEqual(path, text.data)

	s.mu.Lock()
	defer s.mu.Unlock()
	cur := s.docs[path]
	if cur == nil {
		return false
	}
	current := cur == doc && cur.text == text
	delete(s.docs, path)
	dir := filepath.Dir(path)
	retired := s.retireTestsLocked(path)
	if current && saved && !retired {
		for _, u := range s.units {
			if u.dir == dir || u.dirs[dir] {
				u.gen++
				s.lastPublishedGen = max(s.lastPublishedGen, u.gen)
				if u.dirty {
					u.hints, u.hintsOK = nil, false
					u.diags, u.diagVersions = nil, nil
				} else {
					delete(u.diagVersions, path)
				}
			}
		}
		s.dropUnitLocked(dir)
		return false
	}
	s.touchLocked(path)
	s.dropUnitLocked(dir)
	return retired || isLogosPath(path)
}

func (s *store) retireTestsLocked(path string) bool {
	dir := filepath.Dir(path)
	u := s.units[dir]
	if u == nil || !isLogosTest(path) {
		return false
	}
	for other := range s.docs {
		if isLogosTest(other) && filepath.Dir(other) == dir {
			return false
		}
	}
	maps.DeleteFunc(u.paths, func(src string, _ bool) bool { return isLogosTest(src) })
	return true
}

func diskEqual(path string, data []byte) bool {
	disk, err := os.ReadFile(path)
	return err == nil && bytes.Equal(disk, data)
}

func (s *store) touchLocked(path string) {
	dir := filepath.Dir(path)
	if s.units[dir] == nil {
		s.units[dir] = &unit{dir: dir}
	}
	s.invalidateLocked(dir, "", true)
}

// invalidateLocked requires the caller to hold s.mu (caller-holds-mu).
// Own edits dirty only their unit; outside edits dirty a unit when
// path is in u.outsideUsed or when the unit is a tracked importer of
// dir. It reports whether any unit matched.
func (s *store) invalidateLocked(dir, path string, own bool) bool {
	matched := false
	for _, u := range s.units {
		if (own && u.dir == dir) || (u.dirs[dir] && u.dir != dir) || (path != "" && u.outsideUsed[path]) {
			u.dirty = true
			u.gen++
			u.hints, u.hintsOK = nil, false
			u.diags, u.diagVersions = nil, nil
			matched = true
		}
	}
	return matched
}

// dirtyDirLocked marks dir's unit and tracked importers dirty and
// reports whether any unit matched.
func (s *store) dirtyDirLocked(dir string) bool { return s.invalidateLocked(dir, "", true) }

func (s *store) putOutside(path string, t *text) {
	if path == "" {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.outside == nil {
		s.outside = make(map[string]*text)
	}
	if t == nil {
		if _, ok := s.outside[path]; ok {
			delete(s.outside, path)
			s.invalidateLocked(filepath.Dir(path), path, false)
		}
		return
	}
	if existing := s.outside[path]; existing != nil && bytes.Equal(existing.data, t.data) {
		return
	}
	s.outside[path] = t
	s.invalidateLocked(filepath.Dir(path), path, false)
}

func (s *store) dropOutside(path string) {
	if path == "" {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.outside, path)
}

// pruneOutsideUsedLocked deletes used paths outside u.dir/u.dirs.
// The caller holds mu.
func (s *store) pruneOutsideUsedLocked(u *unit) {
	for path := range u.outsideUsed {
		dir := filepath.Dir(path)
		if dir != u.dir && !u.dirs[dir] {
			delete(u.outsideUsed, path)
		}
	}
}

func (s *store) dropUnitLocked(dir string) {
	for path := range s.docs {
		if filepath.Dir(path) == dir {
			return
		}
	}
	delete(s.units, dir)
}

// reviveVirtualLocked touches the unit for a Logos document whose
// virtual path matches virt.
// If no open document matches, it falls back to dirtying the dir of
// virt, so a never-opened disk sibling lowered by an existing unit is
// restored on the next request without creating a unit for an
// unobserved outside package. Caller must hold s.mu.
func (s *store) reviveVirtualLocked(virt string) {
	for path := range s.docs {
		if isLogosPath(path) && virtualPath(path) == virt {
			s.touchLocked(path)
			return
		}
	}
	for path := range s.oversized {
		if isLogosPath(path) && virtualPath(path) == virt {
			s.touchLocked(path)
			return
		}
	}
	if s.dirtyDirLocked(filepath.Dir(virt)) {
		return
	}
	for _, u := range s.units {
		if u.retry || u.unresolved || hasUnresolvedImportDiag(u.diags) {
			u.dirty = true
			u.gen++
			u.hints, u.hintsOK = nil, false
			u.diags, u.diagVersions = nil, nil
		}
	}
}

func hasUnresolvedImportDiag(diags []Diagnostic) bool {
	for _, d := range diags {
		for _, substr := range []string{
			"no required module provides package",
			"no Go files in",
			"cannot find package",
			"does not contain package",
			"is not in std",
		} {
			if strings.Contains(d.Message, substr) {
				return true
			}
		}
	}
	return false
}

func (s *store) unitFor(path string) *unit {
	return s.units[filepath.Dir(path)]
}

func (s *store) currentPublisherLocked(doc *document, path string) *unit {
	u := s.units[doc.publisher]
	if u == nil || u.dirty || u.retry || !u.paths[path] {
		return nil
	}
	return u
}

func (p *Proxy) currentFilePublisherLocked(path string) *unit {
	lw := p.files[path]
	if lw == nil || !lw.fresh {
		return nil
	}
	u := p.st.units[lw.publisher]
	if u == nil {
		u = p.st.unitFor(path)
	}
	if u == nil || lw.gen != u.lowGen || u.dirty || u.retry || !u.paths[path] {
		return nil
	}
	return u
}

func (p *Proxy) rehomeLocked() {
	var dirs []string
	for path, lw := range p.files {
		if !lw.fresh || p.st.units[lw.publisher] != nil {
			continue
		}
		if dirs == nil {
			dirs = slices.Sorted(maps.Keys(p.st.units))
		}
		for _, dir := range dirs {
			u := p.st.units[dir]
			if u.dirty || u.retry || u.lowGen == 0 || !u.paths[path] {
				continue
			}
			if doc := p.st.docs[path]; doc != nil && doc.publisher == lw.publisher {
				doc.publisher = dir
			}
			next := *lw
			next.publisher, next.gen = dir, u.lowGen
			p.files[path] = &next
			break
		}
	}
}

func (s *store) unitNeed() map[string]bool {
	need := make(map[string]bool)
	for _, u := range s.units {
		maps.Copy(need, u.paths)
	}
	return need
}

// The caller holds st.mu and p.mu, in that order. Tracked documents
// take precedence over reservations for the same normalized path.
func (p *Proxy) compilerDocsLocked(yield func(string, *text, int) bool) {
	for path, doc := range p.st.docs {
		if !yield(path, doc.text, doc.version) {
			return
		}
	}
	for path, doc := range p.untrackedGo {
		if doc == nil || doc.text == nil || !filepath.IsAbs(path) || p.st.docs[path] != nil {
			continue
		}
		if !yield(path, doc.text, doc.version) {
			return
		}
	}
}

// inModCache reports whether path is under cfg.GOMODCACHE. An empty
// modcache matches nothing (an empty prefix would match everything in
// str.HasFilePathPrefix), and a sibling such as "modcache-outside"
// does not match: str.HasFilePathPrefix is the same separator-aware
// comparison used for cfg.GOMODCACHE in modcache.
func inModCache(path string) bool {
	modcache := cfg.GOMODCACHE
	if modcache == "" {
		return false
	}
	return str.HasFilePathPrefix(filepath.Clean(path), filepath.Clean(modcache))
}

// overlayLocked snapshots buffers and versions for compilation.
// The caller holds st.mu; reservations additionally take p.mu, in
// that order. A non-nil consumer's outsideUsed is cleared and rebuilt
// during the outside loop: all admitted mirrors are recorded while
// the consumer's flight is pending, and otherwise only same-directory
// and tracked-importer mirrors are recorded. A nil consumer leaves
// consumer state intact. Tracked documents take precedence over
// mirrors and reservations for the same path.
func (p *Proxy) overlayLocked(consumer *unit) (buffers map[string][]byte, versions map[string]int) {
	if consumer != nil {
		clear(consumer.outsideUsed)
	}
	pending := consumer != nil && p.st.flights[consumer.dir] != nil
	buffers = make(map[string][]byte, len(p.st.docs)+len(p.st.outside))
	versions = make(map[string]int, len(p.st.docs))
	for path, doc := range p.st.docs {
		versions[path] = doc.version
		if inModCache(path) {
			continue
		}
		buffers[path] = doc.text.data
	}
	// Outside mirrors are compiler input only; workspace documents win.
	for path, t := range p.st.outside {
		if inModCache(path) {
			continue
		}
		if _, ok := buffers[path]; !ok && t != nil {
			buffers[path] = t.data
			if consumer != nil {
				dir := filepath.Dir(path)
				if pending || dir == consumer.dir || consumer.dirs[dir] {
					if consumer.outsideUsed == nil {
						consumer.outsideUsed = make(map[string]bool)
					}
					consumer.outsideUsed[path] = true
				}
			}
		}
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	for path, doc := range p.untrackedGo {
		if doc == nil || doc.text == nil || !filepath.IsAbs(path) || p.st.docs[path] != nil {
			continue
		}
		versions[path] = doc.version
		if _, ok := buffers[path]; !ok && !inModCache(path) {
			buffers[path] = doc.text.data
		}
	}
	return buffers, versions
}

func (p *Proxy) ensure(ctx context.Context) {
	for first := true; ctx.Err() == nil; first = false {
		select {
		case <-p.done:
			return
		default:
		}
		p.st.mu.Lock()
		if first {
			p.st.admitRetriesLocked()
		}
		var dir string
		for _, d := range slices.Sorted(maps.Keys(p.st.units)) {
			if p.st.units[d].dirty || p.st.flights[d] != nil {
				dir = d
				break
			}
		}
		if dir == "" {
			p.st.mu.Unlock()
			return
		}
		if done := p.st.flights[dir]; done != nil {
			p.st.mu.Unlock()
			select {
			case <-done:
			case <-ctx.Done():
				return
			case <-p.done:
				return
			}
			continue
		}
		done := make(chan struct{})
		p.st.flights[dir] = done
		u := p.st.units[dir]
		u.dirty, u.retry = false, false
		u.lowGen = 0
		u.hints, u.hintsOK = nil, false
		u.diags, u.diagVersions = nil, nil
		buffers, versions := p.overlayLocked(u)
		p.st.mu.Unlock()

		result, err := p.compile(ctx, dir, buffers)
		if p.apply(u, result, versions) {
			p.recordLowering(dir, err)
			p.syncGopls()
			p.publishAll()
		}

		p.st.mu.Lock()
		delete(p.st.flights, dir)
		close(done)
		p.st.mu.Unlock()
	}
}

func (s *store) admitRetriesLocked() {
	for dir, u := range s.units {
		if u.retry && s.flights[dir] == nil {
			u.dirty = true
		}
	}
}

func (p *Proxy) recordLowering(dir string, lerr error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if lerr != nil {
		if len(p.lowerErr) >= maxLowerErrs {
			clear(p.lowerErr)
		}
		p.lowerErr[dir] = lerr
	} else {
		delete(p.lowerErr, dir)
	}
}

type compileResult struct {
	low     *Lowering
	back    map[string]string
	diags   []Diagnostic
	hints   json.RawMessage
	hintsOK bool
}

func (p *Proxy) compile(ctx context.Context, dir string, buffers map[string][]byte) (compileResult, error) {
	if tc, ok := p.opts.Compiler.(*toolchain); ok {
		run, err := tc.runOnce(ctx, dir, buffers)
		if err != nil {
			p.logf("lowering %s: %v", dir, err)
			return compileResult{}, err
		}
		dir = filepath.Clean(dir)
		report, err := run.hints(dir)
		if err != nil {
			p.logf("hints for %s: %v", dir, err)
		}
		return compileResult{low: run.lowering(buffers), back: run.back, diags: run.diags[dir], hints: report, hintsOK: err == nil}, nil
	}
	low, err := p.opts.Compiler.Lower(ctx, dir, buffers)
	if err != nil {
		p.logf("lowering %s: %v", dir, err)
		return compileResult{}, err
	}
	diags, err := p.opts.Compiler.Diagnose(ctx, dir, buffers)
	if err != nil {
		p.logf("diagnosing %s: %v", dir, err)
	}
	return compileResult{low: low, diags: diags}, nil
}

func (p *Proxy) apply(u *unit, result compileResult, versions map[string]int) bool {
	low := result.low
	fresh := make(map[string]*lowered)
	if low != nil {
		for _, f := range low.Files {
			virt := virtualPath(f.Path)
			if _, err := os.Lstat(virt); !os.IsNotExist(err) {
				continue
			}
			pm, err := newPosMap(f.Src, f.Out, f.Map)
			if err != nil {
				p.logf("%v", err)
				fresh[f.Path] = nil
				continue
			}
			fresh[f.Path] = &lowered{src: f.Path, virt: virt, pm: pm}
		}
	}
	if len(result.hints) != 0 {
		result.hints = includeCopiedTryOperands(result.hints, u.dir, result.back, fresh)
	}
	p.st.mu.Lock()
	defer p.st.mu.Unlock()
	if p.st.units[u.dir] != u || u.dirty {
		return false
	}
	u.retry = low == nil
	u.unresolved = low != nil && low.UnresolvedImport
	if low == nil {
		low = &Lowering{Dirs: slices.Collect(maps.Keys(u.dirs)), Missing: slices.Collect(maps.Keys(u.paths))}
	}
	u.dirs = make(map[string]bool, len(low.Dirs))
	for _, d := range low.Dirs {
		u.dirs[d] = true
	}
	p.st.pruneOutsideUsedLocked(u)
	u.diags = result.diags
	u.diagVersions = versions
	u.hints, u.hintsOK = result.hints, result.hintsOK
	p.st.lastPublishedGen = max(p.st.lastPublishedGen, u.gen) + 1
	u.gen = p.st.lastPublishedGen
	u.lowGen = u.gen
	previous := u.paths
	u.paths = make(map[string]bool, len(low.Files)+len(low.Missing))
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, f := range low.Files {
		lw, ok := fresh[f.Path]
		doc := p.st.docs[f.Path]
		owner := p.st.unitFor(f.Path)
		if doc != nil && owner != u {
			version, captured := versions[f.Path]
			if !captured || version != doc.version || !bytes.Equal(doc.text.data, f.Src) || p.st.currentPublisherLocked(doc, f.Path) == owner {
				u.paths[f.Path] = true
				continue
			}
		} else if doc == nil && owner != nil && owner != u && p.currentFilePublisherLocked(f.Path) == owner {
			u.paths[f.Path] = true
			continue
		}
		if !ok || lw != nil && (p.st.docs[lw.virt] != nil || p.st.oversized[lw.virt] != nil || p.untrackedReservedLocked(lw.virt)) {
			delete(p.files, f.Path)
			continue
		}
		u.paths[f.Path] = true
		if lw == nil {
			p.staleFromLocked(u, f.Path)
			continue
		}
		lw.fresh = doc == nil || owner != u || bytes.Equal(doc.text.data, f.Src)
		if doc != nil {
			if lw.fresh {
				doc.publisher = u.dir
			} else {
				doc.publisher = ""
			}
		}
		lw.gen = u.gen
		lw.publisher = u.dir
		p.files[f.Path] = lw
	}
	for _, path := range low.Missing {
		u.paths[path] = true
		p.staleFromLocked(u, path)
	}
	need := p.st.unitNeed()
	for path := range need {
		if (u.retry || previous[path]) && !u.paths[path] && p.st.unitFor(path) == u {
			p.staleFromLocked(u, path)
		}
	}
	p.pruneLocked(need)
	return true
}

type snapshotCountsResult struct {
	Dirs      map[string]int `json:"dirs"`
	DiagCache int            `json:"diagCache"`
}

func (p *Proxy) snapshotCounts(ctx context.Context, m *message) {
	p.ensure(ctx)
	p.respond(m.ID, p.countSnapshots())
}

func (p *Proxy) countSnapshots() snapshotCountsResult {
	p.work.Lock()
	defer p.work.Unlock()
	p.mu.Lock()
	defer p.mu.Unlock()
	gens := make(map[string]map[int]struct{})
	for path, lw := range p.files {
		dir := filepath.Dir(path)
		set := gens[dir]
		if set == nil {
			set = make(map[int]struct{})
			gens[dir] = set
		}
		set[lw.gen] = struct{}{}
	}
	out := make(map[string]int, len(gens))
	for dir, set := range gens {
		out[dir] = len(set)
	}
	return snapshotCountsResult{Dirs: out, DiagCache: len(p.srvDiags)}
}

func (p *Proxy) staleFromLocked(u *unit, path string) {
	if doc := p.st.docs[path]; doc != nil {
		if publisher := p.st.currentPublisherLocked(doc, path); publisher != nil && publisher != u {
			return
		}
		doc.publisher = ""
	} else if publisher := p.currentFilePublisherLocked(path); publisher != nil && publisher != u {
		return
	}
	p.staleLocked(path)
}

func (p *Proxy) staleLocked(path string) {
	if lw := p.files[path]; lw != nil && lw.fresh {
		stale := *lw
		stale.fresh = false
		p.files[path] = &stale
	}
}

func (p *Proxy) pruneLocked(need map[string]bool) {
	maps.DeleteFunc(p.files, func(path string, _ *lowered) bool { return !need[path] })
	tb := &tables{bySrc: make(map[string]*lowered, len(p.files)), byVirt: make(map[string]*lowered, len(p.files))}
	for path, lw := range p.files {
		tb.bySrc[path] = lw
		tb.byVirt[lw.virt] = lw
	}
	p.tables.Store(tb)
}

func (p *Proxy) syncGopls() {
	for _, m := range p.virtualMessages() {
		p.send(p.server, m)
	}
}

func (p *Proxy) virtualMessages() []*message {
	p.st.mu.Lock()
	p.mu.Lock()
	defer p.st.mu.Unlock()
	defer p.mu.Unlock()
	var msgs []*message
	want := make(map[string]bool, len(p.files))
	for _, path := range slices.Sorted(maps.Keys(p.files)) {
		lw := p.files[path]
		want[lw.virt] = true
		msgs = append(msgs, p.openOrChangeLocked(lw)...)
	}
	for _, virt := range slices.Sorted(maps.Keys(p.virt)) {
		if !want[virt] {
			msgs = append(msgs, p.notification("textDocument/didClose", docParams{TextDocument: docIdentifier{URI: pathURI(virt)}})...)
			delete(p.virt, virt)
			delete(p.srvDiags, pathURI(virt))
		}
	}
	return msgs
}

func (p *Proxy) openOrChangeLocked(lw *lowered) []*message {
	out := lw.pm.low.data
	vd := p.virt[lw.virt]
	if vd == nil {
		p.virt[lw.virt] = &virtDoc{lw: lw, version: 1}
		return p.notification("textDocument/didOpen", didOpenParams{
			TextDocument: textDocumentItem{URI: lw.virtURI(), LanguageID: "go", Version: 1, Text: string(out)},
		})
	}
	same := bytes.Equal(vd.lw.pm.low.data, out)
	vd.lw = lw
	if same {
		return nil
	}
	vd.version++
	return p.notification("textDocument/didChange", didChangeParams{
		TextDocument:   versionedID{URI: lw.virtURI(), Version: vd.version},
		ContentChanges: []contentChange{{Text: string(out)}},
	})
}

func (p *Proxy) notification(method string, params any) []*message {
	raw, err := json.Marshal(params)
	if err != nil {
		p.logf("encoding %s: %v", method, err)
		return nil
	}
	return []*message{{Method: method, Params: raw}}
}
