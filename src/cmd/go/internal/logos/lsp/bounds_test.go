// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package lsp

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

var errLowerBoom = errors.New("boom")

func TestCancelRequestFreesPendingSlot(t *testing.T) {
	p := newProxy(io.Discard, Options{Stderr: new(syncBuffer)})
	p.server = &writer{w: io.Discard}
	p.initialize(&message{ID: []byte("1"), Method: "initialize", Params: []byte(`{}`)})
	p.clientNotification(t.Context(), &message{Method: "$/cancelRequest", Params: []byte(`{"id":1}`)})
	p.mu.Lock()
	n := len(p.pending)
	p.mu.Unlock()
	if n != 0 {
		t.Fatalf("a canceled request kept %d pending slots, want none", n)
	}
}

func TestDiagnosticCachesStayBounded(t *testing.T) {
	p := newProxy(io.Discard, Options{Stderr: new(syncBuffer)})
	p.server = &writer{w: io.Discard}
	keepURI := "file:///w/keep.go"
	p.st.setDoc(keepURI, "/w/keep.go", 1, newText([]byte("package keep\n")))
	p.mu.Lock()
	for i := range maxDiagURIs + 2 {
		uri := "file:///w/f" + strconv.Itoa(i) + ".go"
		if i == 0 {
			uri = keepURI
		}
		raw := []byte(`[{"message":"x"}]`)
		p.srvDiags[uri] = serverDiags{raw: raw}
		p.sent[uri] = string(raw)
	}
	p.mu.Unlock()
	extra, err := encode(map[string]any{
		"uri":         "file:///w/extra.go",
		"version":     1,
		"diagnostics": []any{map[string]any{"message": "x"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	p.serverDiagnostics(&message{Method: "textDocument/publishDiagnostics", Params: extra})
	p.mu.Lock()
	n := len(p.srvDiags)
	_, kept := p.srvDiags[keepURI]
	p.mu.Unlock()
	if n > maxDiagURIs {
		t.Fatalf("diagnostic cache holds %d uris, want at most %d", n, maxDiagURIs)
	}
	if !kept {
		t.Fatal("eviction dropped the cache of an open document")
	}
}

func TestOversizedDocumentNotStored(t *testing.T) {
	p := newProxy(io.Discard, Options{Stderr: new(syncBuffer)})
	p.server = &writer{w: io.Discard}
	raw, err := encode(map[string]any{"textDocument": map[string]any{
		"uri":        "file:///w/big.lgo",
		"languageId": "logos",
		"version":    1,
		"text":       strings.Repeat("x", (8<<20)+1),
	}})
	if err != nil {
		t.Fatal(err)
	}
	p.didOpen(&message{Method: "textDocument/didOpen", Params: raw})
	if p.st.open("/w/big.lgo") {
		t.Fatal("didOpen stored a document past the size cap")
	}
}

func TestOversizedBatchReturningWithinLimitKeepsBuffer(t *testing.T) {
	for _, ext := range []string{".lgo", ".go"} {
		t.Run(ext, func(t *testing.T) {
			root := t.TempDir()
			p := initProxy(t, root)
			notify := func(method string, params any) {
				t.Helper()
				raw, err := encode(params)
				if err != nil {
					t.Fatal(err)
				}
				p.clientNotification(t.Context(), &message{Method: method, Params: raw})
			}
			path := filepath.Join(root, "a"+ext)
			uri := pathURI(path)
			notify("textDocument/didOpen", didOpenParams{TextDocument: textDocumentItem{
				URI: uri, LanguageID: "logos", Version: 1, Text: "x",
			}})
			notify("textDocument/didChange", didChangeParams{
				TextDocument: versionedID{URI: uri, Version: 2},
				ContentChanges: []contentChange{
					{Range: &Range{Start: Position{Line: 0, Character: 0}, End: Position{Line: 0, Character: 1}}, Text: strings.Repeat("y", maxDocBytes+1)},
					{Range: &Range{Start: Position{Line: 0, Character: maxDocBytes}, End: Position{Line: 0, Character: maxDocBytes + 1}}, Text: ""},
				},
			})
			p.st.mu.Lock()
			var got string
			var version int
			tracked := false
			if doc := p.st.docs[path]; doc != nil {
				tracked = true
				version = doc.version
				got = string(doc.text.data)
			}
			oversized := p.st.oversized[path] != nil
			p.st.mu.Unlock()
			if !tracked || oversized {
				t.Fatalf("document after batch = tracked %v, oversized %v, want tracked only", tracked, oversized)
			}
			if want := strings.Repeat("y", maxDocBytes); version != 2 || got != want {
				t.Errorf("document after batch = version %d, %d bytes, want version 2 with %d bytes of edited text", version, len(got), len(want))
			}
		})
	}
}

func TestBareCRGoChangeForwardsFullText(t *testing.T) {
	root := t.TempDir()
	p := initProxy(t, root)
	notify := func(method string, params any) {
		t.Helper()
		raw, err := encode(params)
		if err != nil {
			t.Fatal(err)
		}
		p.clientNotification(t.Context(), &message{Method: method, Params: raw})
	}
	drain := func() []*message {
		var out []*message
		for {
			select {
			case m := <-p.toServer:
				out = append(out, m)
			default:
				return out
			}
		}
	}
	lfOffset := func(data []byte, pos Position) int {
		off := 0
		for range pos.Line {
			i := bytes.IndexByte(data[off:], '\n')
			if i < 0 {
				return len(data)
			}
			off += i + 1
		}
		units := 0
		for off < len(data) && units < pos.Character && data[off] != '\n' {
			r, size := utf8.DecodeRune(data[off:])
			units += utf16Len(r)
			off += size
		}
		return off
	}
	path := filepath.Join(root, "a.go")
	uri := pathURI(path)
	const open = "package p;\rvar X = 1"
	const want = "package p;\rvar Y = 2\nvar X = 1"
	notify("textDocument/didOpen", didOpenParams{TextDocument: textDocumentItem{
		URI: uri, LanguageID: "go", Version: 1, Text: open,
	}})
	drain()
	notify("textDocument/didChange", didChangeParams{
		TextDocument:   versionedID{URI: uri, Version: 2},
		ContentChanges: []contentChange{{Range: &Range{Start: Position{Line: 1}, End: Position{Line: 1}}, Text: "var Y = 2\n"}},
	})
	msgs := drain()
	p.st.mu.Lock()
	var got string
	var version int
	if doc := p.st.docs[path]; doc != nil {
		version = doc.version
		got = string(doc.text.data)
	}
	p.st.mu.Unlock()
	if version != 2 || got != want {
		t.Fatalf("proxy document = version %d, %q, want version 2, %q", version, got, want)
	}
	down := []byte(open)
	changes := 0
	for _, m := range msgs {
		if m.Method != "textDocument/didChange" {
			continue
		}
		changes++
		var params didChangeParams
		if err := json.Unmarshal(m.Params, &params); err != nil {
			t.Fatal(err)
		}
		if params.TextDocument.URI != uri || params.TextDocument.Version != 2 {
			t.Fatalf("downstream URI/version = %q/%d, want %q/2", params.TextDocument.URI, params.TextDocument.Version, uri)
		}
		for _, c := range params.ContentChanges {
			if c.Range == nil {
				down = []byte(c.Text)
				continue
			}
			s := lfOffset(down, c.Range.Start)
			e := lfOffset(down, c.Range.End)
			next := make([]byte, 0, len(down)-(e-s)+len(c.Text))
			next = append(next, down[:s]...)
			next = append(next, c.Text...)
			next = append(next, down[e:]...)
			down = next
		}
	}
	if changes != 1 {
		t.Fatalf("downstream didChange count = %d, want 1", changes)
	}
	if string(down) != want {
		t.Errorf("downstream text under LF line indexing = %q, want %q", down, want)
	}
}

func TestOversizedBatchStayingOversizedDiscardsBuffer(t *testing.T) {
	line := strings.Repeat("x", 99) + "\n"
	doc := newText([]byte(strings.Repeat(line, maxDocBytes/100)))
	changes := make([]contentChange, 2000)
	for i := range changes {
		pos := Position{Line: i, Character: 0}
		changes[i] = contentChange{Range: &Range{Start: pos, End: pos}, Text: "0123456789"}
	}
	next, ok := applyChanges(doc, changes)
	if !ok {
		t.Fatal("oversized batch was rejected")
	}
	if next != nil {
		t.Fatalf("document after oversized batch = %d bytes, want discarded", len(next.data))
	}
}

func TestOversizedFullReplacementDiscardedAndShrinkKeepsBuffer(t *testing.T) {
	doc := newText([]byte("package p\n"))
	next, ok := applyChanges(doc, []contentChange{{Text: strings.Repeat("\n", maxDocBytes+1)}})
	if !ok {
		t.Fatal("oversized full replacement was rejected")
	}
	if next != nil {
		t.Fatalf("document after oversized full replacement = %d bytes, want discarded", len(next.data))
	}
	next, ok = applyChanges(doc, []contentChange{
		{Text: strings.Repeat("x", maxDocBytes+1)},
		{Range: &Range{Start: Position{Line: 0, Character: maxDocBytes}, End: Position{Line: 0, Character: maxDocBytes + 1}}, Text: ""},
	})
	if !ok {
		t.Fatal("shrinking batch was rejected")
	}
	if next == nil {
		t.Fatal("document after shrinking batch = discarded, want kept")
	}
	if want := strings.Repeat("x", maxDocBytes); string(next.data) != want {
		t.Errorf("document after shrinking batch = %d bytes, want %d bytes", len(next.data), len(want))
	}
}

func TestLoweringErrorAnswersRequestFailed(t *testing.T) {
	f := newFixture(t, map[string]string{"a/a.lgo": aLgo}, fixtureOptions{})
	f.open("a/a.lgo", 1)
	f.comp.setLowerError(f.path("a"), errLowerBoom)
	m := f.client.callMessage("textDocument/hover", positionParams(f.uri("a/a.lgo"), Position{Line: 5, Character: 3}))
	v, err := decode(m.Error)
	if err != nil {
		t.Fatalf("error payload = %s, want a JSON-RPC error: %v", m.Error, err)
	}
	code, _ := number(v.(map[string]any)["code"])
	if code != codeRequestFailed {
		t.Fatalf("hover over a failed lowering answered code %v, want %d", code, codeRequestFailed)
	}
	if string(m.ID) != "2" {
		t.Fatalf("error reply id = %s, want the request id 2", m.ID)
	}
}

func TestPendingCapRefusesOverflow(t *testing.T) {
	p := newProxy(io.Discard, Options{Stderr: new(syncBuffer), Compiler: newFakeCompiler()})
	p.server = &writer{w: io.Discard}
	for i := range maxPending {
		p.addPending([]byte(strconv.Itoa(i)), pending{method: "textDocument/hover"})
	}
	raw, err := encode(map[string]any{"textDocument": map[string]any{"uri": "file:///w/p.go"}})
	if err != nil {
		t.Fatal(err)
	}
	p.request(t.Context(), &message{ID: []byte("overflow"), Method: "textDocument/hover", Params: raw})
	p.mu.Lock()
	n := len(p.pending)
	p.mu.Unlock()
	if n != maxPending {
		t.Fatalf("pending holds %d requests, want the cap %d", n, maxPending)
	}
	select {
	case m := <-p.toClient:
		v, err := decode(m.Error)
		if err != nil {
			t.Fatalf("error payload = %s, want a JSON-RPC error: %v", m.Error, err)
		}
		code, _ := number(v.(map[string]any)["code"])
		if code != codeRequestFailed || string(m.ID) != "overflow" {
			t.Fatalf("refused request answered id %s code %v, want overflow and %d", m.ID, code, codeRequestFailed)
		}
	default:
		t.Fatal("refused request got no error reply")
	}
}

func TestLateResultOfCanceledRequestIsNotForwarded(t *testing.T) {
	p := newProxy(io.Discard, Options{Stderr: new(syncBuffer), Compiler: newFakeCompiler()})
	p.server = &writer{w: io.Discard}
	p.addPending([]byte("7"), pending{method: "textDocument/definition"})
	p.clientNotification(t.Context(), &message{Method: "$/cancelRequest", Params: []byte(`{"id":7}`)})
	for len(p.toServer) > 0 {
		<-p.toServer
	}
	const lowered = `[{"uri":"file:///w/.logos/a.lgo.go","range":{"start":{"line":9,"character":1},"end":{"line":9,"character":7}}}]`
	p.serverResponse(t.Context(), &message{ID: []byte("7"), Result: []byte(lowered)})
	select {
	case m := <-p.toClient:
		if len(m.Result) != 0 {
			t.Fatalf("client got the untranslated result %s, want a canceled error", m.Result)
		}
		v, err := decode(m.Error)
		if err != nil {
			t.Fatalf("error payload = %s, want a JSON-RPC error: %v", m.Error, err)
		}
		code, _ := number(v.(map[string]any)["code"])
		if code != codeRequestCancelled || string(m.ID) != "7" {
			t.Fatalf("late result answered id %s code %v, want 7 and %d", m.ID, code, codeRequestCancelled)
		}
	default:
		t.Fatal("late result of a canceled request got no reply")
	}
}

func TestSlowFailingLoweringAnswersRequestFailed(t *testing.T) {
	f := newFixture(t, map[string]string{"a/a.lgo": aLgo}, fixtureOptions{})
	f.open("a/a.lgo", 1)
	dir := f.path("a")
	gate := f.comp.setLowerWait(dir)
	f.comp.setLowerError(dir, errLowerBoom)
	ch := make(chan *message, 1)
	go func() {
		ch <- f.client.callMessage("textDocument/hover", positionParams(f.uri("a/a.lgo"), Position{Line: 5, Character: 3}))
	}()
	entered := time.After(waitLimit)
	for {
		inside := false
		for _, c := range f.comp.lowerCalls() {
			if c == dir {
				inside = true
			}
		}
		if inside {
			break
		}
		select {
		case <-entered:
			t.Fatal("the hover never reached the lowering")
		default:
			time.Sleep(time.Millisecond)
		}
	}
	close(gate)
	select {
	case m := <-ch:
		v, err := decode(m.Error)
		if err != nil {
			t.Fatalf("error payload = %s, want a JSON-RPC error: %v", m.Error, err)
		}
		code, _ := number(v.(map[string]any)["code"])
		if code != codeRequestFailed || string(m.ID) != "2" {
			t.Fatalf("failed lowering answered id %s code %v, want 2 and %d", m.ID, code, codeRequestFailed)
		}
	case <-time.After(waitLimit):
		t.Fatal("a killed lowering never answered the request")
	}
}

func TestEditedDocumentDropsDiagnosticsOfTheOldLowering(t *testing.T) {
	// uriPath normalizes separators per platform, so the path keeps its
	// slash spelling in the URI while staying a native path in the maps.
	path := filepath.FromSlash("/w/a/a.lgo")
	uri := pathURI(path)
	low, edits, ok := lowerQuestion([]byte(aLgo))
	if !ok {
		t.Fatal("the fixture does not lower")
	}
	pm, err := newPosMap([]byte(aLgo), low, edits)
	if err != nil {
		t.Fatal(err)
	}
	p := newProxy(io.Discard, Options{Stderr: new(syncBuffer), Compiler: newFakeCompiler()})
	p.st.setDoc(uri, path, 1, newText([]byte(aLgo)))
	lw := &lowered{src: path, virt: virtualPath(path), pm: pm, fresh: true}
	p.mu.Lock()
	p.files[path] = lw
	p.pruneLocked(map[string]bool{path: true})
	p.virt[lw.virt] = &virtDoc{lw: lw, version: 1}
	p.srvDiags[lw.virtURI()] = serverDiags{version: 1, hasVer: true, raw: []byte(`[{"range":{"start":{"line":0,"character":0},"end":{"line":0,"character":7}},"message":"gopls: old"}]`)}
	p.mu.Unlock()
	if _, n := p.diagnosticsParams(uri); n != 1 {
		t.Fatalf("the current lowering published %d diagnostics, want 1", n)
	}
	if !p.st.change(path, 2, []contentChange{{Text: "\n" + aLgo}}) {
		t.Fatal("the edit was refused")
	}
	params, n := p.diagnosticsParams(uri)
	if n != 0 {
		t.Fatalf("version %v published %d diagnostics of the previous lowering, want none", params["version"], n)
	}
}
