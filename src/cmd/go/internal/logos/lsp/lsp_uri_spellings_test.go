// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package lsp

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"

	jsonv2 "encoding/json/v2"
)

func TestProxyURISpellingsShareOneDocument(t *testing.T) {
	f := newFixture(t, map[string]string{"a/a.lgo": aLgo}, fixtureOptions{})
	aPath := f.path("a/a.lgo")
	canonical := f.uri("a/a.lgo")
	localhostURI := "file://localhost" + strings.TrimPrefix(canonical, "file://")
	encodedURI := strings.Replace(canonical, "/a.lgo", "/%61.lgo", 1)
	upperURI := "file://LOCALHOST" + strings.TrimPrefix(canonical, "file://")
	f.open("a/a.lgo", 1)
	edited2 := aLgo + "// v2\n"
	edited3 := aLgo + "// v2\n// v3\n"
	edited4 := aLgo + "// v2\n// v3\n// v4\n"
	f.client.notify("textDocument/didChange", map[string]any{
		"textDocument":   map[string]any{"uri": localhostURI, "version": 2},
		"contentChanges": []any{map[string]any{"text": edited2}},
	})
	f.client.notify("textDocument/didChange", map[string]any{
		"textDocument":   map[string]any{"uri": encodedURI, "version": 3},
		"contentChanges": []any{map[string]any{"text": edited3}},
	})
	f.client.notify("textDocument/didChange", map[string]any{
		"textDocument":   map[string]any{"uri": upperURI, "version": 4},
		"contentChanges": []any{map[string]any{"text": edited4}},
	})
	operand := shift(findPos(t, edited4, "ReadFile(path)?", 0), len("ReadFile("))
	f.client.call("textDocument/hover", positionParams(canonical, operand))
	calls := f.comp.lowerCalls()
	if len(calls) != 1 {
		t.Fatalf("three URI spellings compiled %d times, want the one shared run", len(calls))
	}
	buffers := f.comp.bufferCalls()
	last := buffers[len(buffers)-1]
	if len(last) != 1 {
		t.Fatalf("compile buffers hold %d documents, want the one shared document", len(last))
	}
	if string(last[aPath]) != edited4 {
		t.Errorf("hover text through the canonical spelling missed the version 4 edit through other spellings")
	}
	var got snapshotCountsResult
	if err := jsonv2.Unmarshal(f.client.call("logos/snapshotCounts", map[string]any{}), &got); err != nil {
		t.Fatal(err)
	}
	if want := map[string]int{filepath.Dir(aPath): 1}; !reflect.DeepEqual(got.Dirs, want) || got.DiagCache != 0 {
		t.Fatalf("snapshot counts = %+v, want dirs %v with an empty diagnostic cache", got, want)
	}
}

func TestProxyFileURIMappingRejectsAmbiguity(t *testing.T) {
	root := t.TempDir()
	p := initProxy(t, root)
	dir := filepath.Join(root, "sub")
	base := pathURI(dir)
	for _, ext := range []string{".lgo", ".go"} {
		backslashWant := ""
		if runtime.GOOS != "windows" {
			backslashWant = filepath.Join(root, "sub\\x"+ext)
		}
		for _, tt := range []struct{ suffix, want string }{
			{"/%78" + ext, filepath.Join(dir, "x"+ext)},
			{"/x%20%23" + ext, filepath.Join(dir, "x #"+ext)},
			{"%2fx" + ext, ""},
			{"%5Cx" + ext, backslashWant},
			{"/x" + ext + "?q=1", ""},
			{"/x" + ext + "#frag", ""},
		} {
			if got := p.docPath(base + tt.suffix); got != tt.want {
				t.Errorf("docPath(%q) = %q, want %q", base+tt.suffix, got, tt.want)
			}
		}
	}
}

func TestProxyBackslashDirectoryTracksAndForwards(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("a backslash is a path separator on Windows, not a name character")
	}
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
	forwarded := func(method, uri string) bool {
		found := false
		for {
			select {
			case m := <-p.toServer:
				if m.Method != method {
					continue
				}
				var params struct {
					TextDocument struct {
						URI string `json:"uri"`
					} `json:"textDocument"`
				}
				if err := jsonv2.Unmarshal(m.Params, &params); err == nil && params.TextDocument.URI == uri {
					found = true
				}
			default:
				return found
			}
		}
	}
	path := filepath.Join(root, `back\slash`, "x.go")
	uri := pathURI(path)
	if !strings.Contains(uri, "%5C") {
		t.Fatalf("pathURI(%q) = %q, want a %%5C-encoded backslash", path, uri)
	}
	notify("textDocument/didOpen", didOpenParams{TextDocument: textDocumentItem{
		URI: uri, LanguageID: "go", Version: 1, Text: "package p\n",
	}})
	openForwarded := forwarded("textDocument/didOpen", uri)
	notify("textDocument/didChange", didChangeParams{
		TextDocument:   versionedID{URI: uri, Version: 2},
		ContentChanges: []contentChange{{Text: "package p // edited\n"}},
	})
	changeForwarded := forwarded("textDocument/didChange", uri)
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
	if !tracked || oversized || version != 2 || got != "package p // edited\n" || !openForwarded || !changeForwarded {
		t.Errorf("document in backslash directory = tracked %v, oversized %v, version %d, text %q, forwarded open %v, forwarded change %v, want tracked at version 2 with the edited text, forwarded for %q", tracked, oversized, version, got, openForwarded, changeForwarded, uri)
	}
}

func TestProxyDoesNotForwardForeignLogosNotifications(t *testing.T) {
	f := newFixture(t, map[string]string{"sub/x.lgo": aLgo}, fixtureOptions{})
	outside := pathURI(t.TempDir())
	goURI := outside + "/plain.go"
	notify := func(doc textDocumentItem) {
		f.client.notify("textDocument/didOpen", didOpenParams{TextDocument: doc})
		f.client.notify("textDocument/didChange", didChangeParams{
			TextDocument:   versionedID{URI: doc.URI, Version: 2},
			ContentChanges: []contentChange{{Text: doc.Text + "// edited\n"}},
		})
		id := docParams{TextDocument: docIdentifier{URI: doc.URI}}
		f.client.notify("textDocument/didSave", id)
		f.client.notify("textDocument/didClose", id)
	}
	// Neither foreign nor ambiguous local URIs may fall through to raw forwarding.
	base := f.uri("sub")
	foreign := []string{
		outside + "/notes.txt",
		"untitled:foo.lgo",
		outside + "/foreign.lgo", outside + "/encoded.%6Cgo",
		base + "%2Fx.lgo", base + "/x.lgo?q=1", base + "/x.lgo#frag",
	}
	if runtime.GOOS == "windows" {
		foreign = append(foreign, base+"%5cx.lgo")
	}
	for _, uri := range foreign {
		notify(textDocumentItem{URI: uri, LanguageID: "logos", Version: 1, Text: aLgo})
	}
	notify(textDocumentItem{URI: goURI, LanguageID: "go", Version: 1, Text: "package plain\n"})
	notify(textDocumentItem{URI: "untitled:foo.txt", LanguageID: "plaintext", Version: 1, Text: "notes"})
	f.sync()
	for _, method := range []string{"didOpen", "didChange", "didSave", "didClose"} {
		var uris []string
		for _, params := range f.receivedMethod("textDocument/" + method) {
			doc, _ := params["textDocument"].(map[string]any)
			uri, _ := doc["uri"].(string)
			uris = append(uris, uri)
		}
		if want := []string{goURI, "untitled:foo.txt"}; !reflect.DeepEqual(uris, want) {
			t.Errorf("gopls received %s for %q, want %q", method, uris, want)
		}
	}
}

func TestProxyWorkspaceWithoutLocalFolders(t *testing.T) {
	uri := pathURI(filepath.Join(t.TempDir(), "go.mod"))
	remote := map[string]any{"uri": "https://example.com/project", "name": "remote"}
	for _, tc := range []struct {
		name    string
		initial map[string]any
		add     []any
		forward bool
	}{
		{"rootless", nil, nil, true},
		{"remote root", map[string]any{"rootUri": remote["uri"]}, nil, false},
		{"remote folder", map[string]any{"workspaceFolders": []any{remote}}, nil, false},
		{"remote added", nil, []any{remote}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := newProxy(discardWriter{}, Options{})
			p.server = &writer{w: discardWriter{}}
			p.rememberRoots(tc.initial)
			if tc.add != nil {
				event, err := encode(map[string]any{"event": map[string]any{"added": tc.add}})
				if err != nil {
					t.Fatal(err)
				}
				p.clientNotification(t.Context(), &message{Method: "workspace/didChangeWorkspaceFolders", Params: event})
			}
			docParamsForWorkspace := didOpenParams{TextDocument: textDocumentItem{URI: uri, Version: 1, Text: "module example.com/test\n"}}
			open, err := encode(docParamsForWorkspace)
			if err != nil {
				t.Fatal(err)
			}
			p.clientNotification(t.Context(), &message{Method: "textDocument/didOpen", Params: open})
			var forwarded bool
			for len(p.toServer) != 0 {
				m := <-p.toServer
				if m.Method == "textDocument/didOpen" {
					sameJSON(t, m.Method, m.Params, docParamsForWorkspace)
					forwarded = true
				}
			}
			if forwarded != tc.forward {
				t.Errorf("module open forwarded = %v, want %v", forwarded, tc.forward)
			}
		})
	}
}

func TestProxyAddingRootDoesNotInventOpen(t *testing.T) {
	f := newFixture(t, nil, fixtureOptions{})
	dir := pathURI(t.TempDir())
	uri := dir + "/go.mod"
	id := docParams{TextDocument: docIdentifier{URI: uri}}
	open := didOpenParams{TextDocument: textDocumentItem{URI: uri, Version: 1, Text: "module example.com/demo\n"}}
	f.client.notify("textDocument/didOpen", open)
	f.client.notify("workspace/didChangeWorkspaceFolders", map[string]any{
		"event": map[string]any{"added": []any{map[string]any{"uri": dir, "name": "added"}}, "removed": []any{}},
	})
	f.client.notify("textDocument/didSave", id)
	f.client.notify("textDocument/didClose", id)
	f.client.notify("textDocument/didOpen", open)
	change := didChangeParams{TextDocument: versionedID{URI: uri, Version: 2}, ContentChanges: []contentChange{{Text: "module example.com/new\n"}}}
	f.client.notify("textDocument/didChange", change)
	f.client.notify("textDocument/didSave", id)
	f.client.notify("textDocument/didClose", id)
	f.sync()
	checkModuleSession(t, f.received(), open, change, id)
}

func TestProxyOpenModuleSurvivesRootRemoval(t *testing.T) {
	for _, scope := range []string{"one of two", "last"} {
		t.Run(scope, func(t *testing.T) {
			f := newFixture(t, nil, fixtureOptions{})
			dir := f.uri(".")
			folder := func() []any {
				return []any{map[string]any{"uri": dir, "name": "module"}}
			}
			folders := func(added, removed []any) {
				f.client.notify("workspace/didChangeWorkspaceFolders", map[string]any{
					"event": map[string]any{"added": added, "removed": removed},
				})
			}
			if scope == "one of two" {
				dir = pathURI(t.TempDir())
				folders(folder(), []any{})
			}
			uri := dir + "/go.mod"
			open := didOpenParams{TextDocument: textDocumentItem{URI: uri, LanguageID: "go.mod", Version: 1, Text: "module example.com/a\n"}}
			f.client.notify("textDocument/didOpen", open)
			folders([]any{}, folder())
			change := didChangeParams{TextDocument: versionedID{URI: uri, Version: 2}, ContentChanges: []contentChange{{Text: "module example.com/b\n"}}}
			f.client.notify("textDocument/didChange", change)
			f.client.notify("textDocument/didChange", change)
			id := docParams{TextDocument: docIdentifier{URI: uri}}
			f.client.notify("textDocument/didSave", id)
			f.client.notify("textDocument/didClose", id)
			f.client.notify("textDocument/didOpen", open)
			f.sync()
			checkModuleSession(t, f.received(), open, change, id)
		})
	}
}

func checkModuleSession(t *testing.T, messages []*message, open didOpenParams, change didChangeParams, id docParams) {
	t.Helper()
	want := []string{"didOpen", "didChange", "didSave", "didClose"}
	params := []any{open, change, id, id}
	var got []string
	for _, m := range messages {
		method, ok := strings.CutPrefix(m.Method, "textDocument/")
		if !ok {
			continue
		}
		if len(got) < len(params) {
			sameJSON(t, method, m.Params, params[len(got)])
		}
		got = append(got, method)
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("gopls received %v, want %v", got, want)
	}
}

func TestProxyOutsidePackageUsesNewSibling(t *testing.T) {
	for _, order := range []string{"before request", "after request"} {
		t.Run(order, func(t *testing.T) {
			f := newFixture(t, nil, fixtureOptions{})
			dir := t.TempDir()
			target := filepath.Join(dir, "a.lgo")
			sibling := filepath.Join(dir, "b.lgo")
			const edited = "package a\nconst sibling = 7\n"
			open := func(path, text string) {
				f.client.notify("textDocument/didOpen", didOpenParams{TextDocument: textDocumentItem{
					URI: pathURI(path), LanguageID: "logos", Version: 1, Text: text,
				}})
			}
			hover := func() {
				pos := findPos(t, aLgo, "ReadFile(path)?", 0)
				f.client.call("textDocument/hover", positionParams(pathURI(target), pos))
				f.sync()
			}
			open(target, aLgo)
			if order == "after request" {
				hover()
			}
			open(sibling, edited)
			id := docParams{TextDocument: docIdentifier{URI: pathURI(sibling)}}
			f.client.notify("textDocument/didSave", id)
			f.client.call("workspace/symbol", map[string]any{"query": "sibling"})
			for _, input := range f.comp.bufferCalls() {
				if _, ok := input[sibling]; ok {
					t.Fatal("unsolicited save activated an outside buffer")
				}
			}
			hover()
			calls := f.comp.bufferCalls()
			if len(calls) == 0 {
				t.Fatal("no compilation for the requested outside package")
			}
			last := calls[len(calls)-1]
			if string(last[target]) != aLgo || string(last[sibling]) != edited {
				t.Errorf("last compilation did not receive both open buffers: %v", last)
			}
			f.client.notify("textDocument/didClose", id)
			hover()
			closed := f.comp.bufferCalls()
			last = closed[len(closed)-1]
			if _, stale := last[sibling]; stale || string(last[target]) != aLgo {
				t.Error("hover kept closed edits or dropped the open file")
			}
		})
	}
}

func TestProxyPathlessSymbolConsumesOutsideSiblingThenCloseDropsIt(t *testing.T) {
	f := newFixture(t, nil, fixtureOptions{})
	dir := t.TempDir()
	target := filepath.Join(dir, "a.lgo")
	sibling := filepath.Join(dir, "b.lgo")
	const siblingText = "package a\nconst sibling = 7\n"
	const targetEdited = aLgo + "// a-edit\n"
	open := func(path, text string) {
		f.client.notify("textDocument/didOpen", didOpenParams{TextDocument: textDocumentItem{
			URI: pathURI(path), LanguageID: "logos", Version: 1, Text: text,
		}})
	}
	hoverTarget := func(text string) {
		pos := findPos(t, text, "ReadFile(path)?", 0)
		f.client.call("textDocument/hover", positionParams(pathURI(target), pos))
		f.sync()
	}

	open(target, aLgo)
	hoverTarget(aLgo)
	calls := f.comp.bufferCalls()
	if len(calls) == 0 {
		t.Fatal("hover activating a.lgo compiled nothing")
	}
	if got := string(calls[len(calls)-1][target]); got != aLgo {
		t.Errorf("activation compilation saw a.lgo %q, want %q", got, aLgo)
	}
	if _, ok := calls[len(calls)-1][sibling]; ok {
		t.Error("activation compilation saw the sibling before it opened")
	}
	activated := len(calls)

	open(sibling, siblingText)
	f.sync()
	if got := len(f.comp.bufferCalls()); got != activated {
		t.Errorf("opening the sibling caused %d compilations, want none (no unsolicited activation)", got-activated)
	}

	f.client.notify("textDocument/didChange", didChangeParams{
		TextDocument:   versionedID{URI: pathURI(target), Version: 2},
		ContentChanges: []contentChange{{Text: targetEdited}},
	})
	f.client.call("workspace/symbol", map[string]any{"query": "sibling"})
	calls = f.comp.bufferCalls()
	if len(calls) <= activated {
		t.Fatal("pathless workspace/symbol compiled nothing for the edited a.lgo")
	}
	consumedCount := len(calls)
	if string(calls[consumedCount-1][target]) != targetEdited {
		t.Errorf("pathless compilation saw a.lgo %q, want the edit %q", calls[consumedCount-1][target], targetEdited)
	}
	if string(calls[consumedCount-1][sibling]) != siblingText {
		t.Fatalf("pathless compilation did not consume the unpromoted sibling: %v", calls[consumedCount-1])
	}

	f.client.notify("textDocument/didClose", docParams{TextDocument: docIdentifier{URI: pathURI(sibling)}})
	hoverTarget(targetEdited)
	calls = f.comp.bufferCalls()
	if len(calls) <= consumedCount {
		t.Fatalf("hover after closing the sibling reused the consumed compilation %v, want a fresh one without it", calls[consumedCount-1])
	}
	for i, input := range calls[consumedCount:] {
		if stale, ok := input[sibling]; ok {
			t.Errorf("compilation %d after the sibling close reused its unsaved text %q", consumedCount+i, stale)
		}
		if got := string(input[target]); got != targetEdited {
			t.Errorf("compilation %d after the sibling close saw a.lgo %q, want the edit %q", consumedCount+i, got, targetEdited)
		}
	}
}

func TestProxyOutsideDependencyEdits(t *testing.T) {
	depDir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	const depDisk = "package dep\n\nfunc Thing() int { return 1 }\n"
	depPath := filepath.Join(depDir, "dep.lgo")
	if err := os.WriteFile(depPath, []byte(depDisk), 0o666); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(depDir, "go.mod"), []byte("module example.com/dep\n\ngo 1.27\n"), 0o666); err != nil {
		t.Fatal(err)
	}
	unrelatedDir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	unrelatedPath := filepath.Join(unrelatedDir, "unrelated.lgo")
	const unrelatedText = "package unrelated\n\nfunc Other() int { return 2 }\n"
	if err := os.WriteFile(unrelatedPath, []byte(unrelatedText), 0o666); err != nil {
		t.Fatal(err)
	}
	const importer = "package app\n\nimport (\n\t\"os\"\n\n\t\"example.com/dep\"\n)\n\nvar _ = dep.Thing\n\nfunc Read(path string) (string, error) {\n\tdata := os.ReadFile(path)?\n\treturn string(data), nil\n}\n"
	rec := new(hintsRecorder)
	f := newFixture(t, map[string]string{
		"go.mod":  "module example.com/app\n\ngo 1.27\n\nrequire example.com/dep v0.0.0\n\nreplace example.com/dep => " + depDir + "\n",
		"app.lgo": importer,
	}, fixtureOptions{
		Tune: func(f *fixture, o *Options) {
			f.comp.setClosure(f.root, depDir)
			o.Hints = rec.serve
			o.HintsJSON = rec.run
		},
	})
	importerPath := f.path("app.lgo")
	depURI := pathURI(depPath)
	unrelatedURI := pathURI(unrelatedPath)
	importerCompiles := func() []map[string][]byte {
		dirs := f.comp.lowerCalls()
		buffers := f.comp.bufferCalls()
		if len(dirs) != len(buffers) {
			t.Fatalf("recorded %d compilation dirs and %d buffer sets", len(dirs), len(buffers))
		}
		var out []map[string][]byte
		for i, dir := range dirs {
			if dir == f.root {
				out = append(out, buffers[i])
			}
		}
		return out
	}
	hoverImporter := func() {
		operand := shift(findPos(t, importer, "ReadFile(path)?", 0), len("ReadFile("))
		f.client.call("textDocument/hover", positionParams(f.uri("app.lgo"), operand))
	}
	checkUnrelated := func() {
		t.Helper()
		for _, dir := range f.comp.lowerCalls() {
			if dir == unrelatedDir {
				t.Errorf("unrelated outside open triggered a compilation of %s", unrelatedDir)
			}
		}
		for _, m := range f.received() {
			if strings.Contains(string(m.Params), unrelatedURI) {
				t.Errorf("gopls received unrelated outside document %s: %s", m.Method, m.Params)
			}
		}
	}

	hintRuns := 0
	checkHints := func(wantDep string, wantDepPresent bool) {
		t.Helper()
		runs, calls := rec.snapshot()
		hintRuns++
		if runs != hintRuns {
			t.Fatalf("hints runner ran %d times, want %d after the importer hover", runs, hintRuns)
		}
		if len(calls) != runs || calls[len(calls)-1].method != "textDocument/hover" {
			t.Fatalf("hints hook calls = %+v, want one hover call per hints run", calls)
		}
		rec.mu.Lock()
		recorded := rec.buffers[len(rec.buffers)-1]
		buffers := make(map[string][]byte, len(recorded))
		for path, data := range recorded {
			buffers[path] = append([]byte(nil), data...)
		}
		rec.mu.Unlock()
		if got := string(buffers[importerPath]); got != importer {
			t.Errorf("hints for the importer hover saw importer %q, want %q", got, importer)
		}
		if wantDepPresent {
			if got := string(buffers[depPath]); got != wantDep {
				t.Errorf("hints for the importer hover saw dependency %q, want %q", got, wantDep)
			}
		} else if edited, ok := buffers[depPath]; ok {
			t.Errorf("hints for the importer hover after dependency close still carried unsaved buffer %q, want no dependency buffer", edited)
		}
	}

	// Control: an unrelated outside open compiles nothing and reaches no server.
	f.client.notify("textDocument/didOpen", didOpenParams{TextDocument: textDocumentItem{
		URI: unrelatedURI, LanguageID: "logos", Version: 1, Text: unrelatedText,
	}})
	f.sync()
	if got := f.comp.lowerCalls(); len(got) != 0 {
		t.Errorf("unrelated outside open triggered compilations %v, want none", got)
	}
	checkUnrelated()

	f.open("app.lgo", 1)
	f.client.notify("textDocument/didOpen", didOpenParams{TextDocument: textDocumentItem{
		URI: depURI, LanguageID: "logos", Version: 1, Text: depDisk,
	}})
	depEdited1 := depDisk + "// edit1\n"
	f.client.notify("textDocument/didChange", didChangeParams{
		TextDocument:   versionedID{URI: depURI, Version: 2},
		ContentChanges: []contentChange{{Text: depEdited1}},
	})
	hoverImporter()
	compiles := importerCompiles()
	if len(compiles) == 0 {
		t.Fatal("importer hover triggered no compilation")
	}
	if got := string(compiles[0][depPath]); got != depEdited1 {
		t.Errorf("first importer compilation saw dependency %q, want unsaved edit %q", got, depEdited1)
	}
	if got := string(compiles[0][importerPath]); got != importer {
		t.Errorf("first importer compilation saw importer %q, want %q", got, importer)
	}
	f.sync()
	checkUnrelated()
	compiled := len(importerCompiles())
	checkHints(depEdited1, true)

	depEdited2 := depDisk + "// edit2\n"
	f.client.notify("textDocument/didChange", didChangeParams{
		TextDocument:   versionedID{URI: depURI, Version: 3},
		ContentChanges: []contentChange{{Text: depEdited2}},
	})
	hoverImporter()
	compiles = importerCompiles()
	if len(compiles) <= compiled {
		t.Fatalf("second dependency edit did not invalidate the importer: %d compilations before and after", compiled)
	}
	if got := string(compiles[len(compiles)-1][depPath]); got != depEdited2 {
		t.Errorf("importer compilation after second edit saw dependency %q, want unsaved edit %q", got, depEdited2)
	}
	checkHints(depEdited2, true)

	f.client.notify("textDocument/didClose", docParams{TextDocument: docIdentifier{URI: depURI}})
	hoverImporter()
	compiles = importerCompiles()
	if len(compiles) == 0 {
		t.Fatal("no importer compilation after dependency close")
	}
	last := compiles[len(compiles)-1]
	if edited, ok := last[depPath]; ok {
		t.Errorf("importer compilation after dependency close still carried unsaved buffer %q, want the disk dependency", edited)
	}
	if got := string(last[importerPath]); got != importer {
		t.Errorf("importer compilation after dependency close saw importer %q, want %q", got, importer)
	}
	checkHints("", false)
}

func TestProxyOutsideLogosOversizedOpenRecovery(t *testing.T) {
	f := newFixture(t, nil, fixtureOptions{})
	path := filepath.Join(t.TempDir(), "outside.lgo")
	if err := os.WriteFile(path, []byte("package a\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	uri := pathURI(path)
	f.client.notify("textDocument/didOpen", didOpenParams{TextDocument: textDocumentItem{
		URI: uri, LanguageID: "logos", Version: 5, Text: strings.Repeat("x", maxDocBytes+1),
	}})
	for _, version := range []int{6, 5} {
		text := "package stale\n"
		if version == 6 {
			text = aLgo
		}
		f.client.notify("textDocument/didChange", didChangeParams{
			TextDocument:   versionedID{URI: uri, Version: version},
			ContentChanges: []contentChange{{Text: text}},
		})
	}
	pos := findPos(t, aLgo, "ReadFile(path)?", 0)
	f.client.call("textDocument/hover", positionParams(uri, pos))
	f.sync()
	if calls := f.comp.bufferCalls(); len(calls) != 1 || len(calls[0]) != 1 || string(calls[0][path]) != aLgo {
		t.Fatal("hover did not compile just the bounded replacement")
	}
	for _, method := range []string{"textDocument/didOpen", "textDocument/hover"} {
		msgs := f.receivedMethod(method)
		if len(msgs) != 1 {
			t.Fatalf("gopls received %d %s messages, want one", len(msgs), method)
		}
		doc, _ := msgs[0]["textDocument"].(map[string]any)
		if doc["uri"] != pathURI(virtualPath(path)) {
			t.Errorf("gopls received %s for %v, want the recovered virtual document", method, doc["uri"])
		}
	}
}

func TestProxyWatchedFilesFilterAndInvalidate(t *testing.T) {
	f := newFixture(t, map[string]string{"a/a.lgo": aLgo}, fixtureOptions{})
	f.open("a/a.lgo", 1)
	uri := f.uri("a/a.lgo")
	hover := positionParams(uri, findPos(t, aLgo, "ReadFile(path)?", 0))
	f.client.call("textDocument/hover", hover)
	if got := len(f.comp.lowerCalls()); got != 1 {
		t.Fatalf("initial hover compiled %d times, want one", got)
	}

	const method = "workspace/didChangeWatchedFiles"
	encoded := f.uri("a") + "/a.%6Cgo"
	// Only a filtered event can invalidate this already clean lowering.
	f.client.notify(method, map[string]any{"changes": []any{map[string]any{"uri": encoded, "type": 2}}})
	f.client.call("textDocument/hover", hover)
	if got := len(f.comp.lowerCalls()); got != 2 {
		t.Errorf("after encoded .lgo change got %d lowerings, want two", got)
	}

	goEvent := map[string]any{"uri": f.uri("b/b.go"), "type": 1}
	modEvent := map[string]any{"uri": f.uri("go.mod"), "type": 3}
	outsideMod := map[string]any{"uri": pathURI(filepath.Join(t.TempDir(), "go.mod")), "type": 2}
	f.client.notify(method, map[string]any{"changes": []any{
		map[string]any{"uri": uri, "type": 2},
		goEvent,
		map[string]any{"uri": encoded, "type": 2},
		map[string]any{"uri": "untitled:notes.lgo", "type": 1},
		map[string]any{"uri": f.uri("a") + "%2Fother.go", "type": 2},
		map[string]any{"uri": f.uri("b/b.go") + "?rev=1", "type": 3},
		modEvent,
		outsideMod,
	}})
	f.sync()
	var count int
	for _, m := range f.received() {
		if m.Method == method {
			count++
			sameJSON(t, method, m.Params, map[string]any{"changes": []any{goEvent, modEvent, outsideMod}})
		}
	}
	if count != 1 {
		t.Errorf("gopls received %d watched-file batches, want one", count)
	}
}

func TestProxyOversizedGoBatchRejectsPastEnd(t *testing.T) {
	f := newFixture(t, map[string]string{"p/p.go": "package p\n"}, fixtureOptions{})
	uri := f.uri("p/p.go")
	f.client.notify("textDocument/didOpen", didOpenParams{TextDocument: textDocumentItem{
		URI: uri, LanguageID: "go", Version: 1, Text: "package p\n",
	}})
	id := versionedID{URI: uri, Version: 2}
	// Line 1 exists in the old document but not in the replacement.
	past := Position{Line: 1}
	f.client.notify("textDocument/didChange", didChangeParams{
		TextDocument: id,
		ContentChanges: []contentChange{
			{Text: strings.Repeat("x", maxDocBytes+1)},
			{Range: &Range{Start: past, End: past}, Text: "invalid"},
		},
	})
	retry := didChangeParams{
		TextDocument:   id,
		ContentChanges: []contentChange{{Range: &Range{Start: past, End: past}, Text: "// retry\n"}},
	}
	f.client.notify("textDocument/didChange", retry)
	f.sync()
	var count int
	for _, m := range f.received() {
		if m.Method != "textDocument/didChange" {
			continue
		}
		count++
		var got didChangeParams
		if err := jsonv2.Unmarshal(m.Params, &got); err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(got, retry) {
			t.Errorf("gopls received version %d with %d edits, want only the valid retry", got.TextDocument.Version, len(got.ContentChanges))
		}
	}
	if count != 1 {
		t.Errorf("gopls received %d changes, want one valid retry", count)
	}
}

func TestOutsideGoVersionSurvivesTextLimit(t *testing.T) {
	p := initProxy(t, t.TempDir())
	path := filepath.Join(t.TempDir(), "outside.go")
	uri := pathURI(path)
	full := strings.Repeat("x", maxDocBytes+1)
	notify := func(method string, params any) {
		t.Helper()
		raw, err := encode(params)
		if err != nil {
			t.Fatal(err)
		}
		p.clientNotification(t.Context(), &message{Method: method, Params: raw})
	}
	check := func(version int, want string) {
		t.Helper()
		doc := p.outside[path]
		if doc == nil || doc.version != version || (doc.text == nil) != (want == "") {
			t.Fatalf("expected version %d, retained text = %v", version, want != "")
		}
		if doc.text != nil && string(doc.text.data) != want {
			t.Fatal("a rejected change replaced the last bounded text")
		}
	}
	notify("textDocument/didOpen", didOpenParams{TextDocument: textDocumentItem{URI: uri, LanguageID: "go", Version: 2, Text: full}})
	check(2, "")
	edit := func(version int, change contentChange) {
		notify("textDocument/didChange", didChangeParams{TextDocument: versionedID{URI: uri, Version: version}, ContentChanges: []contentChange{change}})
	}
	insert := contentChange{Range: &Range{}, Text: "still oversized"}
	edit(3, insert)
	edit(2, contentChange{Text: "stale"})
	edit(4, contentChange{Range: &Range{Start: Position{Character: 2}, End: Position{Character: 1}}})
	check(3, "")
	edit(4, contentChange{Text: "package p"})
	check(4, "package p")
	edit(5, contentChange{Range: &Range{}, Text: full})
	check(5, "")
	var versions []int
	for len(p.toServer) != 0 {
		m := <-p.toServer
		if m.Method != "textDocument/didChange" {
			continue
		}
		var params didChangeParams
		if err := jsonv2.Unmarshal(m.Params, &params); err != nil {
			t.Fatal(err)
		}
		versions = append(versions, params.TextDocument.Version)
	}
	if !reflect.DeepEqual(versions, []int{3, 4, 5}) {
		t.Fatalf("gopls received versions %v, want the newer valid changes only", versions)
	}
}

func TestProxyOutsideWorkspaceGoVersions(t *testing.T) {
	f := newFixture(t, map[string]string{"sub/x.lgo": aLgo}, fixtureOptions{})
	uri := pathURI(filepath.Join(t.TempDir(), "plain.go"))
	f.client.notify("textDocument/didOpen", didOpenParams{TextDocument: textDocumentItem{
		URI: uri, LanguageID: "go", Version: 1, Text: "package plain\n",
	}})
	for _, version := range []int{3, 2, 3, 4} {
		f.client.notify("textDocument/didChange", didChangeParams{
			TextDocument:   versionedID{URI: uri, Version: version},
			ContentChanges: []contentChange{{Text: "package plain\n// edited\n"}},
		})
	}
	f.sync()

	var versions []int
	for _, m := range f.received() {
		if m.Method != "textDocument/didChange" {
			continue
		}
		var params didChangeParams
		if err := jsonv2.Unmarshal(m.Params, &params); err != nil {
			t.Fatal(err)
		}
		if params.TextDocument.URI == uri {
			versions = append(versions, params.TextDocument.Version)
		}
	}
	if want := []int{3, 4}; !reflect.DeepEqual(versions, want) {
		t.Errorf("gopls received didChange versions %v for %q, want %v", versions, uri, want)
	}
}

func TestProxyUntrackedGoChangesAreAtomic(t *testing.T) {
	for _, tc := range []struct{ name, uri string }{
		{"outside", pathURI(filepath.Join(t.TempDir(), "plain.go"))},
		{"opaque", "untitled:plain.go"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := newFixture(t, map[string]string{"sub/x.lgo": aLgo}, fixtureOptions{})
			open := didOpenParams{TextDocument: textDocumentItem{
				URI: tc.uri, LanguageID: "go", Version: 1, Text: "package plain\n//𝄞x\n",
			}}
			f.client.notify("textDocument/didOpen", open)

			// The clef occupies UTF-16 columns [2,4); the last letter is [4,5).
			edit := func(start, end int, text string) contentChange {
				return contentChange{Range: &Range{Start: Position{1, start}, End: Position{1, end}}, Text: text}
			}
			var want []didChangeParams
			for i, bad := range [][]contentChange{
				{edit(5, 4, "inverted")},
				{edit(3, 4, "split")},
				{edit(4, 5, ""), edit(4, 5, "past shortened line")},
			} {
				id := versionedID{URI: tc.uri, Version: i + 2}
				f.client.notify("textDocument/didChange", didChangeParams{TextDocument: id, ContentChanges: bad})
				// A partially committed deletion would make this retry out of bounds.
				valid := didChangeParams{
					TextDocument:   id,
					ContentChanges: []contentChange{edit(4, 5, string('a'+rune(i)))},
				}
				f.client.notify("textDocument/didChange", valid)
				want = append(want, valid)
			}
			f.sync()

			var opens, changes int
			for _, m := range f.received() {
				switch m.Method {
				case "textDocument/didOpen":
					opens++
					sameJSON(t, "didOpen", m.Params, open)
				case "textDocument/didChange":
					if changes >= len(want) {
						t.Fatalf("unexpected extra didChange: %s", m.Params)
					}
					sameJSON(t, "didChange", m.Params, want[changes])
					changes++
				}
			}
			if opens != 1 || changes != len(want) {
				t.Errorf("gopls received %d opens and %d changes, want one open and %d valid retries", opens, changes, len(want))
			}
		})
	}
}

func TestProxyKeepsRealGoSiblingUnshadowed(t *testing.T) {
	const realGo = "package a\n\nfunc Sibling() int { return 42 }\n"
	for _, tt := range []struct{ name, goFile string }{
		{"distinct", "a/plain.go"},
		{"same stem", "a/a.go"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			f := newFixture(t, map[string]string{tt.goFile: realGo, "a/a.lgo": aLgo}, fixtureOptions{})
			f.client.notify("textDocument/didOpen", didOpenParams{TextDocument: textDocumentItem{
				URI: f.uri(tt.goFile), LanguageID: "go", Version: 1, Text: realGo,
			}})
			f.open("a/a.lgo", 1)
			f.sync()
			f.client.notify("textDocument/didChange", didChangeParams{
				TextDocument:   versionedID{URI: f.uri("a/a.lgo"), Version: 2},
				ContentChanges: []contentChange{{Text: aLgo + "// edited\n"}},
			})
			f.sync()

			realOpens := 0
			var virtual string
			var edited bool
			for _, m := range f.received() {
				if m.Method != "textDocument/didOpen" && m.Method != "textDocument/didChange" {
					continue
				}
				var params struct {
					TextDocument   textDocumentItem `json:"textDocument"`
					ContentChanges []contentChange  `json:"contentChanges"`
				}
				if err := jsonv2.Unmarshal(m.Params, &params); err != nil {
					t.Fatal(err)
				}
				doc := params.TextDocument
				path, err := uriPath(doc.URI)
				if err != nil {
					t.Fatal(err)
				}
				if path == f.path(tt.goFile) {
					if m.Method != "textDocument/didOpen" || doc.Text != realGo {
						t.Errorf("lowering overwrote the real Go sibling: %s %s", m.Method, m.Params)
					} else {
						realOpens++
					}
					continue
				}
				text := doc.Text
				if m.Method == "textDocument/didOpen" {
					virtual = path
				} else {
					if path != virtual || len(params.ContentChanges) != 1 {
						t.Fatalf("unexpected edit for virtual document %q: %s", virtual, m.Params)
					}
					text = params.ContentChanges[0].Text
					edited = strings.Contains(text, "// edited")
				}
				if isLogosPath(path) || !strings.Contains(text, "os.ReadFile(path)") || strings.Contains(text, "ReadFile(path)?") {
					t.Errorf("gopls received %s for %q without valid lowering: %q", m.Method, doc.URI, text)
				}
			}
			if realOpens != 1 {
				t.Errorf("gopls received %d opens with the real Go source, want 1", realOpens)
			}
			if !edited {
				t.Error("gopls did not receive the edited lowering alongside the real Go document")
			}
		})
	}
}

func TestProxyUntrackedOutsideGoSiblingNotShadowed(t *testing.T) {
	f := newFixture(t, map[string]string{"sub/x.lgo": aLgo}, fixtureOptions{})
	outside, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	lgoPath := filepath.Join(outside, "a.lgo")
	siblingGoPath := filepath.Join(outside, "a.go")
	virtPath := virtualPath(lgoPath)
	if err := os.WriteFile(lgoPath, []byte(aLgo), 0o644); err != nil {
		t.Fatal(err)
	}
	lgoURI := pathURI(lgoPath)
	userGoURI := pathURI(siblingGoPath)
	const userGo = "package a\n\nfunc UserSibling() int { return 42 }\n"

	inspectSibling := func() (userOpens, siblingOpens, siblingChanges, virtOpens, virtChanges int, lastVirtText string) {
		for _, m := range f.received() {
			if m.Method != "textDocument/didOpen" && m.Method != "textDocument/didChange" {
				continue
			}
			var params struct {
				TextDocument   textDocumentItem `json:"textDocument"`
				ContentChanges []contentChange  `json:"contentChanges"`
			}
			if err := jsonv2.Unmarshal(m.Params, &params); err != nil {
				t.Fatal(err)
			}
			path, err := uriPath(params.TextDocument.URI)
			if err != nil {
				t.Fatal(err)
			}
			if path == virtPath {
				if m.Method == "textDocument/didOpen" {
					virtOpens++
					lastVirtText = params.TextDocument.Text
				} else {
					virtChanges++
				}
				continue
			}
			if path != siblingGoPath {
				continue
			}
			if m.Method == "textDocument/didOpen" {
				siblingOpens++
				if params.TextDocument.Text == userGo {
					userOpens++
				}
			} else {
				siblingChanges++
			}
		}
		return userOpens, siblingOpens, siblingChanges, virtOpens, virtChanges, lastVirtText
	}

	// Open the user's unsaved Go sibling first, then the Logos document
	// outside the workspace, and hover over it to trigger its lowering.
	f.client.notify("textDocument/didOpen", didOpenParams{TextDocument: textDocumentItem{
		URI: userGoURI, LanguageID: "go", Version: 1, Text: userGo,
	}})
	f.client.notify("textDocument/didOpen", didOpenParams{TextDocument: textDocumentItem{
		URI: lgoURI, LanguageID: "logos", Version: 1, Text: aLgo,
	}})
	operand := shift(findPos(t, aLgo, "ReadFile(path)?", 0), len("ReadFile("))
	f.client.call("textDocument/hover", positionParams(lgoURI, operand))
	f.sync()

	userOpens, siblingOpens, siblingChanges, virtOpens, virtChanges, lastVirtText := inspectSibling()
	if siblingOpens != 1 || userOpens != 1 {
		t.Fatalf("gopls received %d opens (%d with the user text) at %q, want exactly one user open", siblingOpens, userOpens, userGoURI)
	}
	if siblingChanges != 0 {
		t.Fatalf("gopls received %d changes at the user Go URI %q, want none overwriting the user document", siblingChanges, userGoURI)
	}
	if virtOpens != 1 || virtChanges != 0 {
		t.Fatalf("gopls received %d opens and %d changes at the virtual URI %q, want exactly one open and no changes", virtOpens, virtChanges, pathURI(virtPath))
	}
	if !strings.Contains(lastVirtText, "os.ReadFile(path)") || strings.Contains(lastVirtText, "ReadFile(path)?") {
		t.Errorf("last open at the virtual URI %q did not receive the lowered text: %q", pathURI(virtPath), lastVirtText)
	}

	f.client.notify("textDocument/didClose", docParams{TextDocument: docIdentifier{URI: userGoURI}})
	f.client.call("textDocument/hover", positionParams(lgoURI, operand))
	f.sync()

	userOpens, siblingOpens, siblingChanges, virtOpens, virtChanges, lastVirtText = inspectSibling()
	if userOpens != 1 {
		t.Errorf("gopls received %d opens with the user Go text, want 1", userOpens)
	}
	if siblingOpens != 1 {
		t.Fatalf("gopls received %d opens at the sibling Go URI %q, want only the user open ever at the sibling URI", siblingOpens, userGoURI)
	}
	if siblingChanges != 0 {
		t.Fatalf("gopls received %d changes at the user Go URI %q, want none overwriting the user document", siblingChanges, userGoURI)
	}
	if virtOpens != 1 || virtChanges != 0 {
		t.Fatalf("gopls received %d opens and %d changes at the virtual URI %q, want the virtual document opened once and never restored", virtOpens, virtChanges, pathURI(virtPath))
	}
	if !strings.Contains(lastVirtText, "os.ReadFile(path)") || strings.Contains(lastVirtText, "ReadFile(path)?") {
		t.Errorf("last open at the virtual URI %q did not receive the lowered text: %q", pathURI(virtPath), lastVirtText)
	}
}

func TestProxyOutsideDiskSiblingNotShadowed(t *testing.T) {
	const userGo = "package a\n\nfunc UserB() int { return 42 }\n"
	const bLgo = `package a

import "os"

func ReadB(path string) (string, error) {
	data := os.ReadFile(path)?
	return string(data), nil
}
`
	outside, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	aPath := filepath.Join(outside, "a.lgo")
	bPath := filepath.Join(outside, "b.lgo")
	bGoPath := filepath.Join(outside, "b.go")
	if _, err := os.Lstat(bGoPath); !os.IsNotExist(err) {
		t.Fatalf("user Go sibling %q exists on disk (err=%v), want it nonexistent", bGoPath, err)
	}
	for path, content := range map[string]string{aPath: aLgo, bPath: bLgo} {
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	aURI := pathURI(aPath)
	bURI := pathURI(bPath)
	bGoURI := pathURI(bGoPath)
	virtBPath := virtualPath(bPath)
	virtBURI := pathURI(virtBPath)

	lowB, _, ok := lowerQuestion([]byte(bLgo))
	if !ok {
		t.Fatal("lowering b.lgo failed")
	}
	lowRange := span(findPos(t, string(lowB), "ReadB", 0), len("ReadB"))
	wantRange := span(findPos(t, bLgo, "ReadB", 0), len("ReadB"))

	f := newFixture(t, map[string]string{"sub/x.lgo": aLgo}, fixtureOptions{
		Script: func(root string) fakeScript {
			return fakeScript{
				Responses: map[string]json.RawMessage{
					"textDocument/definition": toJSON(t, []any{
						map[string]any{"uri": virtBURI, "range": lowRange},
					}),
				},
			}
		},
	})

	inspectB := func() (userOpens, opens, changes, virtOpens, virtChanges int, lastVirt string) {
		for _, m := range f.received() {
			if m.Method != "textDocument/didOpen" && m.Method != "textDocument/didChange" {
				continue
			}
			var params struct {
				TextDocument   textDocumentItem `json:"textDocument"`
				ContentChanges []contentChange  `json:"contentChanges"`
			}
			if err := jsonv2.Unmarshal(m.Params, &params); err != nil {
				t.Fatal(err)
			}
			path, err := uriPath(params.TextDocument.URI)
			if err != nil {
				t.Fatal(err)
			}
			if path == virtBPath {
				if m.Method == "textDocument/didOpen" {
					virtOpens++
					lastVirt = params.TextDocument.Text
				} else {
					virtChanges++
				}
				continue
			}
			if path != bGoPath {
				continue
			}
			if m.Method == "textDocument/didOpen" {
				opens++
				if params.TextDocument.Text == userGo {
					userOpens++
				}
			} else {
				changes++
			}
		}
		return userOpens, opens, changes, virtOpens, virtChanges, lastVirt
	}

	f.client.notify("textDocument/didOpen", didOpenParams{TextDocument: textDocumentItem{
		URI: bGoURI, LanguageID: "go", Version: 1, Text: userGo,
	}})
	f.client.notify("textDocument/didOpen", didOpenParams{TextDocument: textDocumentItem{
		URI: aURI, LanguageID: "logos", Version: 1, Text: aLgo,
	}})
	operand := shift(findPos(t, aLgo, "ReadFile(path)?", 0), len("ReadFile("))
	f.client.call("textDocument/hover", positionParams(aURI, operand))
	f.sync()

	userOpens, opens, changes, virtOpens, virtChanges, lastVirt := inspectB()
	if opens != 1 || userOpens != 1 {
		t.Fatalf("while b.go was reserved gopls received %d opens (%d with the user text) at %q, want exactly one user open", opens, userOpens, bGoURI)
	}
	if changes != 0 {
		t.Fatalf("virtual lowering overwrote the reserved b.go: %d changes", changes)
	}
	if virtOpens != 1 || virtChanges != 0 {
		t.Fatalf("gopls received %d opens and %d changes at the virtual URI %q, want exactly one open and no changes", virtOpens, virtChanges, virtBURI)
	}
	if !strings.Contains(lastVirt, "func ReadB") || !strings.Contains(lastVirt, "os.ReadFile(path)") || strings.Contains(lastVirt, "ReadFile(path)?") {
		t.Errorf("open at the virtual URI %q is not the b.lgo lowering: %q", virtBURI, lastVirt)
	}

	f.client.notify("textDocument/didClose", docParams{TextDocument: docIdentifier{URI: bGoURI}})
	f.client.call("textDocument/hover", positionParams(aURI, operand))
	f.sync()

	userOpens, opens, changes, virtOpens, virtChanges, lastVirt = inspectB()
	if opens != 1 || userOpens != 1 {
		t.Fatalf("gopls received %d opens (%d with the user text) at %q, want only the user open ever at %q", opens, userOpens, bGoURI, bGoURI)
	}
	if changes != 0 {
		t.Fatalf("gopls received %d changes at the user Go URI %q, want none overwriting the user document", changes, bGoURI)
	}
	if virtOpens != 1 || virtChanges != 0 {
		t.Fatalf("gopls received %d opens and %d changes at the virtual URI %q, want the virtual document opened once, never restored", virtOpens, virtChanges, virtBURI)
	}
	if !strings.Contains(lastVirt, "func ReadB") || !strings.Contains(lastVirt, "os.ReadFile(path)") || strings.Contains(lastVirt, "ReadFile(path)?") {
		t.Errorf("open at the virtual URI %q is not the b.lgo lowering: %q", virtBURI, lastVirt)
	}
	res := f.client.call("textDocument/definition", positionParams(aURI, operand))
	sameJSON(t, "definition through the virtual sibling", res, []any{
		map[string]any{"uri": bURI, "range": wantRange},
	})
}
