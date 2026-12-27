// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package lsp

import (
	"context"
	"encoding/json"
	"internal/testenv"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
)

type retryCompiler struct {
	*fakeCompiler
	calls  atomic.Int32
	before func(context.Context, int32) error
}

func (c *retryCompiler) Lower(ctx context.Context, dir string, buffers map[string][]byte) (*Lowering, error) {
	n := c.calls.Add(1)
	if c.before != nil {
		if err := c.before(ctx, n); err != nil {
			return nil, err
		}
	}
	return c.fakeCompiler.Lower(ctx, dir, buffers)
}

func (c *retryCompiler) wantCalls(t *testing.T, want int32) {
	t.Helper()
	if got := c.calls.Load(); got != want {
		t.Fatalf("lowering attempts = %d, want %d", got, want)
	}
}

func TestLowerRetryOnNextTrigger(t *testing.T) {
	const rel = "a/a.lgo"
	const hover = "textDocument/hover"
	for _, trigger := range []string{"clean", "hover", "save", "close"} {
		t.Run(trigger, func(t *testing.T) {
			c := &retryCompiler{before: func(_ context.Context, n int32) error {
				if n == 2 {
					return errLowerBoom
				}
				return nil
			}}
			f := newFixture(t, map[string]string{rel: aLgo}, fixtureOptions{
				Script: func(string) fakeScript { return fakeScript{Echo: true} },
				Tune: func(f *fixture, o *Options) {
					c.fakeCompiler = f.comp
					o.Compiler = c
				},
			})
			uri := f.uri(rel)
			doc := map[string]any{"textDocument": map[string]any{"uri": uri}}
			pos := shift(findPos(t, aLgo, "ReadFile(path)?", 0), len("ReadFile("))
			checkHover := func() {
				t.Helper()
				sameJSON(t, "mapped hover", f.client.call(hover, positionParams(uri, pos)), map[string]any{
					"contents": map[string]any{"kind": "plaintext", "value": "stock hover"},
					"range":    span(pos, len("path")),
				})
			}
			save := func() {
				f.client.notify("textDocument/didSave", doc)
				f.client.call("initialize", map[string]any{"capabilities": map[string]any{}})
			}

			f.open(rel, 1)
			checkHover()
			c.wantCalls(t, 1)
			if trigger == "clean" {
				checkHover()
				c.wantCalls(t, 1)
				return
			}

			edited := "// edited\n" + aLgo
			pos.Line++
			f.client.notify("textDocument/didChange", map[string]any{
				"textDocument":   map[string]any{"uri": uri, "version": 2},
				"contentChanges": []any{map[string]any{"text": edited}},
			})
			if trigger == "save" {
				if err := os.WriteFile(f.path(rel), []byte(edited), 0o600); err != nil {
					t.Fatal(err)
				}
				save()
			} else {
				m := f.client.callMessage(hover, positionParams(uri, pos))
				var failure struct{ Code int }
				if err := json.Unmarshal(m.Error, &failure); err != nil || failure.Code != codeRequestFailed {
					t.Fatalf("failed hover: result %s, error %s; want request failed", m.Result, m.Error)
				}
			}
			c.wantCalls(t, 2)
			if len(f.receivedMethod(hover)) != 1 || len(f.receivedMethod("textDocument/didChange")) != 0 {
				t.Fatal("failed edit forwarded a hover or virtual document change")
			}

			switch trigger {
			case "close":
				f.client.notify("textDocument/didClose", doc)
				f.sync()
				m := f.client.callMessage(hover, positionParams(uri, pos))
				if len(m.Error) == 0 && string(m.Result) != "null" {
					t.Fatalf("closed document answered hover: %s", m.Result)
				}
				c.wantCalls(t, 2)
				closed := f.receivedMethod("textDocument/didClose")
				if len(f.receivedMethod(hover)) != 1 || len(f.receivedMethod("textDocument/didOpen")) != 1 || len(closed) != 1 {
					t.Fatal("closed virtual document was retained or reopened")
				}
				if td, _ := closed[0]["textDocument"].(map[string]any); td["uri"] != f.virtURI(rel) {
					t.Fatalf("wrong virtual document closed: %v", td)
				}
				return
			case "save":
				save()
				c.wantCalls(t, 3)
			}
			checkHover()
			checkHover()
			c.wantCalls(t, 3)
		})
	}
}

func TestLowerRetryPreservesOpenDependencyHover(t *testing.T) {
	const a, b = "a/a.lgo", "b/b.lgo"
	const bLgo = `package b

import "example.com/m/a"

func Load(path string) (string, error) {
	data := a.Read(path)?
	return data, nil
}
`
	f := newFixture(t, map[string]string{a: aLgo, b: bLgo}, fixtureOptions{
		Script: func(string) fakeScript { return fakeScript{Echo: true} },
		Tune: func(f *fixture, o *Options) {
			f.comp.setClosure(f.path("b"), f.path("a"))
		},
	})
	change := func(rel, text string, version int) {
		f.client.notify("textDocument/didChange", map[string]any{
			"textDocument":   map[string]any{"uri": f.uri(rel), "version": version},
			"contentChanges": []any{map[string]any{"text": text}},
		})
	}
	hover := func(rel, text string, wantFailure bool) {
		t.Helper()
		pos := findPos(t, text, "path)?", 0)
		m := f.client.callMessage("textDocument/hover", positionParams(f.uri(rel), pos))
		if wantFailure {
			var failure struct{ Code int }
			if err := json.Unmarshal(m.Error, &failure); err != nil || failure.Code != -32803 {
				t.Fatalf("%s hover: result %s, error %s; want request failed", rel, m.Result, m.Error)
			}
			return
		}
		if len(m.Error) != 0 {
			t.Fatalf("%s hover: %s", rel, m.Error)
		}
		sameJSON(t, rel+" mapped hover", m.Result, map[string]any{
			"contents": map[string]any{"kind": "plaintext", "value": "stock hover"},
			"range":    span(pos, len("path")),
		})
	}

	f.open(b, 1)
	hover(b, bLgo, false)
	f.comp.setLowerError(f.path("a"), errLowerBoom)
	f.open(a, 1)
	hover(a, aLgo, true)
	hover(b, bLgo, false)
	f.comp.setLowerError(f.path("a"), nil)
	hover(a, aLgo, false)
	hover(b, bLgo, false)

	const editedB = "// edited importer\n" + bLgo
	f.comp.setLowerError(f.path("b"), errLowerBoom)
	change(b, editedB, 2)
	hover(b, editedB, true)
	hover(a, aLgo, false)

	// A's own failed edit must invalidate its mapping even while B retains A.
	const editedA = "// edited dependency\n\n" + aLgo
	f.comp.setLowerError(f.path("a"), errLowerBoom)
	change(a, editedA, 2)
	hover(a, editedA, true)
	f.comp.setLowerError(f.path("a"), nil)
	hover(a, editedA, false)
	hover(b, editedB, true)

	f.comp.setLowerError(f.path("b"), nil)
	hover(b, editedB, false)
	hover(a, editedA, false)

	f.comp.setLowerError(f.path("a"), errLowerBoom)
	f.comp.setLowerError(f.path("b"), errLowerBoom)
	change(a, aLgo, 3)
	hover(b, editedB, true)
	hover(a, aLgo, true)
	f.comp.setLowerError(f.path("b"), nil)
	hover(b, editedB, false)
	hover(a, aLgo, true)
	f.comp.setLowerError(f.path("a"), nil)
	hover(a, aLgo, false)

	f.comp.setLowerError(f.path("a"), errLowerBoom)
	change(a, editedA, 4)
	hover(b, editedB, false)
	hover(a, editedA, true)
	f.comp.setMissing(f.path(a))
	f.comp.setLowerError(f.path("a"), nil)
	pos := findPos(t, editedA, "path)?", 0)
	m := f.client.callMessage("textDocument/hover", positionParams(f.uri(a), pos))
	if len(m.Error) != 0 || string(m.Result) != "null" {
		t.Fatalf("missing owner hover: result %s, error %s; want null", m.Result, m.Error)
	}
	hover(b, editedB, false)
}

func newRetryProxy(t *testing.T) (*Proxy, *retryCompiler, string) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "a.lgo")
	if err := os.WriteFile(path, []byte(aLgo), 0o600); err != nil {
		t.Fatal(err)
	}
	c := &retryCompiler{fakeCompiler: newFakeCompiler()}
	p := newProxy(io.Discard, Options{Compiler: c, Stderr: io.Discard})
	p.client = &writer{w: io.Discard}
	p.server = &writer{w: io.Discard}
	p.st.setDoc(pathURI(path), path, 1, newText([]byte(aLgo)))
	return p, c, path
}

func TestLowerRetryPermanentFailureOncePerRequest(t *testing.T) {
	p, c, path := newRetryProxy(t)
	for want := int32(1); want <= 3; want++ {
		ctx, cancel := context.WithCancel(t.Context())
		c.before = func(_ context.Context, n int32) error {
			if n > want {
				cancel()
			}
			return errLowerBoom
		}
		p.ensure(ctx)
		cancel()
		c.wantCalls(t, want)
		if _, ok := p.target(path); ok {
			t.Fatal("failed generation has a usable mapping")
		}
	}
}

func (c *retryCompiler) holdNext(outcome error) func() {
	next := c.calls.Load() + 1
	gate := make(chan struct{})
	c.before = func(ctx context.Context, n int32) error {
		if n != next {
			return nil
		}
		select {
		case <-gate:
			return outcome
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	return sync.OnceFunc(func() { close(gate) })
}

func startRetryEnsure(ctx context.Context, p *Proxy, path string) <-chan string {
	result := make(chan string, 1)
	go func() {
		p.ensure(ctx)
		if lw, ok := p.target(path); ok {
			result <- string(lw.pm.orig.data)
		} else {
			result <- ""
		}
	}()
	synctest.Wait()
	return result
}

func TestLowerRetrySharesFlightDespiteCanceledWaiter(t *testing.T) {
	for _, outcome := range []string{"success", "failure"} {
		t.Run(outcome, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				p, c, path := newRetryProxy(t)
				c.before = func(_ context.Context, n int32) error {
					if n == 1 {
						return errLowerBoom
					}
					return nil
				}
				ctx, stop := context.WithCancel(t.Context())
				defer stop()
				p.ensure(ctx)
				c.wantCalls(t, 1)

				var err error
				want := aLgo
				if outcome == "failure" {
					err, want = errLowerBoom, ""
				}
				release := c.holdNext(err)
				defer release()
				owner := startRetryEnsure(ctx, p, path)
				c.wantCalls(t, 2)
				peer := startRetryEnsure(ctx, p, path)
				waitCtx, cancel := context.WithCancel(ctx)
				defer cancel()
				waiter := startRetryEnsure(waitCtx, p, path)
				if len(owner)+len(peer)+len(waiter) != 0 {
					t.Fatal("caller returned before the retry completed")
				}
				cancel()
				synctest.Wait()
				if len(waiter) != 1 || <-waiter != "" || len(owner)+len(peer) != 0 {
					t.Fatal("cancel must release only the canceled waiter, without a mapping")
				}
				c.wantCalls(t, 2)
				release()
				synctest.Wait()
				for _, result := range []<-chan string{owner, peer} {
					if len(result) != 1 || <-result != want {
						t.Fatalf("caller did not observe the shared %s", outcome)
					}
				}
				c.wantCalls(t, 2)
			})
		})
	}
}

func TestLowerRetryPreservesNewerEdit(t *testing.T) {
	for _, outcome := range []string{"success", "failure", "cancel"} {
		t.Run(outcome, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				p, c, path := newRetryProxy(t)
				p.ensure(t.Context())
				if _, ok := p.target(path); !ok {
					t.Fatal("initial document has no mapping")
				}
				edit := func(version int, src string) {
					t.Helper()
					if !p.st.change(path, version, []contentChange{{Text: src}}) {
						t.Fatalf("version %d was refused", version)
					}
				}
				v2 := aLgo + "// v2\n"
				edit(2, v2)
				var err error
				if outcome == "failure" {
					err = errLowerBoom
				}
				release := c.holdNext(err)
				defer release()
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				result := startRetryEnsure(ctx, p, path)
				c.wantCalls(t, 2)
				if len(result) != 0 {
					t.Fatal("edited lowering was not in flight")
				}
				want := v2
				if outcome == "cancel" {
					cancel()
					synctest.Wait()
					if len(result) != 1 || <-result != "" {
						t.Fatal("canceled lowering did not return with the old mapping invalidated")
					}
					c.wantCalls(t, 2)
					result = startRetryEnsure(t.Context(), p, path)
				} else {
					want = aLgo + "// v3\n"
					edit(3, want)
					release()
					synctest.Wait()
				}
				if len(result) != 1 || <-result != want {
					t.Fatal("request did not return the latest buffer")
				}
				p.ensure(t.Context())
				c.wantCalls(t, 3)
			})
		})
	}
}

func TestProxyCloseUnsavedDocumentRecompilesRetainedPackage(t *testing.T) {
	const doc1Disk = `package a

import "os"

func Read(path string) (string, error) {
	data := os.ReadFile(path)?
	return string(data), nil
}

func Helper() int {
	return 42
}
`
	const doc2Disk = `package a

func Sibling() int {
	return Helper()
}
`
	const depDisk = `package b

import "example.com/m/a"

func Dependent() int {
	return a.Helper()
}
`

	lowDisk, _, ok := lowerQuestion([]byte(doc1Disk))
	if !ok {
		t.Fatal("lowering doc1Disk failed")
	}

	posHelperDisk := findPos(t, doc1Disk, "Helper", 0)
	rangeHelperDisk := span(posHelperDisk, len("Helper"))

	posLowHelperDisk := findPos(t, string(lowDisk), "Helper", 0)
	rangeLowHelperDisk := span(posLowHelperDisk, len("Helper"))

	f := newFixture(t, map[string]string{
		"a/doc1.lgo": doc1Disk,
		"a/doc2.lgo": doc2Disk,
		"b/b.lgo":    depDisk,
	}, fixtureOptions{
		Script: func(root string) fakeScript {
			doc1Virt := pathURI(virtualPath(filepath.Join(root, "a", "doc1.lgo")))
			return fakeScript{
				Responses: map[string]json.RawMessage{
					"textDocument/definition": toJSON(t, []any{
						map[string]any{
							"uri":   doc1Virt,
							"range": rangeLowHelperDisk,
						},
					}),
				},
			}
		},
		Tune: func(f *fixture, o *Options) {
			f.comp.setClosure(f.path("b"), f.path("a"))
		},
	})

	f.open("a/doc1.lgo", 1)
	f.open("a/doc2.lgo", 1)
	f.open("b/b.lgo", 1)

	const prefix = "\n\n\n\n\n\n\n\n\n\n"
	unsavedDoc1 := prefix + doc1Disk
	f.client.notify("textDocument/didChange", map[string]any{
		"textDocument":   map[string]any{"uri": f.uri("a/doc1.lgo"), "version": 2},
		"contentChanges": []any{map[string]any{"text": unsavedDoc1}},
	})

	posUnsaved := Position{Line: posHelperDisk.Line + 10, Character: posHelperDisk.Character}
	f.client.call("textDocument/hover", positionParams(f.uri("a/doc1.lgo"), posUnsaved))

	f.client.notify("textDocument/didClose", map[string]any{
		"textDocument": map[string]any{"uri": f.uri("a/doc1.lgo")},
	})

	siblingCallPos := findPos(t, doc2Disk, "Helper", 0)
	resSibling := f.client.call("textDocument/definition", positionParams(f.uri("a/doc2.lgo"), siblingCallPos))
	wantDef := []any{
		map[string]any{
			"uri":   f.uri("a/doc1.lgo"),
			"range": rangeHelperDisk,
		},
	}
	sameJSON(t, "sibling definition query reflects disk", resSibling, wantDef)

	depCallPos := findPos(t, depDisk, "Helper", 0)
	resDep := f.client.call("textDocument/definition", positionParams(f.uri("b/b.lgo"), depCallPos))
	sameJSON(t, "dependent unit definition query reflects disk", resDep, wantDef)

	var lastVirtText string
	for _, m := range f.receivedMethod("textDocument/didChange") {
		td, _ := m["textDocument"].(map[string]any)
		if td != nil && td["uri"] == f.virtURI("a/doc1.lgo") {
			changes, _ := m["contentChanges"].([]any)
			if len(changes) > 0 {
				c0, _ := changes[0].(map[string]any)
				if txt, ok := c0["text"].(string); ok {
					lastVirtText = txt
				}
			}
		}
	}
	if lastVirtText != string(lowDisk) {
		t.Errorf("gopls virtual document after close was not restored to disk text:\ngot:\n%s\nwant:\n%s", lastVirtText, string(lowDisk))
	}
}

func TestProxyCloseUnsavedCompilesOnlyLogosWithSiblingOpen(t *testing.T) {
	for _, tc := range []struct {
		closed, sibling string
		src, siblingSrc string
		want            int
	}{
		{"g/a.go", "g/b.go", "package g\n\nfunc G() int { return 1 }\n", "package g\n", 0},
		{"a/a.lgo", "a/b.lgo", aLgo, "package a\n", 1},
	} {
		t.Run(filepath.Ext(tc.closed), func(t *testing.T) {
			f := newFixture(t, map[string]string{tc.closed: tc.src, tc.sibling: tc.siblingSrc}, fixtureOptions{})
			f.open(tc.closed, 1)
			f.open(tc.sibling, 1)
			uri := f.uri(tc.closed)
			f.client.notify("textDocument/didChange", map[string]any{
				"textDocument":   map[string]any{"uri": uri, "version": 2},
				"contentChanges": []any{map[string]any{"text": tc.src + "// unsaved\n"}},
			})
			f.client.notify("textDocument/didClose", map[string]any{"textDocument": map[string]any{"uri": uri}})
			f.client.call("initialize", map[string]any{"capabilities": map[string]any{}})
			if calls := f.comp.lowerCalls(); len(calls) != tc.want {
				t.Fatalf("closing unsaved %s with %s open compiled %d times before any request, want %d: %v", tc.closed, tc.sibling, len(calls), tc.want, calls)
			}
		})
	}
}

func TestProxyFormattingRejectsLoweredGoForLogosAndPreservesGo(t *testing.T) {
	const origLgo = `package a

import "os"

func Read(path string) (string, error) {
	data := os.ReadFile(path)?
	return string(data), nil
}
`
	lowDisk, _, ok := lowerQuestion([]byte(origLgo))
	if !ok {
		t.Fatal("lowering origLgo failed")
	}

	t.Run("lgo formatting formats native LoGOs without emitting lowered Go", func(t *testing.T) {
		testenv.MustHaveGoBuild(t)
		const unformattedLgo = "package a\n\nimport \"os\"\n\nfunc Read(path string) (string, error) {\ndata:=os.ReadFile(path)?\nreturn string(data),nil\n}\n"
		lowEdit := []any{
			map[string]any{
				"range":   Range{Start: Position{Line: 0, Character: 0}, End: Position{Line: 15, Character: 0}},
				"newText": string(lowDisk),
			},
		}
		f := newFixture(t, map[string]string{
			"a/a.lgo": unformattedLgo,
		}, fixtureOptions{
			Tune: func(_ *fixture, o *Options) {
				o.Format = newToolchain(testenv.GoToolPath(t)).Format
			},
			Script: func(root string) fakeScript {
				return fakeScript{
					Responses: map[string]json.RawMessage{
						"textDocument/formatting": toJSON(t, lowEdit),
					},
				}
			},
		})

		f.open("a/a.lgo", 1)

		res := f.client.call("textDocument/formatting", map[string]any{
			"textDocument": map[string]any{"uri": f.uri("a/a.lgo")},
			"options":      map[string]any{"tabSize": 8, "insertSpaces": false},
		})
		var edits []textEdit
		if err := json.Unmarshal(res, &edits); err != nil {
			t.Fatalf("unmarshaling formatting edits: %v (%s)", err, res)
		}
		if len(edits) == 0 || !strings.Contains(edits[0].NewText, "data := os.ReadFile(path)?") || strings.Contains(edits[0].NewText, "if ") {
			t.Fatalf("formatting edits = %+v, want native LoGOs '?' preserved without lowered Go", edits)
		}
		if reqs := f.receivedMethod("textDocument/formatting"); len(reqs) != 0 {
			t.Errorf("gopls got %d formatting requests for .lgo, want 0", len(reqs))
		}

		onType := f.client.callMessage("textDocument/onTypeFormatting", map[string]any{
			"textDocument": map[string]any{"uri": f.uri("a/a.lgo")},
			"position":     Position{Line: 5, Character: 0},
			"ch":           "\n",
			"options":      map[string]any{"tabSize": 8, "insertSpaces": false},
		})
		if len(onType.Error) == 0 {
			t.Fatalf("onTypeFormatting on .lgo succeeded with %s, want -32803", onType.Result)
		}
	})

	t.Run("go formatting is forwarded unchanged", func(t *testing.T) {
		const goSrc = "package g\n\nfunc Foo() {\n}\n"
		goEdits := []any{
			map[string]any{
				"range":   Range{Start: Position{Line: 0, Character: 0}, End: Position{Line: 3, Character: 0}},
				"newText": "package g\n\nfunc Foo() {\n\t// formatted\n}\n",
			},
		}
		f := newFixture(t, map[string]string{
			"g/g.go": goSrc,
		}, fixtureOptions{
			Script: func(root string) fakeScript {
				return fakeScript{
					Responses: map[string]json.RawMessage{
						"textDocument/formatting": toJSON(t, goEdits),
					},
				}
			},
		})

		f.open("g/g.go", 1)

		res := f.client.call("textDocument/formatting", map[string]any{
			"textDocument": map[string]any{"uri": f.uri("g/g.go")},
			"options":      map[string]any{"tabSize": 8, "insertSpaces": false},
		})
		sameJSON(t, "formatting on .go file", res, goEdits)

		reqs := f.receivedMethod("textDocument/formatting")
		if len(reqs) != 1 {
			t.Fatalf("gopls got %d formatting requests, want 1", len(reqs))
		}
		td, _ := reqs[0]["textDocument"].(map[string]any)
		if uri, _ := td["uri"].(string); uri != f.uri("g/g.go") {
			t.Errorf("forwarded formatting URI = %s, want %s", uri, f.uri("g/g.go"))
		}
	})
}
