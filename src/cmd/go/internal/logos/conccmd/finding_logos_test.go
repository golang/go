// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package conccmd

import (
	"encoding/json"
	"fmt"
	"internal/testenv"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
	"strings"
	"testing"
	"unicode/utf8"
)

type pipeCase struct {
	name  string
	files []string
	size  int
	count int
}

func TestFindingPipeRoundTrip(t *testing.T) {
	writer := filepath.Join(t.TempDir(), "writer.exe")
	build := exec.CommandContext(t.Context(), testenv.GoToolPath(t), "test", "-c", "-o", writer, "logos/internal/conc")
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("build writer: %v\n%s", err, out)
	}
	file := writeLGO(t, "package main\n\nimport \"context\"\n\nfunc slow(ctx context.Context) error {\n\t<-inner.Done()\n\treturn nil\n}\n")
	prefix := `界\"`
	repeated := prefix + strings.Repeat("r", 1100-len(prefix))
	virtual := prefix + strings.Repeat("v", 4100-len(prefix))
	for _, tc := range []pipeCase{
		{"editable", []string{file}, 0, 1},
		{"parallel", []string{repeated, repeated, repeated, repeated}, 0, 4},
		{"virtual", []string{virtual}, 0, 1},
		{"unsafe", []string{file, virtual}, 0, 1},
		{"below", []string{prefix}, 3999, 1},
		{"limit", []string{prefix}, 4000, 1},
		{"above", []string{prefix}, 4001, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tc.roundTrip(t, writer)
		})
	}
	t.Run("too large", func(t *testing.T) {
		checkTooLarge(t, writer, file)
	})
}

func (tc pipeCase) roundTrip(t *testing.T, writer string) {
	messages := make([]string, tc.count)
	for i := range messages {
		messages[i] = fmt.Sprintf("%s-%d", tc.name, i)
	}
	r, writers := tc.start(t, writer, messages)
	tc.checkPipe(t, r, writers)
}

func (tc pipeCase) start(t *testing.T, writer string, messages []string) (*os.File, []*exec.Cmd) {
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := r.Close(); err != nil {
			t.Error(err)
		}
	})
	defer func() {
		if err := w.Close(); err != nil {
			t.Error(err)
		}
	}()
	var writers []*exec.Cmd
	for _, message := range messages {
		request, err := json.Marshal(struct {
			Message string
			Files   []string
			Bytes   int
		}{message, tc.files, tc.size})
		if err != nil {
			t.Fatal(err)
		}
		cmd := exec.CommandContext(t.Context(), writer, "-test.run=^TestFindingPipeWriter$")
		cmd.Env = append(os.Environ(), "LOGOS_TEST_PIPE_FINDING="+string(request))
		cmd.Stderr = w
		if err := cmd.Start(); err != nil {
			t.Fatal(err)
		}
		writers = append(writers, cmd)
	}
	return r, writers
}

func relayWriters(t *testing.T, r *os.File, writers []*exec.Cmd) (wire, records string, n int) {
	var raw, out strings.Builder
	n = relay(io.TeeReader(r, &raw), &out, true)
	for _, cmd := range writers {
		if err := cmd.Wait(); err != nil {
			t.Fatal(err)
		}
	}
	return raw.String(), out.String(), n
}

func checkTooLarge(t *testing.T, writer, file string) {
	long := strings.Repeat("界", 1400)
	messages := []string{long, long, long, long}
	r, writers := pipeCase{files: []string{file}}.start(t, writer, messages)
	wire, records, n := relayWriters(t, r, writers)
	if n != len(messages) || strings.Count(wire, "\n") != len(messages) || strings.Count(records, "\n") != len(messages) {
		t.Fatalf("got %d findings, want %d complete lines", n, len(messages))
	}
	for line := range strings.Lines(wire) {
		if f, ok := decodeFinding(line); !ok || !f.Incomplete {
			t.Fatalf("reader rejected or completed the fallback (%d bytes)", len(line))
		}
	}
	want := diagnostic{
		SchemaVersion:     "1.0",
		Severity:          "deny",
		RuleID:            "conc::finding_too_large",
		File:              "<unavailable>",
		Message:           "finding too large; source positions unavailable",
		Note:              "\t<unavailable>:0: source unavailable\n\tfix: inspect the monitored program manually\n",
		AutofixCandidates: []struct{}{},
	}
	for line := range strings.Lines(records) {
		var d diagnostic
		if err := json.Unmarshal([]byte(line), &d); err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(d, want) {
			t.Fatalf("unrepresentable finding not surfaced: %s", line)
		}
	}
	if fixes := collectStalledFixes(wire, nil); len(fixes) != 0 {
		t.Error("unrepresentable finding offered an edit")
	}
}

func (tc pipeCase) checkPipe(t *testing.T, r *os.File, writers []*exec.Cmd) {
	raw, out, n := relayWriters(t, r, writers)
	wire, wireOK := strings.CutSuffix(raw, "\n")
	records, recordsOK := strings.CutSuffix(out, "\n")
	if n != tc.count || !wireOK || !recordsOK || strings.Count(records, "\n")+1 != tc.count {
		t.Fatalf("got %d findings, want %d complete lines", n, tc.count)
	}
	for line := range strings.SplitSeq(wire, "\n") {
		if len(line)+1 > 4000 || !utf8.ValidString(line) {
			t.Fatalf("invalid wire line (%d bytes including newline)", len(line)+1)
		}
	}
	tc.checkDiagnostics(t, wire, records, writers[0].Process.Pid)
}

func (tc pipeCase) checkDiagnostics(t *testing.T, wire, records string, pid int) {
	pending := make(map[string]bool)
	for i := range tc.count {
		pending[fmt.Sprintf("%s-%d", tc.name, i)] = true
	}
	fixes := collectStalledFixes(wire+"\n", nil)
	if tc.name == "editable" && (len(fixes) != 1 || fixes[0].file != tc.files[0] || fixes[0].line != 6) {
		t.Fatal("lost the editable blocked site")
	}
	for line := range strings.SplitSeq(records, "\n") {
		var d diagnostic
		if err := json.Unmarshal([]byte(line), &d); err != nil {
			t.Fatal(err)
		}
		if d.SchemaVersion != "1.0" || d.Severity != "deny" || d.AutofixCandidates == nil || strings.Contains(d.Message, "malformed finding") {
			t.Fatalf("invalid public diagnostic: %s", line)
		}
		canOverflow := tc.size > 4000 || tc.name == "virtual" || tc.name == "unsafe"
		if canOverflow && regexp.MustCompile(`(?i)too (long|large)|exceed|unavailable|omitt|truncat|cannot (encode|represent)|incomplete|oversiz`).MatchString(d.Message+d.Note) {
			if len(fixes) != 0 || len(d.AutofixCandidates) != 0 {
				t.Error("incomplete finding offered an edit")
			}
			return
		}
		if !pending[d.Message] || d.RuleID != "conc::group_child_stalled" || d.Span.StartLine != 6 || d.Span.EndLine != 6 {
			t.Fatalf("wrong finding: %s", line)
		}
		delete(pending, d.Message)
		tc.checkSites(t, d, pid)
	}
	if len(pending) != 0 {
		t.Errorf("missing findings: %v", pending)
	}
}

func (tc pipeCase) checkSites(t *testing.T, d diagnostic, pid int) {
	var note strings.Builder
	for i, path := range tc.files {
		if tc.size != 0 {
			base := fmt.Sprintf(`{"rule":"conc::group_child_stalled","message":%q,"positions":[{"file":%q,"line":6,"role":"blocked"}],"fix":{"hint":"cancel"},"pid":%d}`+"\n", d.Message, tc.files[0], pid)
			path += strings.Repeat("x", tc.size-len(base))
		}
		if i == 0 && d.File != path {
			t.Fatal("first source path changed")
		}
		role := map[int][]string{1: {"blocked"}, 2: {"blocked", "spawn"}, 4: {"blocked", "waiting", "holding", "spawn"}}[len(tc.files)][i]
		fmt.Fprintf(&note, "\t%s:%d: %s\n", path, 6+i, role)
	}
	if d.Note != note.String()+"\tfix: cancel\n" {
		t.Errorf("source roles or hint changed: %q", d.Note)
	}
}
