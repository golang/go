// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package settings

import "strings"

const (
	arenaExperiment            = "logosarena"
	preemptibleLoopsExperiment = "preemptibleloops"
)

// WithArena appends the arena experiment once and last; earlier tokens of it, in either polarity, are dropped.
func WithArena(raw string) string {
	return appendExperiment(dropExperiment(raw, arenaExperiment), arenaExperiment)
}

func WasmProfileRequested(logos bool, goarch string) bool {
	return goarch == "wasm" && (logos || Current().WasmFeatures != "")
}

func PreemptibleDefault(raw, startup string, has, logos bool, goarch string) (wantRaw string, apply bool) {
	return PreemptibleDefaultWith(raw, startup, has, logos, goarch, Current().PreemptibleLoops)
}

func PreemptibleDefaultWith(raw, startup string, has, logos bool, goarch string, cfgPreemptible *bool) (wantRaw string, apply bool) {
	mentioned, _ := preemptibleUserState(startup)
	cfgWant := true
	if logos {
		if cfgPreemptible != nil {
			cfgWant = *cfgPreemptible
		} else if Current().PreemptibleLoops != nil {
			cfgWant = *Current().PreemptibleLoops
		}
	}
	want := WasmProfileRequested(logos, goarch) && cfgWant && !mentioned
	switch {
	case want && !has:
		return appendExperiment(raw, preemptibleLoopsExperiment), true
	case !want && has && !mentioned:
		return dropExperiment(raw, preemptibleLoopsExperiment), true
	}
	return "", false
}

func DropLogosExperiments(raw string) string {
	var kept []string
	for f := range strings.SplitSeq(raw, ",") {
		if f != "" && !strings.HasPrefix(f, "logos") && !strings.HasPrefix(f, "nologos") {
			kept = append(kept, f)
		}
	}
	return strings.Join(kept, ",")
}

func appendExperiment(raw, exp string) string {
	if raw == "" {
		return exp
	}
	return raw + "," + exp
}

func dropExperiment(raw, name string) string {
	var kept []string
	for f := range strings.SplitSeq(raw, ",") {
		if f != "" && f != name && f != "no"+name {
			kept = append(kept, f)
		}
	}
	return strings.Join(kept, ",")
}

func preemptibleUserState(raw string) (mentioned, enabled bool) {
	for f := range strings.SplitSeq(raw, ",") {
		switch f {
		case preemptibleLoopsExperiment:
			mentioned, enabled = true, true
		case "no" + preemptibleLoopsExperiment, "none":
			mentioned, enabled = true, false
		}
	}
	return mentioned, enabled
}
