// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package contraire

// Output is the JSON encoding of messages emitted from both workers and the driver.
type Output struct {
	TrialsDone  int                    // The number of trials completed.
	Next        *ScoredProg            // A write-ahead of the program about to be type-checked.
	ParseErrors int                    // The number of generated programs with parse errors.
	TypeErrors  int                    // The number of generated programs with type errors.
	Successes   int                    // The number of generated programs without errors.
	Panic       *ScoredProg            // The lowest-score program with a panic failure.
	Crash       *ScoredProg            // The lowest-score program with a crash failure.
	Hang        *ScoredProg            // The lowest-score program with a hang failure.
	Invariants  map[string]*ScoredProg // The lowest-score program per invariant violation ID.
}

type ScoredProg struct {
	Source string
	Score  int
}

func (a *Output) merge(b *Output) {
	a.TrialsDone += b.TrialsDone
	if a.Next != nil || b.Next != nil {
		panic("unexpected Next field")
	}
	a.ParseErrors += b.ParseErrors
	a.TypeErrors += b.TypeErrors
	a.Successes += b.Successes
	a.Panic = minProg(a.Panic, b.Panic)
	a.Crash = minProg(a.Crash, b.Crash)
	a.Hang = minProg(a.Hang, b.Hang)
	for id, prog := range b.Invariants {
		a.Invariants[id] = minProg(a.Invariants[id], prog)
	}
}

func minProg(a *ScoredProg, b *ScoredProg) *ScoredProg {
	switch {
	case a == nil:
		return b
	case b == nil:
		return a
	case a.Score <= b.Score:
		return a
	default:
		return b
	}
}
