#!/usr/bin/env bash
set -euo pipefail
router=$(realpath "$(dirname "$0")/route.sh")
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
repo="$scratch/repo"
mkdir "$repo"
cd "$repo"
git init -q
git config user.name "CI routing test"
git config user.email "ci-routing@example.invalid"
git remote add origin "$repo"
mkdir -p .github/scripts src/runtime
printf '#!/usr/bin/env bash\nprintf "fixture-gate\\n"\n' > .github/scripts/gate-changes.sh
printf 'initial\n' > README.md
git add .
git commit -qm initial
initial=$(git rev-parse HEAD)
# A cgo file the later move case deletes: it must exist in the base
# commit so the push range reports its deletion.
mkdir -p misc/cgo
printf 'package cgo_probe\n' > misc/cgo/cgo_probe
git add .
git commit -qm cgo-file
printf 'package runtime\n' > src/runtime/routing_probe.go
git add .
git commit -qm code
code=$(git rev-parse HEAD)
printf 'documentation\n' >> README.md
git add .
git commit -qm documentation
tip=$(git rev-parse HEAD)

run_push() {
  : > "$scratch/output"
  GITHUB_EVENT_NAME=push GITHUB_SHA="$2" PUSH_BEFORE_SHA="$1" PUSH_AFTER_SHA="$2" \
    GITHUB_OUTPUT="$scratch/output" bash "$router" > "$scratch/stdout" 2> "$scratch/stderr"
}

expect() {
  if ! grep -Fxq "$1" "$scratch/output"; then
    cat "$scratch/stdout" "$scratch/stderr" >&2
    printf 'missing route output: %s\n' "$1" >&2
    exit 1
  fi
}
# A docs-only final commit cannot hide the earlier code change in one push.
run_push "$initial" "$tip"
expect core=true
expect regression=true
expect cgo=true

# A push that moves a cgo file out of its watched path must still run
# the cgo suite: the deleted path is reported, not hidden by rename
# detection.
mkdir -p docs/moved
git mv misc/cgo/cgo_probe docs/moved/cgo_probe
git commit -qm move-cgo-file
move_tip=$(git rev-parse HEAD)
run_push "$code" "$move_tip"
expect cgo=true

# A push containing only the documentation edit can still skip core work.
run_push "$code" "$tip"
expect core=false
expect build=false

# A genuinely empty range should not treat the here-string's newline as a file.
run_push "$tip" "$tip"
expect core=false
expect build=false

# New branches and unavailable old revisions conservatively select push suites.
for before in 0000000000000000000000000000000000000000 1111111111111111111111111111111111111111 ""; do
  run_push "$before" "$tip"
  expect core=true
  expect cgo=true
  expect gate_any=true
  expect build=true
done

cp "$(dirname "$router")/gate-changes.sh" .github/scripts/gate-changes.sh
git config diff.renames true
ssa=src/cmd/compile/internal/ssa
mkdir -p "$ssa" misc/cgo
printf 'package ssa\n' > "$ssa/probe.go"
printf 'cgo probe\n' > misc/cgo/probe
git add .
git commit -qm pr-base
git branch routing-base
git mv "$ssa/probe.go" docs/probe.go
git mv misc/cgo/probe docs/probe
git commit -qm move-out

run_pr() {
  local sha
  sha=$(git rev-parse HEAD)
  : > "$scratch/output"
  : > "$scratch/trace"
  GIT_TRACE="$scratch/trace" GITHUB_EVENT_NAME=pull_request GITHUB_BASE_REF=routing-base \
    GITHUB_SHA="$sha" GITHUB_OUTPUT="$scratch/output" bash "$router" > "$scratch/stdout" 2> "$scratch/stderr"
}

for move in out in; do
  if [ "$move" = in ]; then
    git branch -f routing-base HEAD
    mkdir -p "$ssa" misc/cgo
    git mv docs/probe.go "$ssa/probe.go"
    git mv docs/probe misc/cgo/probe
    git commit -qm move-in
  fi
  run_pr
  expect diagnostics=false
  expect core=true
  expect ssa=true
  expect compiler=true
  expect cgo=true
  expect dogfood=true
  expect gate_any=true
  grep -Eq '^gates=simd-host[[:space:]]*$' "$scratch/output"
  if [ "$(grep -c 'built-in: git diff ' "$scratch/trace")" -ne 1 ]; then
    printf 'Expected one shared PR diff for move %s\n' "$move" >&2
    exit 1
  fi
  run_push "$(git rev-parse routing-base)" "$(git rev-parse HEAD)"
  expect cgo=true
  expect ssa=false
  expect compiler=false
  expect dogfood=false
  expect gate_any=false
done

for path in .github/scripts/diagnose-{asan,runtime-lock}.sh .github/workflows/ci.yml \
  src/runtime/metrics_test.go src/cmd/compile/internal/logos/compile_comptime_prepared_once_test.go \
  src/cmd/compile/internal/logos/testdata/comptime_asan/main.lgo; do
  git branch -f routing-base HEAD
  mkdir -p "$(dirname "$path")"
  printf 'change\n' > "$path"
  git add -- "$path"
  git commit -qm diagnostic-input
  run_pr
  expect diagnostics=true
  expect core=true
  expect build=true
  expect regression=true
  run_push "$(git rev-parse routing-base)" "$(git rev-parse HEAD)"
  expect diagnostics=false
done

git branch -f routing-base HEAD
printf 'unrelated\n' > .github/scripts/other.sh
git add .github/scripts/other.sh
git commit -qm unrelated-ci
run_pr
expect diagnostics=false
expect compiler=true
expect cgo=true

for name in café.go $'line\nbreak.go'; do
  git branch -f routing-base HEAD
  printf 'package cgo\n' > "misc/cgo/$name"
  printf 'package ssa\n' > "$ssa/$name"
  unwatched_dir=$'docs/line\nsrc/runtime'
  mkdir -p "$unwatched_dir"
  printf '%s\n' "$name" > "$unwatched_dir/probe.go"
  git add .
  git commit -qm path-bytes
  for quote in true false; do
    git config core.quotePath "$quote"
    run_pr
    expect cgo=true
    expect ssa=true
    expect gc=false
    grep -Eq '^gates=simd-host[[:space:]]*$' "$scratch/output"
    run_push "$(git rev-parse routing-base)" "$(git rev-parse HEAD)"
    expect cgo=true
    expect ssa=false
  done
done

git config diff.algorithm invalid
if run_pr || ! grep -Fqi 'diff.algorithm' "$scratch/stderr"; then
  printf 'Expected PR routing to propagate the Git diff failure\n' >&2
  exit 1
fi
git config --unset diff.algorithm

# A forced update need not have a common ancestor with the previous tip.
git checkout -q --orphan replacement
git rm -qrf .
mkdir -p .github/scripts
printf '#!/usr/bin/env bash\nprintf "fixture-gate\\n"\n' > .github/scripts/gate-changes.sh
printf 'replacement\n' > README.md
git add .
git commit -qm replacement
replacement=$(git rev-parse HEAD)
run_push "$tip" "$replacement"
expect core=true
expect regression=true

# A manual GC campaign also needs the core/upstream regression.
: > "$scratch/output"
GITHUB_EVENT_NAME=workflow_dispatch INPUT_SUITES=gc \
  GITHUB_OUTPUT="$scratch/output" bash "$router" > "$scratch/stdout"
expect core=true
expect gc=true
expect regression=true
expect build=true

failures=0
dispatch() {
  local suites=$1 ci=$2 status=0 flag
  shift 2
  : > "$scratch/output"
  GITHUB_EVENT_NAME=workflow_dispatch INPUT_SUITES="$suites" GITHUB_ACTIONS="$ci" \
    GITHUB_OUTPUT="$scratch/output" bash "$router" > "$scratch/stdout" 2> "$scratch/stderr" || status=$?
  if [ "$1" = reject ]; then
    if [ "$status" -ne 0 ] && [ ! -s "$scratch/output" ] && grep -Fqi -- "$2" "$scratch/stderr"; then
      return
    fi
    printf 'dispatch %q: expected rejection mentioning %q before any output\n' "$suites" "$2" >&2
  elif [ "$status" -eq 0 ]; then
    for flag in "$@"; do
      (expect "$flag") || failures=$((failures + 1))
    done
    return
  else
    printf 'dispatch %q: unexpected exit %d\n' "$suites" "$status" >&2
  fi
  cat "$scratch/stderr" "$scratch/output" >&2
  failures=$((failures + 1))
}

dispatch all true core=true ssa=true gc=true compiler=true cgo=true dogfood=true \
  gate_any=true regression=true build=true bench=false diagnostics=false
dispatch "gates dogfood" true dogfood=true gate_any=true core=false regression=false build=true
if ! grep -Eq '^gates=fixture-gate[[:space:]]*$' "$scratch/output"; then
  printf 'dispatch gates dogfood: missing fixture gate\n' >&2
  failures=$((failures + 1))
fi
dispatch "ssa gc" true ssa=true gc=true core=true regression=true compiler=false gates=-
dispatch "core cgo" true core=true cgo=true regression=true
for suite in ssa compiler; do
  dispatch "$suite" true "$suite=true" core=false regression=true
done

dispatch regression true regression=true core=false build=true
dispatch compilr true reject compilr
dispatch "" true reject suites
dispatch ssaa true reject ssaa
dispatch "ssa ssaa" true reject ssaa
dispatch "   " true reject suites
dispatch bench true reject "bench suite runs only on pull requests"
dispatch "gc bench" true reject "bench suite runs only on pull requests"

printf 'ssa\n' > .github/scripts/only
dispatch all false ssa=true build=true gates=- core=false gc=false compiler=false \
  cgo=false dogfood=false gate_any=false regression=false
git add .github/scripts/only
git commit -qm committed-only
dispatch all true reject .github/scripts/only

if [ "$failures" -ne 0 ]; then
  printf 'Routing controls failed: %s failure(s).\n' "$failures" >&2
  exit 1
fi
printf 'Routing regression cases passed.\n'
