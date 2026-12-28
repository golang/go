#!/usr/bin/env bash
# Path routing. The workflow has no on.paths filter, so derive one true/false output per suite from the
# changed files (pull request: vs its base, push: the complete event range,
# dispatch: the "suites" input).
# A change under .github/scripts/, .github/workflows/, or .depot/workflows/ runs every suite, as each
# old workflow ran when its own file changed.
set -euo pipefail
ev=${GITHUB_EVENT_NAME:-}
only=
if [[ ${GITHUB_ACTIONS:-} == true ]]; then
  tracked=$(git ls-files -- .github/scripts/only)
  if [[ -n $tracked ]]; then
    printf 'Remove .github/scripts/only from the commit; suite filters are local only.\n' >&2
    exit 1
  fi
elif [[ -f .github/scripts/only ]]; then
  only=$(<.github/scripts/only)
fi
range=(); all=false
case $ev in
  workflow_dispatch)
    suites=${INPUT_SUITES-all}
    suites=${suites//[[:space:]]/ }
    read -r -a selected <<< "$suites"
    if ((${#selected[@]} == 0)); then
      printf 'Select at least one entry in suites.\n' >&2
      exit 1
    fi
    for suite in "${selected[@]}"; do
      case $suite in
        all|core|ssa|gc|gates|compiler|cgo|dogfood|regression) ;;
        bench) printf 'The bench suite runs only on pull requests.\n' >&2; exit 1 ;;
        *) printf 'Unknown dispatch suite: %s\n' "$suite" >&2; exit 1 ;;
      esac
    done ;;
  pull_request)
  git fetch -q --no-tags --depth=300 origin "$GITHUB_BASE_REF"
  target=$(git rev-parse FETCH_HEAD)
  git fetch -q --no-tags --depth=300 origin "$GITHUB_SHA" || true
  # The second fetch replaces FETCH_HEAD with the PR commit, so a failed
  # merge-base must fall back to the saved target tip, never FETCH_HEAD:
  # diffing the tip against itself would route nothing.
  base=$(git merge-base "$target" HEAD 2>/dev/null) || base=$target
  range=("$base" HEAD) ;;
  push)
    before=${PUSH_BEFORE_SHA:-}
    after=${PUSH_AFTER_SHA:-${GITHUB_SHA:-}}
    if [[ "$before" =~ ^[0-9a-f]{40}$ && "$after" =~ ^[0-9a-f]{40}$ &&
          "$before" != 0000000000000000000000000000000000000000 ]]; then
      for revision in "$before" "$after"; do
        if ! git cat-file -e "$revision^{commit}" 2>/dev/null &&
           ! git fetch -q --no-tags --depth=1 origin "$revision"; then
          all=true
        fi
      done
      range=("$before" "$after")
    else
      # Initial pushes and unavailable endpoints must not silently skip code.
      all=true
    fi ;;
esac
files=$(mktemp)
trap 'rm -f -- "$files"' EXIT
if [ "$all" = false ] && ((${#range[@]})); then
  git diff --no-renames --name-only -z "${range[@]}" > "$files"
fi
hit() {
  [ "$all" = true ] || LC_ALL=C grep -zE "$@" -- "$files" >/dev/null || {
    local status=$?
    if [ "$status" -ne 1 ]; then exit "$status"; fi
    return 1
  }
}
diagnostics=false
if [ "$ev" = pull_request ] && hit \
  '^\.github/(scripts/diagnose-(asan|runtime-lock)\.sh|workflows/ci\.yml)$|^src/runtime/metrics_test\.go$|^src/cmd/compile/internal/logos/(compile_comptime_prepared_once_test\.go$|testdata/comptime_asan/)'; then
  diagnostics=true
fi
echo "diagnostics=$diagnostics" >> "$GITHUB_OUTPUT"
if hit '^\.github/scripts/|^\.github/workflows/|^\.depot/workflows/'; then all=true; fi
want() { [[ " $suites " == *" all "* || " $suites " == *" $1 "* ]]; }
any=false
in_only() { [ -z "$only" ] || [[ " $only " == *" $1 "* ]]; }
# flag NAME REGEX [push]: set on pull requests and dispatch; also on pushes when "push" is given.
flag() {
  local v=false
  if [ "$ev" = workflow_dispatch ]; then if [ "${3:-}" != pr ] && want "$1"; then v=true; fi
  elif [ "$ev" = pull_request ] || { [ "$ev" = push ] && [ "${3:-}" = push ]; }; then if hit "$2"; then v=true; fi
  fi
  if ! in_only "$1"; then v=false; fi
  if [ $v = true ]; then any=true; fi
  echo "$1=$v" >> "$GITHUB_OUTPUT"
}
# core: every change except docs-only ones (the old logos.yml paths-ignore)
core=false
if [ "$ev" = workflow_dispatch ]; then if want core || want gc; then core=true; fi
elif hit -v '^(AGENTS|CONTRIBUTING|README|SECURITY)\.md$'; then core=true
fi
if ! in_only core; then core=false; fi
if [ $core = true ]; then any=true; fi
echo "core=$core" >> "$GITHUB_OUTPUT"
flag ssa '^src/cmd/compile/internal/(ssa/|ssagen/(simd[^/]*|intrinsics[^/]*|ssa)\.go$|(amd64|arm64)/ssa\.go$|typecheck/(_builtin/runtime|builtin)\.go$|logos/wasm[^/]*_test\.go$)|^src/simd/archsimd/|^src/runtime/(autovec|export_autovec_logos_test)|^src/cmd/go/(scriptconds_test\.go$|testdata/script/logos_(simd_|eject_simd_slice))|^src/cmd/go/internal/logos/config/targetcpu|^test/logos/(run/simd_zero_guard|.*autovec)'
flag gc '^src/(runtime/|internal/abi/|internal/goexperiment/|logos/arena/)|^\.github/scripts/install-ci-tool\.sh$'
flag compiler '^src/(cmd/compile/|cmd/go/|internal/buildcfg/)|^test/logos/|^\.github/scripts/install-(ci-tool|upstream-oracles)\.sh$'
flag cgo '^misc/cgo/|^src/(cmd/cgo/|runtime/|internal/goexperiment/|internal/buildcfg/|cmd/go/internal/logos/settings/)' push
flag dogfood '^misc/logos-dogfood/|^src/'
flag bench '^src/cmd/compile/internal/ssa/(autovec_logos\.go|testdata/autovec_bench_test\.go)$|^test/logos/bench/autovec_measure\.sh$' pr
gates=
if [ "$ev" = workflow_dispatch ] || [ $all = true ]; then
  if [ "$ev" != workflow_dispatch ] || want gates; then gates=$(bash .github/scripts/gate-changes.sh "" | tr '\n' ' '); fi
elif [ "$ev" = pull_request ]; then
  gates=$(bash .github/scripts/gate-changes.sh "$files" | tr '\n' ' ')
fi
if ! in_only gates; then gates=; fi
if [ -n "$gates" ]; then any=true; fi
echo "gates=${gates:--}" >> "$GITHUB_OUTPUT"
echo "gate_any=$([ -n "$gates" ] && echo true || echo false)" >> "$GITHUB_OUTPUT"
# regression: the full run.bash gate the old compiler and SIMD workflows ran on
# manual dispatch too. On pull requests and pushes it follows core; on dispatch
# a targeted compiler or ssa selection brings it along.
regression=$core
if [ "$ev" = workflow_dispatch ] && { want regression || want compiler || want ssa; }; then regression=true; fi
if ! in_only regression; then regression=false; fi
if [ "$regression" = true ]; then any=true; fi
echo "regression=$regression" >> "$GITHUB_OUTPUT"
echo "build=$any" >> "$GITHUB_OUTPUT"
printf 'changed files:\n'
while IFS= read -r -d '' path; do printf '%q\n' "$path"; done < "$files"
printf '%s\n' --
cat "$GITHUB_OUTPUT"
