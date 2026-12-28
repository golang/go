#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 || $1 != /* ]]; then
  echo 'usage: diagnose-asan.sh /new/evidence/directory' >&2
  exit 2
fi
out=$1
mkdir -- "$out"
work=$(mktemp -d)
trap 'rm -rf -- "${work:?}"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

root=$PWD
cd src/cmd/compile/internal/logos/testdata/comptime_asan
export CGO_ENABLED=1 GOTOOLCHAIN=local GOPROXY=off GONOPROXY=none GOSUMDB=off
export GOFLAGS='' GOWORK=off GO111MODULE=on
for compiler in gcc clang; do
  printf 'Preparing %s\n' "$compiler"
  cc=$(command -v "$compiler")
  printf 'CC=%s\n' "$cc"
  "$cc" --version
  exe=$work/$compiler
  map=$work/$compiler.map
  CC="$cc" timeout -k 5s 180s "$root/bin/logos" build -p=1 -buildvcs=false -buildmode=exe -asan \
    "-ldflags=-strictdups=2 '-extldflags=\"-Wl,-Map=$map\"'" -o "$exe" .
  "$root/bin/go" version -m "$exe" > "$out/$compiler.build"
  ldd "$exe" > "$out/$compiler.ldd"
  if [[ $compiler == gcc ]]; then
    runtime=$(awk '$1 ~ /^libasan\.so/ && $2 == "=>" { print $3; exit }' "$out/$compiler.ldd")
  else
    runtime=$(awk 'match($0, /\/[^[:space:]()]+\/libclang_rt\.asan(-x86_64)?\.a/) {
      print substr($0, RSTART, RLENGTH); exit
    }' "$map")
  fi
  if [[ ! -f $runtime ]]; then
    echo "No linked ASan runtime identified for $compiler" >&2
    exit 1
  fi
  if [[ $compiler == clang ]]; then
    grep -Fm1 -- "$runtime" "$map" > "$out/$compiler.link"
  fi
  runtime=$(realpath -- "$runtime")
  sha256sum -- "$cc" "$runtime" "$exe" | tee "$out/$compiler.sha256"
  if owner=$(dpkg-query -S "$runtime" 2>/dev/null); then
    dpkg-query -W "${owner%%: /*}"
  else
    printf 'No distribution package for %s\n' "$runtime"
  fi
done

printf 'comptime ASan OK\n' > "$out/expected.txt"
printf 'pair\tposition\tcompiler\texit\tcmp\n' > "$out/runs.tsv"
failures=0
for ((pair = 1; pair <= 100; pair++)); do
  order=(gcc clang)
  if ((pair % 2 == 0)); then order=(clang gcc); fi
  for pos in 0 1; do
    compiler=${order[pos]}
    log=$out/$pair-$compiler.log
    status=0
    GODEBUG='' ASAN_OPTIONS=halt_on_error=1 timeout -k 1s 3s "$work/$compiler" > "$log" 2>&1 || status=$?
    comparison=0
    cmp -s "$out/expected.txt" "$log" || comparison=$?
    printf '%d\t%d\t%s\t%d\t%d\n' "$pair" "$((pos + 1))" "$compiler" "$status" "$comparison" >> "$out/runs.tsv"
    if ((status != 0 || comparison != 0)); then
      printf 'pair=%d compiler=%s exit=%d cmp=%d\n' "$pair" "$compiler" "$status" "$comparison" >&2
      ((failures += 1))
      if ((status == 124 || status == 137)); then exit "$status"; fi
    fi
  done
done
printf '100 pairs, %d failures\n' "$failures"
((failures == 0))
