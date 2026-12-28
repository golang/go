#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 || $1 != /* ]]; then
  echo 'usage: diagnose-runtime-lock.sh /new/evidence/directory' >&2
  exit 2
fi
out=$1
mkdir -- "$out"
work=$(mktemp -d)
trap 'rm -rf -- "${work:?}"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

export GOTOOLCHAIN=local
exe=$work/runtime.test
timeout -k 5s 300s "$PWD/bin/go" test -c -o "$exe" runtime
sha256sum "$exe" > "$out/runtime.sha256"
cd src/runtime

count=20
run=(timeout -s QUIT -k 5s 50s "$exe" -test.short -test.cpu=2 -quick -test.v
  '-test.run=^TestRuntimeLockMetricsAndProfile$/^runtime\.lock$/^sample-1$'
  -test.count="$count" -test.timeout=45s)
export GOMAXPROCS=2 GOTRACEBACK=system GODEBUG=scheddetail=1,schedtrace=250
printf 'GOMAXPROCS=%s GOTRACEBACK=%s GODEBUG=%s\n' "$GOMAXPROCS" "$GOTRACEBACK" "$GODEBUG"
printf '%q ' "${run[@]}"
printf '\n'
status=0
"${run[@]}" > "$out/test.log" 2> "$out/scheduler.log" || status=$?
printf '%d\n' "$status" > "$out/test.exit"
if ((status != 0)); then
  printf 'runtime.test exited %d; see test.log and scheduler.log\n' "$status" >&2
  exit "$status"
fi

awk -v expected="$count" '
  $1 == "---" && $2 == "PASS:" && $3 == "TestRuntimeLockMetricsAndProfile/runtime.lock/sample-1" { passed++ }
  /^SCHED / { two = ($3 == "gomaxprocs=2"); p0 = 0 }
  two && $1 == "P0:" { p0 = 1 }
  two && p0 && $1 == "P1:" { snapshots++; two = 0 }
  END {
    printf "sample-1 passes: %d/%d; two-P scheduler snapshots: %d\n", passed, expected, snapshots
    exit !(passed == expected && snapshots >= 2)
  }
' "$out/test.log" "$out/scheduler.log"
