#!/usr/bin/env bash
# Compare HTTP/2 server Date header generation between the merge base with
# master (old: time.Now().UTC().Format) and HEAD (new: cachedDate).
#
# Usage: bench/http2-date/bench.sh [count]
# Env:   BASE (default: merge-base of HEAD and master), BENCHTIME (default: 1s)
#
# Requires benchstat: go install golang.org/x/perf/cmd/benchstat@latest
set -euo pipefail

COUNT=${1:-10}
BENCHTIME=${BENCHTIME:-1s}
ROOT=$(git rev-parse --show-toplevel)
BASE=${BASE:-$(git -C "$ROOT" merge-base HEAD master)}
OUT="$ROOT/bench/http2-date/out"
GO="$ROOT/bin/go"
SERVER_GO=src/net/http/internal/http2/server.go

mkdir -p "$OUT"
cd "$ROOT/src"

if [[ ! -x "$GO" ]]; then
	./make.bash
fi
export GOROOT="$ROOT"

echo "== micro: BenchmarkDate (HEAD) =="
"$GO" test ./net/http/internal/http2 -run '^$' -bench '^BenchmarkDate$' \
	-count "$COUNT" -benchtime "$BENCHTIME" | tee "$OUT/micro.txt"

run_e2e() {
	for b in '^BenchmarkClientServer$/^h2$' '^BenchmarkClientServerParallel$/^(4|64)$/^h2$'; do
		"$GO" test ./net/http -run '^$' -bench "$b" \
			-count "$COUNT" -benchtime "$BENCHTIME"
	done | tee "$1"
}

backup=$(mktemp)
cp "$ROOT/$SERVER_GO" "$backup"
trap 'cp "$backup" "$ROOT/$SERVER_GO"; rm -f "$backup"' EXIT

echo "== e2e: base ($BASE) =="
git -C "$ROOT" show "$BASE:$SERVER_GO" >"$ROOT/$SERVER_GO"
run_e2e "$OUT/base.txt"

echo "== e2e: HEAD =="
cp "$backup" "$ROOT/$SERVER_GO"
run_e2e "$OUT/head.txt"

echo "== benchstat micro =="
benchstat "$OUT/micro.txt"
echo "== benchstat e2e =="
benchstat base="$OUT/base.txt" head="$OUT/head.txt"
