#!/usr/bin/env bash
# cgo benchmark campaign for the ci.yml `cgobench` job.
# This file sets its own shell options, so the moved body behaves exactly
# like the inline block whatever the step shell provides. No -u: bodies
# expand variables the runner leaves empty.
set -eo pipefail
. .github/scripts/env.sh
archive="$RUNNER_TEMP/hyperfine.tar.gz"
curl --fail --location --retry 3 https://github.com/sharkdp/hyperfine/releases/download/v2.0.0/hyperfine-v2.0.0-x86_64-unknown-linux-musl.tar.gz --output "$archive"
echo "38e59087bd65520930a13cf513d8a493b7043741e8ad62349a8a9929eb61bc5c  $archive" | sha256sum --check --strict
tar -xzf "$archive" -C "$RUNNER_TEMP"
echo "HYPERFINE=$RUNNER_TEMP/hyperfine-v2.0.0-x86_64-unknown-linux-musl/hyperfine" >> "$GITHUB_ENV"
. .github/scripts/env.sh
cpu=""
if [[ -r /proc/self/status ]] && command -v taskset >/dev/null 2>&1; then
  cpu=$(awk '/^Cpus_allowed_list:/ {split($2, ids, /[,-]/); print ids[1]; exit}' /proc/self/status)
fi
if [[ -n "$cpu" ]]; then
  taskset -c "$cpu" node misc/cgo/benchmark.mjs --shared-host "$RUNNER_TEMP/cgo-evidence/benchmark"
else
  node misc/cgo/benchmark.mjs --shared-host "$RUNNER_TEMP/cgo-evidence/benchmark"
fi
