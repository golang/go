#!/bin/bash
#
# sync.sh: copy x/tools/internal/exportdata into GOROOT's go/types/exportdata.
#
# Delete after go1.29 when x/tools always delegates to the std codec.

set -euo pipefail

# We assume both packages are in the workspace (go.work).
src=$(go list -f {{.Dir}} golang.org/x/tools/internal/exportdata)
dst=$(go list -f {{.Dir}} go/types/exportdata)

# Positive list of common files.
# (anything new must be classified as shared or x/tools-only (delegate*.go, compile_test.go,
# main.go) or forked (env_test.go).
files=(
	bimport.go
	codec.go
	codec_test.go
	compare_test.go
	compat_test.go
	corpus_test.go
	golistexport_test.go
	iexport.go
	iexport_internal_test.go
	iimport.go
	israce_test.go
	load_test.go
	position_test.go
	predeclared.go
	std_test.go
	typeparam_test.go
	typepath.go
	typepath_test.go
)

for f in "${files[@]}"; do
	# - Drop the "//go:build !go1.28" line and the blank line after it.
	# - Drop x/tools-only comments marking the dependency restriction.
	# - Rewrite the import path of the package under test.
	sed -e '/^\/\/go:build !go1\.28$/{N;d;}' \
		-e '/This package is dependency-restricted; see x\/tools/d' \
		-e 's|"golang.org/x/tools/internal/exportdata"|"go/types/exportdata"|' \
		"$src/$f" >"$dst/$f"
done

# Copy testdata golden files verbatim.
rsync -a --delete "$src/testdata/" "$dst/testdata/"

# Reformat.
gofmt -l "$dst" ||
  { echo "gofmt failed"; exit 1; } >&2

# Check for leftover x/tools imports.
grep -ln '"golang.org/x/tools/' $(ls "$dst/"*.go | grep -v env_test.go) &&
  { echo "unrenamed x/tools imports"; exit 1; } >&2

# List edited files.
git diff --name-only "$dst"
