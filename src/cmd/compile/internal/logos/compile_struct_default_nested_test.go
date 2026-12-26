// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package logos

import (
	"bytes"
	"fmt"
	"internal/testenv"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestCompileNestedStructDefault(t *testing.T) {
	testenv.MustHaveGoBuild(t)
	testenv.MustHaveExec(t)
	logosTool := wasmLogos(t)

	dir := t.TempDir()
	if err := os.CopyFS(dir, os.DirFS("testdata/struct_default_nested")); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module example.com/structdefaults\n\ngo 1.27\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	run := func(t *testing.T, dir, tool string, args ...string) []byte {
		t.Helper()
		cmd := testenv.Command(t, tool, args...)
		cmd.Dir = dir
		cmd.Env = append(archDiffEnv(cmd, runtime.GOOS, runtime.GOARCH), "GOPROXY=off", "GOSUMDB=off", "GOTOOLCHAIN=local")
		var stderr bytes.Buffer
		cmd.Stderr = &stderr
		output, err := cmd.Output()
		if err != nil {
			t.Fatalf("%s %v: %v\nstdout:\n%s\nstderr:\n%s", tool, args, err, output, stderr.Bytes())
		}
		return output
	}
	check := func(t *testing.T, output []byte) {
		t.Helper()
		var direct, nested, explicit, override int
		if _, err := fmt.Fscan(bytes.NewReader(output), &direct, &nested, &explicit, &override); err != nil {
			t.Fatalf("read timeouts: %v\n%s", err, output)
		}
		if direct != 10 {
			t.Errorf("direct Policy.Timeout = %d, want 10", direct)
		}
		if nested != direct {
			t.Errorf("Client.Policy.Timeout = %d, want direct Policy.Timeout = %d", nested, direct)
		}
		if explicit != 27 {
			t.Errorf("Client.ExplicitPolicy.Timeout = %d, want 27", explicit)
		}
		if override != 31 {
			t.Errorf("explicitly set Client.Policy.Timeout = %d, want 31", override)
		}
	}

	t.Run("native", func(t *testing.T) {
		check(t, run(t, dir, logosTool, "run", "-p=1", "-buildvcs=false", "."))
	})
	t.Run("ejected", func(t *testing.T) {
		out := filepath.Join(t.TempDir(), "ejected")
		run(t, dir, logosTool, "eject", "-o", out)
		check(t, run(t, out, testenv.GoToolPath(t), "run", "-p=1", "-buildvcs=false", "."))
	})
}

func TestCompileAnonymousContainerDefaults(t *testing.T) {
	testenv.MustHaveGoBuild(t)
	testenv.MustHaveExec(t)
	logosTool := wasmLogos(t)

	dir := t.TempDir()
	mustWrite := func(rel, content string) {
		t.Helper()
		full := filepath.Join(dir, rel)
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	mustWrite("go.mod", "module example.com/anoncontainers\n\ngo 1.27\n")
	mustWrite("producer/alias.lgo", `package producer

const secret = 17
const hiddenSeed = 23

type row = struct {
	N      int   = secret
	Tags   []int = []int{secret}
	hidden int   = hiddenSeed
}
`)
	mustWrite("producer/containers.lgo", `package producer

import "cmp"

type RowsA []row
type RowsB map[string]row
type RowsC[Seed cmp.Ordered] []row
type Grid [][]*struct {
	V      int = secret + 4
	hidden int = hiddenSeed + 2
}

func HiddenA(r RowsA) int { return r[0].hidden }
func HiddenB(r RowsB, k string) int { v, _ := r[k]; return v.hidden }
func HiddenGrid(g Grid) int { cell := g[0][0]; if cell == nil { return -1 }; return cell.hidden }
`)
	mustWrite("main.lgo", `package main

import (
	"fmt"

	"example.com/anoncontainers/producer"
)

const secret = 999

func main() {
	_ = secret
	a := producer.RowsA{{}, {N: 42}}
	a[0].Tags[0] = 88
	b := producer.RowsB{"k": {}}
	c := producer.RowsC[int]{{}}
	bk, _ := b["k"]
	g := producer.Grid{{{}}}
	g00 := g[0][0]
	if g00 == nil {
		panic("nil grid cell")
	}
	fmt.Println(a[0].N, a[1].N, a[1].Tags[0], producer.HiddenA(a), bk.N, producer.HiddenB(b, "k"), g00.V, producer.HiddenGrid(g), c[0].N)
}
`)

	run := func(t *testing.T, workdir, tool string, args ...string) string {
		t.Helper()
		cmd := testenv.Command(t, tool, args...)
		cmd.Dir = workdir
		cmd.Env = append(archDiffEnv(cmd, runtime.GOOS, runtime.GOARCH), "GOPROXY=off", "GOSUMDB=off", "GOTOOLCHAIN=local")
		var stderr bytes.Buffer
		cmd.Stderr = &stderr
		out, err := cmd.Output()
		if err != nil {
			t.Fatalf("%s %v: %v\nstdout:\n%s\nstderr:\n%s", tool, args, err, out, stderr.Bytes())
		}
		return strings.TrimSpace(string(out))
	}
	const want = "17 42 17 23 17 23 21 25 17"
	t.Run("native", func(t *testing.T) {
		if got := run(t, dir, logosTool, "run", "-p=1", "-buildvcs=false", "."); got != want {
			t.Fatalf("native output = %q, want %q", got, want)
		}
	})
	t.Run("ejected", func(t *testing.T) {
		out := filepath.Join(t.TempDir(), "ejected")
		run(t, dir, logosTool, "eject", "-o", out)
		if got := run(t, out, testenv.GoToolPath(t), "run", "-p=1", "-buildvcs=false", "."); got != want {
			t.Fatalf("ejected output = %q, want %q", got, want)
		}
	})
	t.Run("recursive_element_rejected", func(t *testing.T) {
		recDir := t.TempDir()
		if err := os.WriteFile(filepath.Join(recDir, "go.mod"), []byte("module example.com/reccycle\n\ngo 1.27\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		src := "package main\n\ntype Cycle []struct {\n\tNext Cycle = Cycle{{}}\n}\n\nfunc main() { _ = Cycle{{}} }\n"
		if err := os.WriteFile(filepath.Join(recDir, "main.lgo"), []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
		cmd := testenv.Command(t, logosTool, "build", "-p=1", "-buildvcs=false", ".")
		cmd.Dir = recDir
		cmd.Env = append(archDiffEnv(cmd, runtime.GOOS, runtime.GOARCH), "GOPROXY=off", "GOSUMDB=off", "GOTOOLCHAIN=local")
		out, err := cmd.CombinedOutput()
		if err == nil || !strings.Contains(string(out), "recursive") {
			t.Fatalf("expected recursive field default diagnostic, got err=%v output:\n%s", err, out)
		}
	})
}

func TestCompileStructAliasCrossFileGenericAndOrderIndependent(t *testing.T) {
	testenv.MustHaveGoBuild(t)
	testenv.MustHaveExec(t)
	logosTool := wasmLogos(t)

	dir := t.TempDir()
	mustWrite := func(rel, content string) {
		t.Helper()
		full := filepath.Join(dir, rel)
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	mustWrite("go.mod", "module example.com/aliasorder\n\ngo 1.27\n")
	// alias.lgo has NO import of "cmp" and defines const seed = 17.
	mustWrite("producer/alias.lgo", `package producer

const seed = 17
const hiddenSeed = 23

type row = struct {
	N      int = seed
	hidden int = hiddenSeed
}

type PublicRow = struct {
	N      int = seed
	hidden int = hiddenSeed
}

func HiddenPublic(r PublicRow) int { return r.hidden }
`)
	// containers.lgo imports "cmp" (absent from alias.lgo) and also declares a generic wrapper whose type param is named "seed".
	mustWrite("producer/containers.lgo", `package producer

import "cmp"

type OrderedRows[T cmp.Ordered] []row
type ShadowRows[seed any] []row
type PublicRows []PublicRow

func HiddenOrdered[T cmp.Ordered](r OrderedRows[T]) int { return r[0].hidden }
func HiddenShadow[S any](r ShadowRows[S]) int { return r[0].hidden }
`)
	mustWrite("main.lgo", `package main

import (
	"fmt"

	"example.com/aliasorder/producer"
)

func main() {
	before := []producer.PublicRow{{}}
	direct := producer.PublicRow{}
	wrapped := producer.PublicRows{{}}
	after := []producer.PublicRow{{}}
	ord := producer.OrderedRows[string]{{}}
	sh := producer.ShadowRows[int]{{}}
	fmt.Println(
		before[0].N, producer.HiddenPublic(before[0]),
		direct.N, producer.HiddenPublic(direct),
		wrapped[0].N, producer.HiddenPublic(wrapped[0]),
		after[0].N, producer.HiddenPublic(after[0]),
		ord[0].N, producer.HiddenOrdered(ord),
		sh[0].N, producer.HiddenShadow(sh),
	)
}
`)

	run := func(t *testing.T, workdir, tool string, args ...string) string {
		t.Helper()
		cmd := testenv.Command(t, tool, args...)
		cmd.Dir = workdir
		cmd.Env = append(archDiffEnv(cmd, runtime.GOOS, runtime.GOARCH), "GOPROXY=off", "GOSUMDB=off", "GOTOOLCHAIN=local")
		var stderr bytes.Buffer
		cmd.Stderr = &stderr
		out, err := cmd.Output()
		if err != nil {
			t.Fatalf("%s %v: %v\nstdout:\n%s\nstderr:\n%s", tool, args, err, out, stderr.Bytes())
		}
		return strings.TrimSpace(string(out))
	}
	const want = "17 23 17 23 17 23 17 23 17 23 17 23"
	t.Run("native", func(t *testing.T) {
		if got := run(t, dir, logosTool, "run", "-p=1", "-buildvcs=false", "."); got != want {
			t.Fatalf("native output = %q, want %q", got, want)
		}
	})
	t.Run("ejected", func(t *testing.T) {
		out := filepath.Join(t.TempDir(), "ejected")
		run(t, dir, logosTool, "eject", "-o", out)
		if got := run(t, out, testenv.GoToolPath(t), "run", "-p=1", "-buildvcs=false", "."); got != want {
			t.Fatalf("ejected output = %q, want %q", got, want)
		}
	})
}

func TestCompileLocalAndGenericStructAliasDefaults(t *testing.T) {
	testenv.MustHaveGoBuild(t)
	testenv.MustHaveExec(t)
	logosTool := wasmLogos(t)

	dir := t.TempDir()
	mustWrite := func(rel, content string) {
		t.Helper()
		full := filepath.Join(dir, rel)
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	mustWrite("go.mod", "module example.com/localgeneric\n\ngo 1.27\n")
	mustWrite("producer/alias.lgo", `package producer

type PublicRow = struct {
	N      int   = 17
	Tags   []int = []int{17}
	hidden int   = 23
}

type AliasRows = []struct {
	N      int = 19
	hidden int = 29
}

type GenericRow[T any] = struct {
	Value  T
	Count  int = 31
	hidden int = 37
}

func HiddenPublic(r PublicRow) int { return r.hidden }
func HiddenAliasRows(r AliasRows) int { return r[0].hidden }
func HiddenGeneric[T any](r GenericRow[T]) int { return r.hidden }
`)
	mustWrite("main.lgo", `package main

import (
	"fmt"

	"example.com/localgeneric/producer"
)

type LocalRow = producer.PublicRow
type ChainedRow = LocalRow
type LocalRows = producer.AliasRows
type LocalGenericInt = producer.GenericRow[int]
type LocalGeneric[T any] = producer.GenericRow[T]

func main() {
	direct := producer.PublicRow{}
	local := LocalRow{}
	local.Tags[0] = 99
	chained := ChainedRow{}
	ptrLocal := &LocalRow{N: 41}
	sliceLocal := []LocalRow{{}}
	rows := LocalRows{{}}

	gDirect := producer.GenericRow[int]{Value: 3}
	gPtr := &producer.GenericRow[int]{Value: 4}
	gOpt := producer.GenericRow[int?]{Value: 5}
	gLocal := LocalGenericInt{Value: 6}
	gParam := LocalGeneric[string]{Value: "ok"}
	gSpread := producer.GenericRow[int]{..gDirect, Value: 8}
	gSpreadPtr := &LocalGenericInt{..gLocal, Value: 9}

	fmt.Println(
		direct.N, producer.HiddenPublic(direct),
		local.N, producer.HiddenPublic(local),
		chained.N, chained.Tags[0], producer.HiddenPublic(chained),
		ptrLocal.N, producer.HiddenPublic(*ptrLocal),
		sliceLocal[0].N, producer.HiddenPublic(sliceLocal[0]),
		rows[0].N, producer.HiddenAliasRows(rows),
		gDirect.Value, gDirect.Count, producer.HiddenGeneric(gDirect),
		gPtr.Value, gPtr.Count, producer.HiddenGeneric(*gPtr),
		gOpt.Value ?? -1, gOpt.Count, producer.HiddenGeneric(gOpt),
		gLocal.Value, gLocal.Count, producer.HiddenGeneric(gLocal),
		gParam.Value, gParam.Count, producer.HiddenGeneric(gParam),
		gSpread.Value, gSpread.Count, producer.HiddenGeneric(gSpread),
		gSpreadPtr.Value, gSpreadPtr.Count, producer.HiddenGeneric(*gSpreadPtr),
	)
}
`)

	run := func(t *testing.T, workdir, tool string, args ...string) string {
		t.Helper()
		cmd := testenv.Command(t, tool, args...)
		cmd.Dir = workdir
		cmd.Env = append(archDiffEnv(cmd, runtime.GOOS, runtime.GOARCH), "GOPROXY=off", "GOSUMDB=off", "GOTOOLCHAIN=local")
		var stderr bytes.Buffer
		cmd.Stderr = &stderr
		out, err := cmd.Output()
		if err != nil {
			t.Fatalf("%s %v: %v\nstdout:\n%s\nstderr:\n%s", tool, args, err, out, stderr.Bytes())
		}
		return strings.TrimSpace(string(out))
	}
	const want = "17 23 17 23 17 17 23 41 23 17 23 19 29 3 31 37 4 31 37 5 31 37 6 31 37 ok 31 37 8 31 37 9 31 37"
	t.Run("native", func(t *testing.T) {
		if got := run(t, dir, logosTool, "run", "-p=1", "-buildvcs=false", "."); got != want {
			t.Fatalf("native output = %q, want %q", got, want)
		}
	})
	t.Run("ejected", func(t *testing.T) {
		out := filepath.Join(t.TempDir(), "ejected")
		run(t, dir, logosTool, "eject", "-o", out)
		if got := run(t, out, testenv.GoToolPath(t), "run", "-p=1", "-buildvcs=false", "."); got != want {
			t.Fatalf("ejected output = %q, want %q", got, want)
		}
	})
}

func TestCompileForwardedMapKeyAndPrivateTypeArgAliasDefaults(t *testing.T) {
	testenv.MustHaveGoBuild(t)
	testenv.MustHaveExec(t)
	logosTool := wasmLogos(t)

	dir := t.TempDir()
	mustWrite := func(rel, content string) {
		t.Helper()
		full := filepath.Join(dir, rel)
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	mustWrite("go.mod", "module example.com/mapandprivate\n\ngo 1.27\n")
	mustWrite("pkga/key.lgo", `package pkga

type Key = struct {
	ID     int = 11
	hidden int = 13
}

type BaseRow[T any] = struct {
	Value  T
	Count  int = 31
	hidden int = 37
}

func HiddenKey(k Key) int { return k.hidden }
func HiddenBase[T any](r BaseRow[T]) int { return r.hidden }
`)
	mustWrite("pkgb/aliases.lgo", `package pkgb

import "example.com/mapandprivate/pkga"

type secret int

type row[T any] = struct {
	V      T
	N      int = 17
	hidden int = 23
}

type rows[T any] = []struct {
	V      T
	N      int = 29
	hidden int = 41
}

type Public = row[secret]
type PublicRows = rows[secret]
type CrossPublic = pkga.BaseRow[secret]
type UnusedParam[T any] = struct {
	N      int = 43
	hidden int = 47
}
type PublicUnused = UnusedParam[secret]

type RowsMap = map[pkga.Key]struct {
	Score  int = 19
	hidden int = 53
}

type ForwardedMap = RowsMap

func HiddenPublic(r Public) int { return r.hidden }
func HiddenPublicRows(r PublicRows) int { return r[0].hidden }
func HiddenCross(r CrossPublic) int { return pkga.HiddenBase(r) }
func HiddenUnused(r PublicUnused) int { return r.hidden }
func HiddenMapVal(m RowsMap) (int, int, int, int) {
	for k, v := range m {
		return k.ID, pkga.HiddenKey(k), v.Score, v.hidden
	}
	return -1, -1, -1, -1
}
`)
	mustWrite("main.lgo", `package main

import (
	"fmt"

	"example.com/mapandprivate/pkgb"
)

type LocalForwardedMap = pkgb.ForwardedMap

func main() {
	p := pkgb.Public{}
	pPtr := &pkgb.Public{N: 59}
	pSlice := []pkgb.Public{{}}
	pSpread := pkgb.Public{..p, N: 61}
	pr := pkgb.PublicRows{{}}
	cp := pkgb.CrossPublic{}
	cpSpread := &pkgb.CrossPublic{..cp, Count: 67}
	pu := pkgb.PublicUnused{}

	m1 := pkgb.RowsMap{{}: {}}
	m2 := pkgb.ForwardedMap{{}: {}}
	m3 := LocalForwardedMap{{}: {}}
	k1, hk1, v1, hv1 := pkgb.HiddenMapVal(m1)
	k2, hk2, v2, hv2 := pkgb.HiddenMapVal(m2)
	k3, hk3, v3, hv3 := pkgb.HiddenMapVal(m3)

	fmt.Println(
		p.N, pkgb.HiddenPublic(p),
		pPtr.N, pkgb.HiddenPublic(*pPtr),
		pSlice[0].N, pkgb.HiddenPublic(pSlice[0]),
		pSpread.N, pkgb.HiddenPublic(pSpread),
		pr[0].N, pkgb.HiddenPublicRows(pr),
		cp.Count, pkgb.HiddenCross(cp),
		cpSpread.Count, pkgb.HiddenCross(*cpSpread),
		pu.N, pkgb.HiddenUnused(pu),
		k1, hk1, v1, hv1,
		k2, hk2, v2, hv2,
		k3, hk3, v3, hv3,
	)
}
`)

	run := func(t *testing.T, workdir, tool string, args ...string) string {
		t.Helper()
		cmd := testenv.Command(t, tool, args...)
		cmd.Dir = workdir
		cmd.Env = append(archDiffEnv(cmd, runtime.GOOS, runtime.GOARCH), "GOPROXY=off", "GOSUMDB=off", "GOTOOLCHAIN=local")
		var stderr bytes.Buffer
		cmd.Stderr = &stderr
		out, err := cmd.Output()
		if err != nil {
			t.Fatalf("%s %v: %v\nstdout:\n%s\nstderr:\n%s", tool, args, err, out, stderr.Bytes())
		}
		return strings.TrimSpace(string(out))
	}
	const want = "17 23 59 23 17 23 61 23 29 41 31 37 67 37 43 47 11 13 19 53 11 13 19 53 11 13 19 53"
	t.Run("native", func(t *testing.T) {
		if got := run(t, dir, logosTool, "run", "-p=1", "-buildvcs=false", "."); got != want {
			t.Fatalf("native output = %q, want %q", got, want)
		}
	})
	t.Run("ejected", func(t *testing.T) {
		out := filepath.Join(t.TempDir(), "ejected")
		run(t, dir, logosTool, "eject", "-o", out)
		if got := run(t, out, testenv.GoToolPath(t), "run", "-p=1", "-buildvcs=false", "."); got != want {
			t.Fatalf("ejected output = %q, want %q", got, want)
		}
	})
}
