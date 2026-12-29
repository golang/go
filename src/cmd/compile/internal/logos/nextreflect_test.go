// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package logos

import (
	"cmp"
	"internal/testenv"
	"slices"
	"strings"
	"testing"

	"cmd/compile/internal/syntax"
	"cmd/compile/internal/types2"
)

func lineColToByte(src []byte, line, col int) int {
	curLine := 1
	i := 0
	for i < len(src) && curLine < line {
		if src[i] == '\n' {
			curLine++
		}
		i++
	}
	return i + (col - 1)
}

func runNextSingleFile(t *testing.T, filename, src string) (string, []NextEdit, []NextTask) {
	t.Helper()
	var perrs []error
	file, err := syntax.Parse(syntax.NewFileBase(filename), strings.NewReader(src), func(err error) {
		perrs = append(perrs, err)
	}, nil, syntax.CheckBranches|syntax.LogosMode)
	if err != nil || len(perrs) > 0 || file == nil {
		t.Fatalf("parse %s failed: %v %v", filename, err, perrs)
	}
	info := &types2.Info{
		Types:              make(map[syntax.Expr]types2.TypeAndValue),
		StoreTypesInSyntax: true,
		Defs:               make(map[*syntax.Name]types2.Object),
		Uses:               make(map[*syntax.Name]types2.Object),
		Selections:         make(map[*syntax.SelectorExpr]*types2.Selection),
		Implicits:          make(map[syntax.Node]types2.Object),
		Scopes:             make(map[syntax.Node]*types2.Scope),
		Instances:          make(map[*syntax.Name]types2.Instance),
	}
	conf := &types2.Config{
		Importer:    newTestImporter(t),
		Logos:       true,
		LogosUnions: true,
	}
	if _, err := conf.Check("p", []*syntax.File{file}, info); err != nil {
		t.Fatalf("typecheck %s failed: %v", filename, err)
	}
	reps := ScanNext(info, []*syntax.File{file}, map[*syntax.File][]byte{file: []byte(src)}, map[*syntax.File]string{file: filename})
	if len(reps) != 1 {
		t.Fatalf("expected 1 file report, got %d", len(reps))
	}
	frep := reps[0]
	raw := []byte(src)
	type byteEdit struct {
		s, e int
		rep  string
	}
	bedits := make([]byteEdit, len(frep.Edits))
	for i, ed := range frep.Edits {
		bedits[i] = byteEdit{
			s:   lineColToByte(raw, ed.StartLine, ed.StartCol),
			e:   lineColToByte(raw, ed.EndLine, ed.EndCol),
			rep: ed.Replacement,
		}
	}
	slices.SortFunc(bedits, func(a, b byteEdit) int {
		return cmp.Compare(b.s, a.s)
	})
	for i := 1; i < len(bedits); i++ {
		if bedits[i].e > bedits[i-1].s {
			t.Fatalf("overlapping edits emitted: %+v vs %+v", bedits[i], bedits[i-1])
		}
	}
	out := slices.Clone(raw)
	for _, e := range bedits {
		tail := slices.Clone(out[e.e:])
		out = append(out[:e.s], []byte(e.rep)...)
		out = append(out, tail...)
	}
	return string(out), frep.Edits, frep.Tasks
}

func TestNextReflectComptimeRewrite(t *testing.T) {
	testenv.MustHaveGoBuild(t)

	t.Run("rewrites all static reflect queries and swaps reflect import", func(t *testing.T) {
		const src = `package p

import "reflect"

type Header struct {
	Magic uint32
	Count uint32
}

func describe[T any](h Header, arr [4]byte) (string, string, string, bool, int, uintptr, int, int) {
	reflect.TypeFor[Header]().Name()
	return reflect.TypeFor[Header]().Name(),
		reflect.TypeFor[Header]().String(),
		reflect.TypeFor[Header]().PkgPath(),
		reflect.TypeOf(h).Comparable(),
		reflect.TypeOf(h).NumField(),
		reflect.TypeFor[T]().Size(),
		reflect.TypeFor[T]().Align(),
		reflect.TypeOf(arr).Len()
}
`
		rewritten, edits, tasks := runNextSingleFile(t, "header.lgo", src)
		if len(tasks) != 0 {
			t.Fatalf("expected 0 fallback tasks, got %+v", tasks)
		}
		if len(edits) != 10 {
			t.Fatalf("expected 10 edits (9 queries + 1 import swap), got %d: %+v", len(edits), edits)
		}
		for _, wantSub := range []string{
			`import "comptime"`,
			`_ = comptime.TypeName[Header]()`,
			`comptime.TypeName[Header]()`,
			`comptime.TypeString[Header]()`,
			`comptime.PkgPath[Header]()`,
			`comptime.Comparable[Header]()`,
			`int(comptime.NumField[Header]())`,
			`uintptr(comptime.SizeOf[T]())`,
			`int(comptime.AlignOf[T]())`,
			`int(comptime.Len[[4]uint8]())`,
		} {
			if !strings.Contains(rewritten, wantSub) {
				t.Errorf("rewritten output missing %q:\n%s", wantSub, rewritten)
			}
		}
		if strings.Contains(rewritten, `"reflect"`) {
			t.Errorf("expected unused reflect import to be replaced:\n%s", rewritten)
		}
		_, _, tasks2 := runNextSingleFile(t, "header.lgo", rewritten)
		if len(tasks2) != 0 {
			t.Fatalf("unexpected tasks on second pass: %+v", tasks2)
		}
	})

	t.Run("preserves integer division typing on NumField", func(t *testing.T) {
		const src = `package p

import "reflect"

type One struct{ X int }

func half() any {
	return reflect.TypeFor[One]().NumField() / 2.0
}
`
		rewritten, _, _ := runNextSingleFile(t, "numdiv.lgo", src)
		if !strings.Contains(rewritten, `int(comptime.NumField[One]()) / 2.0`) {
			t.Fatalf("expected typed int(comptime.NumField[One]()) in division:\n%s", rewritten)
		}
		_, _, _ = runNextSingleFile(t, "numdiv.lgo", rewritten)
	})

	t.Run("removes unused reflect import when comptime is already imported", func(t *testing.T) {
		const src = `package p

import (
	"comptime"
	"reflect"
)

type Header struct{ X int }

func info() (string, bool) {
	p := false
	const if comptime.IsPointer[*Header]() {
		p = true
	}
	return reflect.TypeFor[Header]().Name(), p
}
`
		rewritten, edits, tasks := runNextSingleFile(t, "already.lgo", src)
		if len(tasks) != 0 || len(edits) != 2 {
			t.Fatalf("expected 2 edits (rewrite + reflect import removal) and 0 tasks, got edits=%+v tasks=%+v", edits, tasks)
		}
		if strings.Contains(rewritten, `"reflect"`) {
			t.Fatalf("expected unused reflect import to be removed:\n%s", rewritten)
		}
		_, _, _ = runNextSingleFile(t, "already.lgo", rewritten)
	})

	t.Run("protects package init order, local liveness, generic receiver methods, nested sprintf, and unspellable args", func(t *testing.T) {
		const src = `package p

import (
	"fmt"
	"reflect"
)

var initLabel = reflect.TypeOf(depValue).Name() + suffix
var suffix string
var depValue = initDep()

func initDep() int {
	suffix = " ready"
	return 1
}

type Box[T any] struct{ V T }

func (Box[T]) Name() string {
	return reflect.TypeFor[T]().Name()
}

var _ interface{ Name() string } = Box[int]{}

func strandedAndNested() (string, string, string) {
	fmt.Println("keep-fmt")
	x := 1
	a := reflect.TypeOf(x).Name() + reflect.TypeOf(x).String()
	b := fmt.Sprintf("type=%s", reflect.TypeFor[int]().Name())
	c := reflect.TypeFor[Box[struct{ x int }]]().String()
	return a, b, c
}
`
		rewritten, _, _ := runNextSingleFile(t, "guards.lgo", src)
		_, _, _ = runNextSingleFile(t, "guards.lgo", rewritten)
		if !strings.Contains(rewritten, `reflect.TypeOf(depValue).Name()`) {
			t.Fatalf("expected package-level TypeOf(depValue) to remain untouched to preserve init order:\n%s", rewritten)
		}
		if !strings.Contains(rewritten, `$"type={reflect.TypeFor[int]().Name()}"`) {
			t.Fatalf("expected outer fmt.Sprintf rewrite without overlapping inner edit:\n%s", rewritten)
		}
	})

	t.Run("skips map literals with key side effects or interface keys", func(t *testing.T) {
		const src = `package p

import "reflect"

func nextKey() int { return 1 }

func f(dyn any) (string, string) {
	return reflect.TypeOf(map[int]int{nextKey(): 0}).String(),
		reflect.TypeOf(map[any]int{dyn: 1}).String()
}
`
		_, edits, tasks := runNextSingleFile(t, "mappure.lgo", src)
		if len(edits) != 0 {
			t.Fatalf("expected 0 automatic edits on side-effecting/panicking map literals, got %+v", edits)
		}
		if len(tasks) != 2 {
			t.Fatalf("expected 2 ai-patch tasks for non-rewritable TypeOf calls, got %+v", tasks)
		}
	})

	t.Run("emits ai-patch task and keeps reflect import when dynamic reflection remains", func(t *testing.T) {
		const src = `package p

import "reflect"

type Item struct{ ID int }

func mixed(x any, it Item) (string, reflect.Type) {
	return reflect.TypeOf(it).Name(), reflect.TypeOf(x)
}
`
		rewritten, edits, tasks := runNextSingleFile(t, "mixed.lgo", src)
		if len(tasks) != 1 || tasks[0].Rule != nextRuleReflect {
			t.Fatalf("expected 1 reflect-comptime ai-patch task, got %+v", tasks)
		}
		if len(edits) != 2 {
			t.Fatalf("expected 2 edits (1 query + 1 import group), got %+v", edits)
		}
		if !strings.Contains(rewritten, `"comptime"`) || !strings.Contains(rewritten, `"reflect"`) {
			t.Fatalf("expected both comptime and reflect imports:\n%s", rewritten)
		}
		if !strings.Contains(rewritten, `comptime.TypeName[Item]()`) {
			t.Fatalf("expected Item query rewrite:\n%s", rewritten)
		}
	})

	t.Run("withholds numeric constant rewrite inside shifts and wrapping arithmetic", func(t *testing.T) {
		const src = `package p

import (
	"math/bits"
	"reflect"
)

type One struct{ X int }

func topBit() (uint, int, string) {
	return uint(reflect.TypeFor[One]().NumField() << (bits.UintSize - 1)),
		reflect.TypeFor[One]().NumField() + 1,
		reflect.TypeFor[One]().Name()
}

func safe() int { return reflect.TypeFor[One]().NumField() | 0 }

func bitwise() (int, int) {
	const shift = bits.UintSize - 1
	return ((((reflect.TypeFor[One]().NumField() | 0) & 1) ^ 0) &^ 0) << shift,
		(3 &^ (0 ^ (1 & (0 | reflect.TypeFor[One]().NumField())))) << shift
}
`
		rewritten, edits, tasks := runNextSingleFile(t, "shiftwrap.lgo", src)
		_, _, _ = runNextSingleFile(t, "shiftwrap.lgo", rewritten)
		if len(tasks) != 4 {
			t.Fatalf("expected 4 fallback tasks for wrapping shift/add/bitwise numeric queries, got %+v (edits=%+v)", tasks, edits)
		}
		if !strings.Contains(rewritten, `reflect.TypeFor[One]().NumField() << (bits.UintSize - 1)`) {
			t.Fatalf("expected shift query to remain non-constant:\n%s", rewritten)
		}
		if !strings.Contains(rewritten, `comptime.TypeName[One]()`) {
			t.Fatalf("expected string metadata query to rewrite:\n%s", rewritten)
		}
		if !strings.Contains(rewritten, `int(comptime.NumField[One]()) | 0`) {
			t.Fatalf("expected standalone bitwise control to rewrite:\n%s", rewritten)
		}
	})

	t.Run("keeps guarded field counts dynamic while rewriting known struct shapes", func(t *testing.T) {
		const src = `package p

import "reflect"

type Pair struct{ X, Y int }

type Box[T any] struct{ V T }

func count[T any]() int {
	if reflect.TypeFor[T]().Kind() != reflect.Struct {
		return 0
	}
	return reflect.TypeFor[T]().NumField()
}

func boxCount[T any]() int { return reflect.TypeFor[Box[T]]().NumField() }

func top() (int, int, int) {
	return count[int](), count[Pair](), boxCount[int]()
}
`
		rewritten, _, _ := runNextSingleFile(t, "guardedcount.lgo", src)
		if !strings.Contains(rewritten, "reflect.TypeFor[T]().NumField()") || !strings.Contains(rewritten, "int(comptime.NumField[Box[T]]())") {
			t.Fatalf("expected guarded NumField to stay dynamic and Box[T] NumField to rewrite:\n%s", rewritten)
		}
		again, _, _ := runNextSingleFile(t, "guardedcount.lgo", rewritten)
		if again != rewritten {
			t.Fatalf("expected second pass to be idempotent:\nfirst:\n%s\nsecond:\n%s", rewritten, again)
		}
	})

	t.Run("rewrites chained static queries, relational intrinsics, bits, kind string, and generic/chan/func/unsafe types", func(t *testing.T) {
		const src = `package p

import (
	"reflect"
	"unsafe"
)

type Box[T any] struct{ V T }

type Stringer interface{ String() string }

func (Box[T]) String() string { return "box" }

func inspectAll[T any](
	b Box[int],
	ch chan (<-chan int),
	fn func(int, ...string) (bool, error),
	up unsafe.Pointer,
	mp map[string]Box[int],
) (string, string, string, string, string, string, int, int, bool, bool, bool) {
	return reflect.TypeOf(b).Name(),
		reflect.TypeOf(ch).String(),
		reflect.TypeOf(fn).Kind().String(),
		reflect.TypeOf(up).PkgPath(),
		reflect.PointerTo(reflect.TypeOf(b)).Elem().Name(),
		reflect.SliceOf(reflect.TypeOf(mp).Key()).Elem().Name(),
		reflect.ValueOf(float64(1.5)).Type().Bits(),
		reflect.TypeFor[T]().FieldAlign(),
		reflect.TypeOf(b).Implements(reflect.TypeFor[Stringer]()),
		reflect.TypeOf(b).AssignableTo(reflect.TypeFor[any]()),
		reflect.TypeFor[int32]().ConvertibleTo(reflect.TypeFor[string]())
}
`
		rewritten, edits, tasks := runNextSingleFile(t, "expanded.lgo", src)
		if len(tasks) != 0 {
			t.Fatalf("expected 0 fallback tasks, got %+v", tasks)
		}
		if len(edits) != 12 {
			t.Fatalf("expected 12 edits (11 queries + 1 import swap), got %d: %+v", len(edits), edits)
		}
		if strings.Contains(rewritten, `"reflect"`) {
			t.Fatalf("expected reflect import to be replaced completely despite multi-ref queries:\n%s", rewritten)
		}
		for _, wantSub := range []string{
			`comptime.TypeName[Box[int]]()`,
			`comptime.TypeString[chan (<-chan int)]()`,
			`comptime.KindString[func(int, ...string) (bool, error)]()`,
			`comptime.PkgPath[unsafe.Pointer]()`,
			`comptime.TypeName[string]()`,
			`int(comptime.Bits[float64]())`,
			`int(comptime.AlignOf[T]())`,
			`comptime.Implements[Box[int], Stringer]()`,
			`comptime.AssignableTo[Box[int], any]()`,
			`comptime.ConvertibleTo[int32, string]()`,
		} {
			if !strings.Contains(rewritten, wantSub) {
				t.Errorf("rewritten output missing %q:\n%s", wantSub, rewritten)
			}
		}
		again, _, tasks2 := runNextSingleFile(t, "expanded.lgo", rewritten)
		if again != rewritten || len(tasks2) != 0 {
			t.Fatalf("expected idempotent compile-clean output, got tasks=%+v:\n%s", tasks2, again)
		}
	})
}
