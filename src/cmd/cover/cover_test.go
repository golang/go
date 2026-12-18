// Copyright 2013 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main_test

import (
	"bufio"
	"bytes"
	cmdcover "cmd/cover"
	"cmp"
	"flag"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"internal/testenv"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
)

const (
	// Data directory, also the package directory for the test.
	testdata = "testdata"
)

// testcover returns the path to the cmd/cover binary that we are going to
// test. At one point this was created via "go build"; we now reuse the unit
// test executable itself.
func testcover(t testing.TB) string {
	return testenv.Executable(t)
}

// testTempDir is a temporary directory created in TestMain.
var testTempDir string

// If set, this will preserve all the tmpdir files from the test run.
var debug = flag.Bool("debug", false, "keep tmpdir files for debugging")

// TestMain used here so that we can leverage the test executable
// itself as a cmd/cover executable; compare to similar usage in
// the cmd/go tests.
func TestMain(m *testing.M) {
	if os.Getenv("CMDCOVER_TOOLEXEC") != "" {
		// When CMDCOVER_TOOLEXEC is set, the test binary is also
		// running as a -toolexec wrapper.
		tool := strings.TrimSuffix(filepath.Base(os.Args[1]), ".exe")
		if tool == "cover" {
			// Inject this test binary as cmd/cover in place of the
			// installed tool, so that the go command's invocations of
			// cover produce coverage for the configuration in which
			// the test was built.
			os.Args = os.Args[1:]
			cmdcover.Main()
		} else {
			cmd := exec.Command(os.Args[1], os.Args[2:]...)
			cmd.Stdout = os.Stdout
			cmd.Stderr = os.Stderr
			if err := cmd.Run(); err != nil {
				os.Exit(1)
			}
		}
		os.Exit(0)
	}
	if os.Getenv("CMDCOVER_TEST_RUN_MAIN") != "" {
		// When CMDCOVER_TEST_RUN_MAIN is set, we're reusing the test
		// binary as cmd/cover. In this case we run the main func exported
		// via export_test.go, and exit; CMDCOVER_TEST_RUN_MAIN is set below
		// for actual test invocations.
		cmdcover.Main()
		os.Exit(0)
	}
	flag.Parse()
	topTmpdir, err := os.MkdirTemp("", "cmd-cover-test-")
	if err != nil {
		log.Fatal(err)
	}
	testTempDir = topTmpdir
	if !*debug {
		defer os.RemoveAll(topTmpdir)
	} else {
		fmt.Fprintf(os.Stderr, "debug: preserving tmpdir %s\n", topTmpdir)
	}
	os.Setenv("CMDCOVER_TEST_RUN_MAIN", "normal")
	m.Run()
}

var tdmu sync.Mutex
var tdcount int

func tempDir(t *testing.T) string {
	tdmu.Lock()
	dir := filepath.Join(testTempDir, fmt.Sprintf("%03d", tdcount))
	tdcount++
	if err := os.Mkdir(dir, 0777); err != nil {
		t.Fatal(err)
	}
	defer tdmu.Unlock()
	return dir
}

// TestCoverWithToolExec runs a set of subtests that all make use of a
// "-toolexec" wrapper program to invoke the cover test executable
// itself via "go test -cover".
func TestCoverWithToolExec(t *testing.T) {
	toolexecArg := "-toolexec=" + testcover(t)

	t.Run("CoverHTML", func(t *testing.T) {
		testCoverHTML(t, toolexecArg)
	})
	t.Run("HtmlUnformatted", func(t *testing.T) {
		testHtmlUnformatted(t, toolexecArg)
	})

	t.Run("HtmlCss", func(t *testing.T) {
		testHtmlCss(t, toolexecArg)
	})

	t.Run("FuncWithDuplicateLines", func(t *testing.T) {
		testFuncWithDuplicateLines(t, toolexecArg)
	})
	t.Run("MissingTrailingNewlineIssue58370", func(t *testing.T) {
		testMissingTrailingNewlineIssue58370(t, toolexecArg)
	})
}

// Execute this command sequence:
//
//	replace the word LINE with the line number < testdata/test.go > testdata/test_line.go
//	testcover -mode=count -var=CoverTest -o ./testdata/test_cover.go testdata/test_line.go
//	go run ./testdata/main.go ./testdata/test.go
func TestCover(t *testing.T) {
	testenv.MustHaveGoRun(t)
	t.Parallel()
	dir := tempDir(t)

	// Read in the test file (testTest) and write it, with LINEs specified, to coverInput.
	testTest := filepath.Join(testdata, "test.go")
	file, err := os.ReadFile(testTest)
	if err != nil {
		t.Fatal(err)
	}
	lines := bytes.Split(file, []byte("\n"))
	for i, line := range lines {
		lines[i] = bytes.ReplaceAll(line, []byte("LINE"), []byte(fmt.Sprint(i+1)))
	}

	// Add a function that is not gofmt'ed. This used to cause a crash.
	// We don't put it in test.go because then we would have to gofmt it.
	// Issue 23927.
	lines = append(lines, []byte("func unFormatted() {"),
		[]byte("\tif true {"),
		[]byte("\t}else{"),
		[]byte("\t}"),
		[]byte("}"))
	lines = append(lines, []byte("func unFormatted2(b bool) {if b{}else{}}"))

	coverInput := filepath.Join(dir, "test_line.go")
	if err := os.WriteFile(coverInput, bytes.Join(lines, []byte("\n")), 0666); err != nil {
		t.Fatal(err)
	}

	// testcover -mode=count -var=thisNameMustBeVeryLongToCauseOverflowOfCounterIncrementStatementOntoNextLineForTest -o ./testdata/test_cover.go testdata/test_line.go
	coverOutput := filepath.Join(dir, "test_cover.go")
	cmd := testenv.Command(t, testcover(t), "-mode=count", "-var=thisNameMustBeVeryLongToCauseOverflowOfCounterIncrementStatementOntoNextLineForTest", "-o", coverOutput, coverInput)
	run(cmd, t)

	cmd = testenv.Command(t, testcover(t), "-mode=set", "-var=Not_an-identifier", "-o", coverOutput, coverInput)
	err = cmd.Run()
	if err == nil {
		t.Error("Expected cover to fail with an error")
	}

	// Copy testmain to tmpdir, so that it is in the same directory
	// as coverOutput.
	testMain := filepath.Join(testdata, "main.go")
	b, err := os.ReadFile(testMain)
	if err != nil {
		t.Fatal(err)
	}
	tmpTestMain := filepath.Join(dir, "main.go")
	if err := os.WriteFile(tmpTestMain, b, 0444); err != nil {
		t.Fatal(err)
	}

	// go run ./testdata/main.go ./testdata/test.go
	cmd = testenv.Command(t, testenv.GoToolPath(t), "run", tmpTestMain, coverOutput)
	run(cmd, t)

	file, err = os.ReadFile(coverOutput)
	if err != nil {
		t.Fatal(err)
	}
	// compiler directive must appear right next to function declaration.
	if got, err := regexp.MatchString(".*\n//go:nosplit\nfunc someFunction().*", string(file)); err != nil || !got {
		t.Error("misplaced compiler directive")
	}
	// "go:linkname" compiler directive should be present.
	if got, err := regexp.MatchString(`.*go\:linkname some\_name some\_name.*`, string(file)); err != nil || !got {
		t.Error("'go:linkname' compiler directive not found")
	}

	// Other comments should be preserved too.
	c := ".*// This comment didn't appear in generated go code.*"
	if got, err := regexp.MatchString(c, string(file)); err != nil || !got {
		t.Errorf("non compiler directive comment %q not found", c)
	}
}

// TestDirectives checks that compiler directives are preserved and positioned
// correctly. Directives that occur before top-level declarations should remain
// above those declarations, even if they are not part of the block of
// documentation comments.
func TestDirectives(t *testing.T) {
	testenv.MustHaveExec(t)
	t.Parallel()

	// Read the source file and find all the directives. We'll keep
	// track of whether each one has been seen in the output.
	testDirectives := filepath.Join(testdata, "directives.go")
	source, err := os.ReadFile(testDirectives)
	if err != nil {
		t.Fatal(err)
	}
	sourceDirectives := findDirectives(source)

	// testcover -mode=atomic ./testdata/directives.go
	cmd := testenv.Command(t, testcover(t), "-mode=atomic", testDirectives)
	cmd.Stderr = os.Stderr
	output, err := cmd.Output()
	if err != nil {
		t.Fatal(err)
	}

	// Check that all directives are present in the output.
	outputDirectives := findDirectives(output)
	foundDirective := make(map[string]bool)
	for _, p := range sourceDirectives {
		foundDirective[p.name] = false
	}
	for _, p := range outputDirectives {
		if found, ok := foundDirective[p.name]; !ok {
			t.Errorf("unexpected directive in output: %s", p.text)
		} else if found {
			t.Errorf("directive found multiple times in output: %s", p.text)
		}
		foundDirective[p.name] = true
	}
	for name, found := range foundDirective {
		if !found {
			t.Errorf("missing directive: %s", name)
		}
	}

	// Check that directives that start with the name of top-level declarations
	// come before the beginning of the named declaration and after the end
	// of the previous declaration.
	fset := token.NewFileSet()
	astFile, err := parser.ParseFile(fset, testDirectives, output, parser.SkipObjectResolution)
	if err != nil {
		t.Fatal(err)
	}

	prevEnd := 0
	for _, decl := range astFile.Decls {
		var name string
		switch d := decl.(type) {
		case *ast.FuncDecl:
			name = d.Name.Name
		case *ast.GenDecl:
			if len(d.Specs) == 0 {
				// An empty group declaration. We still want to check that
				// directives can be associated with it, so we make up a name
				// to match directives in the test data.
				name = "_empty"
			} else if spec, ok := d.Specs[0].(*ast.TypeSpec); ok {
				name = spec.Name.Name
			}
		}
		pos := fset.Position(decl.Pos()).Offset
		end := fset.Position(decl.End()).Offset
		if name == "" {
			prevEnd = end
			continue
		}
		for _, p := range outputDirectives {
			if !strings.HasPrefix(p.name, name) {
				continue
			}
			if p.offset < prevEnd || pos < p.offset {
				t.Errorf("directive %s does not appear before definition %s", p.text, name)
			}
		}
		prevEnd = end
	}
}

type directiveInfo struct {
	text   string // full text of the comment, not including newline
	name   string // text after //go:
	offset int    // byte offset of first slash in comment
}

func findDirectives(source []byte) []directiveInfo {
	var directives []directiveInfo
	directivePrefix := []byte("\n//go:")
	offset := 0
	for {
		i := bytes.Index(source[offset:], directivePrefix)
		if i < 0 {
			break
		}
		i++ // skip newline
		p := source[offset+i:]
		j := bytes.IndexByte(p, '\n')
		if j < 0 {
			// reached EOF
			j = len(p)
		}
		directive := directiveInfo{
			text:   string(p[:j]),
			name:   string(p[len(directivePrefix)-1 : j]),
			offset: offset + i,
		}
		directives = append(directives, directive)
		offset += i + j
	}
	return directives
}

// Makes sure that `cover -func=profile.cov` reports accurate coverage.
// Issue #20515.
func TestCoverFunc(t *testing.T) {
	// testcover -func ./testdata/profile.cov
	coverProfile := filepath.Join(testdata, "profile.cov")
	cmd := testenv.Command(t, testcover(t), "-func", coverProfile)
	out, err := cmd.Output()
	if err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			t.Logf("%s", ee.Stderr)
		}
		t.Fatal(err)
	}

	if got, err := regexp.Match(".*total:.*100.0.*", out); err != nil || !got {
		t.Logf("%s", out)
		t.Errorf("invalid coverage counts. got=(%v, %v); want=(true; nil)", got, err)
	}
}

// Check that cover produces correct HTML.
// Issue #25767.
func testCoverHTML(t *testing.T, toolexecArg string) {
	testenv.MustHaveGoRun(t)
	dir := tempDir(t)

	t.Parallel()

	// go test -coverprofile testdata/html/html.cov cmd/cover/testdata/html
	htmlProfile := filepath.Join(dir, "html.cov")
	cmd := testenv.Command(t, testenv.GoToolPath(t), "test", toolexecArg, "-coverprofile", htmlProfile, "cmd/cover/testdata/html")
	cmd.Env = append(cmd.Environ(), "CMDCOVER_TOOLEXEC=true")
	run(cmd, t)
	// testcover -html testdata/html/html.cov -o testdata/html/html.html
	htmlHTML := filepath.Join(dir, "html.html")
	cmd = testenv.Command(t, testcover(t), "-html", htmlProfile, "-o", htmlHTML)
	run(cmd, t)

	entireHTML, err := os.ReadFile(htmlHTML)
	if err != nil {
		t.Fatal(err)
	}

	// Check default CSS.
	if !bytes.Contains(entireHTML, []byte(`.cov0 { color: rgb(192, 0, 0) }`)) {
		t.Error("Default CSS not found in HTML")
	}

	// Extract the parts of the HTML with comment markers,
	// and compare against a golden file.
	var out strings.Builder
	scan := bufio.NewScanner(bytes.NewReader(entireHTML))
	in := false
	for scan.Scan() {
		line := scan.Text()
		if strings.Contains(line, "// START") {
			in = true
		}
		if in {
			fmt.Fprintln(&out, line)
		}
		if strings.Contains(line, "// END") {
			in = false
		}
	}
	if scan.Err() != nil {
		t.Error(scan.Err())
	}
	htmlGolden := filepath.Join(testdata, "html", "html.golden")
	golden, err := os.ReadFile(htmlGolden)
	if err != nil {
		t.Fatalf("reading golden file: %v", err)
	}
	// Ignore white space differences.
	// Break into lines, then compare by breaking into words.
	goldenLines := strings.Split(string(golden), "\n")
	outLines := strings.Split(out.String(), "\n")
	// Compare at the line level, stopping at first different line so
	// we don't generate tons of output if there's an inserted or deleted line.
	for i, goldenLine := range goldenLines {
		if i >= len(outLines) {
			t.Fatalf("output shorter than golden; stops before line %d: %s\n", i+1, goldenLine)
		}
		// Convert all white space to simple spaces, for easy comparison.
		goldenLine = strings.Join(strings.Fields(goldenLine), " ")
		outLine := strings.Join(strings.Fields(outLines[i]), " ")
		if outLine != goldenLine {
			t.Fatalf("line %d differs: got:\n\t%s\nwant:\n\t%s", i+1, outLine, goldenLine)
		}
	}
	if len(goldenLines) != len(outLines) {
		t.Fatalf("output longer than golden; first extra output line %d: %q\n", len(goldenLines)+1, outLines[len(goldenLines)])
	}
}

// Test HTML processing with a source file not run through gofmt.
// Issue #27350.
func testHtmlUnformatted(t *testing.T, toolexecArg string) {
	testenv.MustHaveGoRun(t)
	dir := tempDir(t)

	t.Parallel()

	htmlUDir := filepath.Join(dir, "htmlunformatted")
	htmlU := filepath.Join(htmlUDir, "htmlunformatted.go")
	htmlUTest := filepath.Join(htmlUDir, "htmlunformatted_test.go")
	htmlUProfile := filepath.Join(htmlUDir, "htmlunformatted.cov")
	htmlUHTML := filepath.Join(htmlUDir, "htmlunformatted.html")

	if err := os.Mkdir(htmlUDir, 0777); err != nil {
		t.Fatal(err)
	}

	if err := os.WriteFile(filepath.Join(htmlUDir, "go.mod"), []byte("module htmlunformatted\n"), 0666); err != nil {
		t.Fatal(err)
	}

	const htmlUContents = `
package htmlunformatted

var g int

func F() {
//line x.go:1
	{ { F(); goto lab } }
lab:
}`

	const htmlUTestContents = `package htmlunformatted`

	if err := os.WriteFile(htmlU, []byte(htmlUContents), 0444); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(htmlUTest, []byte(htmlUTestContents), 0444); err != nil {
		t.Fatal(err)
	}

	// go test -covermode=count -coverprofile TMPDIR/htmlunformatted.cov
	cmd := testenv.Command(t, testenv.GoToolPath(t), "test", "-test.v", toolexecArg, "-covermode=count", "-coverprofile", htmlUProfile)
	cmd.Env = append(cmd.Environ(), "CMDCOVER_TOOLEXEC=true")
	cmd.Dir = htmlUDir
	run(cmd, t)

	// testcover -html TMPDIR/htmlunformatted.cov -o unformatted.html
	cmd = testenv.Command(t, testcover(t), "-html", htmlUProfile, "-o", htmlUHTML)
	cmd.Dir = htmlUDir
	run(cmd, t)
}

// Check that cover produces HTML with specified CSS.
// Issue #64954.
func testHtmlCss(t *testing.T, toolexecArg string) {
	testenv.MustHaveGoRun(t)
	dir := tempDir(t)

	t.Parallel()

	const cssContent = "/* This is a test style sheet */\n"
	if err := os.WriteFile(filepath.Join(dir, "html.css"), []byte(cssContent), 0666); err != nil {
		t.Fatal(err)
	}

	// go test -coverprofile testdata/html/html.cov cmd/cover/testdata/html
	htmlProfile := filepath.Join(dir, "html.cov")
	cmd := testenv.Command(t, testenv.GoToolPath(t), "test", toolexecArg, "-coverprofile", htmlProfile, "cmd/cover/testdata/html")
	cmd.Env = append(cmd.Environ(), "CMDCOVER_TOOLEXEC=true")
	run(cmd, t)

	// testcover -html testdata/html/html.cov -css testdata/html/html.css -o testdata/html/html.html
	htmlCSS := filepath.Join(dir, "html.css")
	htmlHTML := filepath.Join(dir, "html.html")
	cmd = testenv.Command(t, testcover(t), "-html", htmlProfile, "-css", htmlCSS, "-o", htmlHTML)
	run(cmd, t)

	entireHTML, err := os.ReadFile(htmlHTML)
	if err != nil {
		t.Fatal(err)
	}

	defaultCssPos := bytes.Index(entireHTML, []byte(`.cov0 { color: rgb(192, 0, 0) }`))
	if defaultCssPos == -1 {
		t.Error("Default CSS not found in HTML")
	}

	cssPos := bytes.Index(entireHTML, []byte(cssContent))
	if cssPos == -1 {
		t.Error("Custom CSS not found in HTML")
	}

	if cssPos <= defaultCssPos {
		t.Error("Custom CSS does not override default CSS")
	}
}

// lineDupContents becomes linedup.go in testFuncWithDuplicateLines.
const lineDupContents = `
package linedup

var G int

func LineDup(c int) {
	for i := 0; i < c; i++ {
//line ld.go:100
		if i % 2 == 0 {
			G++
		}
		if i % 3 == 0 {
			G++; G++
		}
//line ld.go:100
		if i % 4 == 0 {
			G++; G++; G++
		}
		if i % 5 == 0 {
			G++; G++; G++; G++
		}
	}
}
`

// lineDupTestContents becomes linedup_test.go in testFuncWithDuplicateLines.
const lineDupTestContents = `
package linedup

import "testing"

func TestLineDup(t *testing.T) {
	LineDup(100)
}
`

// Test -func with duplicate //line directives with different numbers
// of statements.
func testFuncWithDuplicateLines(t *testing.T, toolexecArg string) {
	testenv.MustHaveGoRun(t)
	dir := tempDir(t)

	t.Parallel()

	lineDupDir := filepath.Join(dir, "linedup")
	lineDupGo := filepath.Join(lineDupDir, "linedup.go")
	lineDupTestGo := filepath.Join(lineDupDir, "linedup_test.go")
	lineDupProfile := filepath.Join(lineDupDir, "linedup.out")

	if err := os.Mkdir(lineDupDir, 0777); err != nil {
		t.Fatal(err)
	}

	if err := os.WriteFile(filepath.Join(lineDupDir, "go.mod"), []byte("module linedup\n"), 0666); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(lineDupGo, []byte(lineDupContents), 0444); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(lineDupTestGo, []byte(lineDupTestContents), 0444); err != nil {
		t.Fatal(err)
	}

	// go test -cover -covermode count -coverprofile TMPDIR/linedup.out
	cmd := testenv.Command(t, testenv.GoToolPath(t), "test", toolexecArg, "-cover", "-covermode", "count", "-coverprofile", lineDupProfile)
	cmd.Env = append(cmd.Environ(), "CMDCOVER_TOOLEXEC=true")
	cmd.Dir = lineDupDir
	run(cmd, t)

	// testcover -func=TMPDIR/linedup.out
	cmd = testenv.Command(t, testcover(t), "-func", lineDupProfile)
	cmd.Dir = lineDupDir
	run(cmd, t)
}

func run(c *exec.Cmd, t *testing.T) {
	t.Helper()
	t.Log("running", c.Args)
	out, err := c.CombinedOutput()
	if len(out) > 0 {
		t.Logf("%s", out)
	}
	if err != nil {
		t.Fatal(err)
	}
}

func runExpectingError(c *exec.Cmd, t *testing.T) string {
	t.Helper()
	t.Log("running", c.Args)
	out, err := c.CombinedOutput()
	if err == nil {
		return fmt.Sprintf("unexpected pass for %+v", c.Args)
	}
	return string(out)
}

// Test instrumentation of package that ends before an expected
// trailing newline following package clause. Issue #58370.
func testMissingTrailingNewlineIssue58370(t *testing.T, toolexecArg string) {
	testenv.MustHaveGoBuild(t)
	dir := tempDir(t)

	t.Parallel()

	noeolDir := filepath.Join(dir, "issue58370")
	noeolGo := filepath.Join(noeolDir, "noeol.go")
	noeolTestGo := filepath.Join(noeolDir, "noeol_test.go")

	if err := os.Mkdir(noeolDir, 0777); err != nil {
		t.Fatal(err)
	}

	if err := os.WriteFile(filepath.Join(noeolDir, "go.mod"), []byte("module noeol\n"), 0666); err != nil {
		t.Fatal(err)
	}
	const noeolContents = `package noeol`
	if err := os.WriteFile(noeolGo, []byte(noeolContents), 0444); err != nil {
		t.Fatal(err)
	}
	const noeolTestContents = `
package noeol
import "testing"
func TestCoverage(t *testing.T) { }
`
	if err := os.WriteFile(noeolTestGo, []byte(noeolTestContents), 0444); err != nil {
		t.Fatal(err)
	}

	// go test -covermode atomic
	cmd := testenv.Command(t, testenv.GoToolPath(t), "test", toolexecArg, "-covermode", "atomic")
	cmd.Env = append(cmd.Environ(), "CMDCOVER_TOOLEXEC=true")
	cmd.Dir = noeolDir
	run(cmd, t)
}

func TestSrcPathWithNewline(t *testing.T) {
	testenv.MustHaveExec(t)
	t.Parallel()

	// srcPath is intentionally not clean so that the path passed to testcover
	// will not normalize the trailing / to a \ on Windows.
	srcPath := t.TempDir() + string(filepath.Separator) + "\npackage main\nfunc main() { panic(string([]rune{'u', 'h', '-', 'o', 'h'}))\n/*/main.go"
	mainSrc := ` package main

func main() {
	/* nothing here */
	println("ok")
}
`
	if err := os.MkdirAll(filepath.Dir(srcPath), 0777); err != nil {
		t.Skipf("creating directory with bogus path: %v", err)
	}
	if err := os.WriteFile(srcPath, []byte(mainSrc), 0666); err != nil {
		t.Skipf("writing file with bogus directory: %v", err)
	}

	cmd := testenv.Command(t, testcover(t), "-mode=atomic", srcPath)
	cmd.Stderr = new(bytes.Buffer)
	out, err := cmd.Output()
	t.Logf("%v:\n%s", cmd, out)
	t.Logf("stderr:\n%s", cmd.Stderr)
	if err == nil {
		t.Errorf("unexpected success; want failure due to newline in file path")
	}
}

func TestAlignment(t *testing.T) {
	// Test that cover data structures are aligned appropriately. See issue 58936.
	testenv.MustHaveGoRun(t)
	t.Parallel()

	cmd := testenv.Command(t, testenv.GoToolPath(t), "test", "-cover", filepath.Join(testdata, "align.go"), filepath.Join(testdata, "align_test.go"))
	run(cmd, t)
}

// lineRange represents a coverage range as a pair of line numbers (1-indexed, inclusive).
type lineRange struct {
	start, end int
}

// parseBrackets strips bracket markers (U+00AB «, U+00BB ») from src,
// returning the cleaned Go source and a list of expected coverage ranges
// as line number pairs (1-indexed, inclusive).
func parseBrackets(src []byte) ([]byte, []lineRange) {
	const (
		open  = "\u00ab" // «
		close = "\u00bb" // »
	)
	var (
		cleaned []byte
		ranges  []lineRange
		stack   []int // stack of open marker byte positions in cleaned
	)
	i := 0
	for i < len(src) {
		if bytes.HasPrefix(src[i:], []byte(open)) {
			stack = append(stack, len(cleaned))
			i += len(open)
		} else if bytes.HasPrefix(src[i:], []byte(close)) {
			if len(stack) == 0 {
				panic("unmatched close bracket at offset " + strconv.Itoa(i))
			}
			startPos := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			endPos := len(cleaned)
			// Convert byte positions to line numbers.
			startLine := 1 + bytes.Count(cleaned[:startPos], []byte{'\n'})
			endLine := 1 + bytes.Count(cleaned[:endPos], []byte{'\n'})
			// If endPos is at the start of a line (after \n), the range
			// actually ended on the previous line.
			if endPos > 0 && cleaned[endPos-1] == '\n' {
				endLine--
			}
			if endLine < startLine {
				endLine = startLine
			}
			ranges = append(ranges, lineRange{startLine, endLine})
			i += len(close)
		} else {
			cleaned = append(cleaned, src[i])
			i++
		}
	}
	if len(stack) != 0 {
		panic("unmatched open bracket(s)")
	}
	return cleaned, ranges
}

// coverRanges runs the cover tool on src and returns the coverage ranges
// as line number pairs (1-indexed, inclusive).
func coverRanges(t *testing.T, src []byte) []lineRange {
	t.Helper()
	tmpdir := t.TempDir()
	srcPath := filepath.Join(tmpdir, "test.go")
	if err := os.WriteFile(srcPath, src, 0666); err != nil {
		t.Fatalf("writing test file: %v", err)
	}

	cmd := testenv.Command(t, testcover(t), "-mode=set", srcPath)
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("cover failed: %v\nOutput: %s", err, out)
	}

	outStr := string(out)
	// Skip the //line directive that cover adds at the top.
	if _, after, ok := strings.Cut(outStr, "\n"); ok {
		outStr = after
	}

	// Parse the coverage struct's Pos array to extract ranges.
	// Format: startLine, endLine, (endCol<<16)|startCol, // [index]
	re := regexp.MustCompile(`(\d+), (\d+), (0x[0-9a-f]+), // \[\d+\]`)
	matches := re.FindAllStringSubmatch(outStr, -1)

	var result []lineRange
	for _, m := range matches {
		startLine, _ := strconv.Atoi(m[1])
		endLine, _ := strconv.Atoi(m[2])
		var packed int
		fmt.Sscanf(m[3], "0x%x", &packed)
		endCol := (packed >> 16) & 0xFFFF
		startCol := packed & 0xFFFF
		// Skip zero-width ranges (comment-only or empty blocks).
		if startLine == endLine && startCol == endCol {
			continue
		}
		// The range [start, end) is half-open. When endCol==1, the
		// range reaches the beginning of endLine but includes no
		// content on it, so the last covered line is endLine-1.
		if endCol == 1 && endLine > startLine {
			endLine--
		}
		result = append(result, lineRange{startLine, endLine})
	}
	return result
}

// compareRanges is a test helper that compares got and want line ranges.
// Both slices are sorted before comparison since the cover tool's output
// order (AST walk order) may differ from source order (marker order).
func compareRanges(t *testing.T, src []byte, got, want []lineRange) {
	t.Helper()
	lines := strings.Split(string(src), "\n")
	snippet := func(r lineRange) string {
		start, end := r.start-1, r.end
		if start < 0 {
			start = 0
		}
		if end > len(lines) {
			end = len(lines)
		}
		s := strings.Join(lines[start:end], "\n")
		if len(s) > 120 {
			s = s[:117] + "..."
		}
		return s
	}

	sortRanges := func(rs []lineRange) []lineRange {
		s := append([]lineRange(nil), rs...)
		slices.SortFunc(s, func(a, b lineRange) int {
			if c := cmp.Compare(a.start, b.start); c != 0 {
				return c
			}
			return cmp.Compare(a.end, b.end)
		})
		return s
	}

	gotSorted := sortRanges(got)
	wantSorted := sortRanges(want)

	if len(gotSorted) != len(wantSorted) {
		t.Errorf("got %d ranges, want %d", len(gotSorted), len(wantSorted))
		for i, r := range gotSorted {
			t.Logf("  got[%d]: lines %d-%d %q", i, r.start, r.end, snippet(r))
		}
		for i, r := range wantSorted {
			t.Logf("  want[%d]: lines %d-%d %q", i, r.start, r.end, snippet(r))
		}
		return
	}
	for i := range wantSorted {
		if gotSorted[i] != wantSorted[i] {
			t.Errorf("range %d: got lines %d-%d %q, want lines %d-%d %q",
				i, gotSorted[i].start, gotSorted[i].end, snippet(gotSorted[i]),
				wantSorted[i].start, wantSorted[i].end, snippet(wantSorted[i]))
		}
	}
}

// TestCommentedOutCodeExclusion tests that comment-only and blank lines
// are excluded from coverage ranges using a bracket-marker testdata file.
func TestCommentedOutCodeExclusion(t *testing.T) {
	testenv.MustHaveGoBuild(t)

	markedSrc, err := os.ReadFile(filepath.Join(testdata, "ranges", "ranges.go"))
	if err != nil {
		t.Fatal(err)
	}
	src, want := parseBrackets(markedSrc)
	got := coverRanges(t, src)
	compareRanges(t, src, got, want)
}

// TestLineDirective verifies that //line directives don't affect coverage
// line number calculations (we use physical lines, not remapped ones).
func TestLineDirective(t *testing.T) {
	testenv.MustHaveGoBuild(t)

	// Source with //line directive that would remap lines if not handled correctly.
	testSrc := `package main

import "fmt"

func main() {
	//line other.go:100
«	x := 1
»	// comment that should be excluded
«	y := 2
»	//line other.go:200
«	fmt.Println(x, y)
»}`

	src, want := parseBrackets([]byte(testSrc))
	got := coverRanges(t, src)
	compareRanges(t, src, got, want)
}

// TestCommentExclusionBasic is a simple test verifying that a comment splits
// a single block into two separate coverage ranges.
func TestCommentExclusionBasic(t *testing.T) {
	testenv.MustHaveGoBuild(t)

	testSrc := `package main

func main() {
«	x := 1
»	// this comment should split the block
«	y := 2
»}`

	src, want := parseBrackets([]byte(testSrc))
	got := coverRanges(t, src)
	compareRanges(t, src, got, want)
}

// TestStatementCountsAfterCommentSplit verifies that splitting a basic block
// at blank or comment-only lines preserves the statement count of the block.
func TestStatementCountsAfterCommentSplit(t *testing.T) {
	testenv.MustHaveGoBuild(t)

	src := []byte(`package main

func main() {
	a := 1
	b := 2

	c := 3
	d := 4

	if a == 0 {
		return
	}

	println(a + b + c + d)
}`)
	tmpdir := t.TempDir()
	srcPath := filepath.Join(tmpdir, "test.go")
	if err := os.WriteFile(srcPath, src, 0666); err != nil {
		t.Fatal(err)
	}
	cmd := testenv.Command(t, testcover(t), "-mode=set", srcPath)
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("cover failed: %v\nOutput: %s", err, out)
	}

	re := regexp.MustCompile(`(?s)NumStmt: \[\d+\]uint16\{(.*?)\n\t\}`)
	m := re.FindSubmatch(out)
	if m == nil {
		t.Fatalf("NumStmt array not found in output:\n%s", out)
	}
	var got []int
	for _, entry := range regexp.MustCompile(`(?m)^\s*(\d+),`).FindAllSubmatch(m[1], -1) {
		n, err := strconv.Atoi(string(entry[1]))
		if err != nil {
			t.Fatal(err)
		}
		got = append(got, n)
	}
	want := []int{2, 2, 1, 1, 1}
	if !slices.Equal(got, want) {
		t.Errorf("NumStmt = %v, want %v", got, want)
	}
}

// TestBigInit tests that even if there is a large initialization section
// that the coverage variable is handled correctly. This was broken
// by CL 817081 which for large initialization sections caused the
// coverage variable to be initialized by an init function,
// which failed since the variable was marked read-only.
func TestBigInit(t *testing.T) {
	testenv.MustHaveGoBuild(t)
	t.Parallel()

	var src strings.Builder
	src.WriteString("package main\n\nimport \"fmt\"\n\n")
	const n = 2500
	for i := range n {
		fmt.Fprintf(&src, "var v%d = %d\n", i, i)
	}
	src.WriteString("var f = func() int { return 1 }()\n\n")
	fmt.Fprintf(&src, "func main() { fmt.Println(v0 + v%d + f - 1) }\n", n-1)

	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "cover.go"), []byte(src.String()), 0o644); err != nil {
		t.Fatal(err)
	}

	exe := filepath.Join(dir, "cover.exe")
	args := []string{"build", "-o", exe, "-cover"}
	cmd := testenv.Command(t, testenv.GoToolPath(t), "build", "-o", exe, "-cover", "cover.go")
	cmd.Dir = dir
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("go %v: %v\n%s", args, err, out)
	}
	cmd = testenv.Command(t, exe)
	cmd = testenv.CleanCmdEnv(cmd)
	cmd.Env = append(cmd.Env, "GOCOVERDIR="+dir)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if got, want := strings.TrimSpace(string(out)), fmt.Sprint(n-1); got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}
