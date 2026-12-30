// Copyright 2011 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package multipart

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"math"
	"net/textproto"
	"os"
	"strings"
	"testing"
)

func TestReadForm(t *testing.T) {
	b := strings.NewReader(strings.ReplaceAll(message, "\n", "\r\n"))
	r := NewReader(b, boundary)
	f, err := r.ReadForm(25)
	if err != nil {
		t.Fatal("ReadForm:", err)
	}
	defer f.RemoveAll()
	if g, e := f.Value["texta"][0], textaValue; g != e {
		t.Errorf("texta value = %q, want %q", g, e)
	}
	if g, e := f.Value["textb"][0], textbValue; g != e {
		t.Errorf("texta value = %q, want %q", g, e)
	}
	fd := testFile(t, f.File["filea"][0], "filea.txt", fileaContents)
	if _, ok := fd.(*os.File); ok {
		t.Error("file is *os.File, should not be")
	}
	fd.Close()
	fd = testFile(t, f.File["fileb"][0], "fileb.txt", filebContents)
	if _, ok := fd.(*os.File); !ok {
		t.Errorf("file has unexpected underlying type %T", fd)
	}
	fd.Close()
}

func TestReadFormWithNamelessFile(t *testing.T) {
	b := strings.NewReader(strings.ReplaceAll(messageWithFileWithoutName, "\n", "\r\n"))
	r := NewReader(b, boundary)
	f, err := r.ReadForm(25)
	if err != nil {
		t.Fatal("ReadForm:", err)
	}
	defer f.RemoveAll()

	if g, e := f.Value["hiddenfile"][0], filebContents; g != e {
		t.Errorf("hiddenfile value = %q, want %q", g, e)
	}
}

// Issue 58384: Handle ReadForm(math.MaxInt64)
func TestReadFormWitFileNameMaxMemoryOverflow(t *testing.T) {
	b := strings.NewReader(strings.ReplaceAll(messageWithFileName, "\n", "\r\n"))
	r := NewReader(b, boundary)
	f, err := r.ReadForm(math.MaxInt64)
	if err != nil {
		t.Fatalf("ReadForm(MaxInt64): %v", err)
	}
	defer f.RemoveAll()

	fd := testFile(t, f.File["filea"][0], "filea.txt", fileaContents)
	if _, ok := fd.(*os.File); ok {
		t.Error("file is *os.File, should not be")
	}
	fd.Close()
}

// Issue 40430: Handle ReadForm(math.MaxInt64)
func TestReadFormMaxMemoryOverflow(t *testing.T) {
	b := strings.NewReader(strings.ReplaceAll(messageWithTextContentType, "\n", "\r\n"))
	r := NewReader(b, boundary)
	f, err := r.ReadForm(math.MaxInt64)
	if err != nil {
		t.Fatalf("ReadForm(MaxInt64): %v", err)
	}
	if f == nil {
		t.Fatal("ReadForm(MaxInt64): missing form")
	}
	defer f.RemoveAll()

	if g, e := f.Value["texta"][0], textaValue; g != e {
		t.Errorf("texta value = %q, want %q", g, e)
	}
}

func TestReadFormWithTextContentType(t *testing.T) {
	// From https://github.com/golang/go/issues/24041
	b := strings.NewReader(strings.ReplaceAll(messageWithTextContentType, "\n", "\r\n"))
	r := NewReader(b, boundary)
	f, err := r.ReadForm(25)
	if err != nil {
		t.Fatal("ReadForm:", err)
	}
	defer f.RemoveAll()

	if g, e := f.Value["texta"][0], textaValue; g != e {
		t.Errorf("texta value = %q, want %q", g, e)
	}
}

func testFile(t *testing.T, fh *FileHeader, efn, econtent string) File {
	t.Helper()
	if fh.Filename != efn {
		t.Errorf("filename = %q, want %q", fh.Filename, efn)
	}
	if fh.Size != int64(len(econtent)) {
		t.Errorf("size = %d, want %d", fh.Size, len(econtent))
	}
	f, err := fh.Open()
	if err != nil {
		t.Fatal("opening file:", err)
	}
	b := new(strings.Builder)
	_, err = io.Copy(b, f)
	if err != nil {
		t.Fatal("copying contents:", err)
	}
	if g := b.String(); g != econtent {
		t.Errorf("contents = %q, want %q", g, econtent)
	}
	return f
}

const (
	fileaContents = "This is a test file."
	filebContents = "Another test file."
	textaValue    = "foo"
	textbValue    = "bar"
	boundary      = `MyBoundary`
)

const messageWithFileWithoutName = `
--MyBoundary
Content-Disposition: form-data; name="hiddenfile"; filename=""
Content-Type: text/plain

` + filebContents + `
--MyBoundary--
`

const messageWithFileName = `
--MyBoundary
Content-Disposition: form-data; name="filea"; filename="filea.txt"
Content-Type: text/plain

` + fileaContents + `
--MyBoundary--
`

const messageWithTextContentType = `
--MyBoundary
Content-Disposition: form-data; name="texta"
Content-Type: text/plain

` + textaValue + `
--MyBoundary--
`

const message = `
--MyBoundary
Content-Disposition: form-data; name="filea"; filename="filea.txt"
Content-Type: text/plain

` + fileaContents + `
--MyBoundary
Content-Disposition: form-data; name="fileb"; filename="fileb.txt"
Content-Type: text/plain

` + filebContents + `
--MyBoundary
Content-Disposition: form-data; name="texta"

` + textaValue + `
--MyBoundary
Content-Disposition: form-data; name="textb"

` + textbValue + `
--MyBoundary--
`

func TestReadForm_NoReadAfterEOF(t *testing.T) {
	maxMemory := int64(32) << 20
	boundary := `---------------------------8d345eef0d38dc9`
	body := `
-----------------------------8d345eef0d38dc9
Content-Disposition: form-data; name="version"

171
-----------------------------8d345eef0d38dc9--`

	mr := NewReader(&failOnReadAfterErrorReader{t: t, r: strings.NewReader(body)}, boundary)

	f, err := mr.ReadForm(maxMemory)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("Got: %#v", f)
}

// failOnReadAfterErrorReader is an io.Reader wrapping r.
// It fails t if any Read is called after a failing Read.
type failOnReadAfterErrorReader struct {
	t      *testing.T
	r      io.Reader
	sawErr error
}

func (r *failOnReadAfterErrorReader) Read(p []byte) (n int, err error) {
	if r.sawErr != nil {
		r.t.Fatalf("unexpected Read on Reader after previous read saw error %v", r.sawErr)
	}
	n, err = r.r.Read(p)
	r.sawErr = err
	return
}

// TestReadForm_NonFileMaxMemory asserts that the ReadForm maxMemory limit is applied
// while processing non-file form data as well as file form data.
func TestReadForm_NonFileMaxMemory(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping in -short mode")
	}
	n := 10 << 20
	largeTextValue := strings.Repeat("1", n)
	message := `--MyBoundary
Content-Disposition: form-data; name="largetext"

` + largeTextValue + `
--MyBoundary--
`
	testBody := strings.ReplaceAll(message, "\n", "\r\n")
	// Try parsing the form with increasing maxMemory values.
	// Changes in how we account for non-file form data may cause the exact point
	// where we change from rejecting the form as too large to accepting it to vary,
	// but we should see both successes and failures.
	const failWhenMaxMemoryLessThan = 128
	for maxMemory := int64(0); maxMemory < failWhenMaxMemoryLessThan*2; maxMemory += 16 {
		b := strings.NewReader(testBody)
		r := NewReader(b, boundary)
		f, err := r.ReadForm(maxMemory)
		if err != nil {
			continue
		}
		if g := f.Value["largetext"][0]; g != largeTextValue {
			t.Errorf("largetext mismatch: got size: %v, expected size: %v", len(g), len(largeTextValue))
		}
		f.RemoveAll()
		if maxMemory < failWhenMaxMemoryLessThan {
			t.Errorf("ReadForm(%v): no error, expect to hit memory limit when maxMemory < %v", maxMemory, failWhenMaxMemoryLessThan)
		}
		return
	}
	t.Errorf("ReadForm(x) failed for x < 1024, expect success")
}

// TestReadForm_MetadataTooLarge verifies that we account for the size of field names,
// MIME headers, and map entry overhead while limiting the memory consumption of parsed forms.
func TestReadForm_MetadataTooLarge(t *testing.T) {
	for _, test := range []struct {
		name string
		f    func(*Writer)
	}{{
		name: "large name",
		f: func(fw *Writer) {
			name := strings.Repeat("a", 10<<20)
			w, _ := fw.CreateFormField(name)
			w.Write([]byte("value"))
		},
	}, {
		name: "large MIME header",
		f: func(fw *Writer) {
			h := make(textproto.MIMEHeader)
			h.Set("Content-Disposition", `form-data; name="a"`)
			h.Set("X-Foo", strings.Repeat("a", 10<<20))
			w, _ := fw.CreatePart(h)
			w.Write([]byte("value"))
		},
	}, {
		name: "many parts",
		f: func(fw *Writer) {
			for i := 0; i < 110000; i++ {
				w, _ := fw.CreateFormField("f")
				w.Write([]byte("v"))
			}
		},
	}} {
		t.Run(test.name, func(t *testing.T) {
			var buf bytes.Buffer
			fw := NewWriter(&buf)
			test.f(fw)
			if err := fw.Close(); err != nil {
				t.Fatal(err)
			}
			fr := NewReader(&buf, fw.Boundary())
			_, err := fr.ReadForm(0)
			if err != ErrMessageTooLarge {
				t.Errorf("fr.ReadForm() = %v, want ErrMessageTooLarge", err)
			}
		})
	}
}

// TestReadForm_ManyFiles_Combined tests that a multipart form containing many files only
// results in a single on-disk file.
func TestReadForm_ManyFiles_Combined(t *testing.T) {
	const distinct = false
	testReadFormManyFiles(t, distinct)
}

// TestReadForm_ManyFiles_Distinct tests that setting GODEBUG=multipartfiles=distinct
// results in every file in a multipart form being placed in a distinct on-disk file.
func TestReadForm_ManyFiles_Distinct(t *testing.T) {
	t.Setenv("GODEBUG", "multipartfiles=distinct")
	const distinct = true
	testReadFormManyFiles(t, distinct)
}

func testReadFormManyFiles(t *testing.T, distinct bool) {
	var buf bytes.Buffer
	fw := NewWriter(&buf)
	const numFiles = 10
	for i := 0; i < numFiles; i++ {
		name := fmt.Sprint(i)
		w, err := fw.CreateFormFile(name, name)
		if err != nil {
			t.Fatal(err)
		}
		w.Write([]byte(name))
	}
	if err := fw.Close(); err != nil {
		t.Fatal(err)
	}
	fr := NewReader(&buf, fw.Boundary())
	fr.tempDir = t.TempDir()
	form, err := fr.ReadForm(0)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < numFiles; i++ {
		name := fmt.Sprint(i)
		if got := len(form.File[name]); got != 1 {
			t.Fatalf("form.File[%q] has %v entries, want 1", name, got)
		}
		fh := form.File[name][0]
		file, err := fh.Open()
		if err != nil {
			t.Fatalf("form.File[%q].Open() = %v", name, err)
		}
		if distinct {
			if _, ok := file.(*os.File); !ok {
				t.Fatalf("form.File[%q].Open: %T, want *os.File", name, file)
			}
		}
		got, err := io.ReadAll(file)
		file.Close()
		if string(got) != name || err != nil {
			t.Fatalf("read form.File[%q]: %q, %v; want %q, nil", name, string(got), err, name)
		}
	}
	dir, err := os.Open(fr.tempDir)
	if err != nil {
		t.Fatal(err)
	}
	defer dir.Close()
	names, err := dir.Readdirnames(0)
	if err != nil {
		t.Fatal(err)
	}
	wantNames := 1
	if distinct {
		wantNames = numFiles
	}
	if len(names) != wantNames {
		t.Fatalf("temp dir contains %v files; want 1", len(names))
	}
	if err := form.RemoveAll(); err != nil {
		t.Fatalf("form.RemoveAll() = %v", err)
	}
	names, err = dir.Readdirnames(0)
	if err != nil {
		t.Fatal(err)
	}
	if len(names) != 0 {
		t.Fatalf("temp dir contains %v files; want 0", len(names))
	}
}

func TestReadFormLimits(t *testing.T) {
	for _, test := range []struct {
		values           int
		files            int
		extraKeysPerFile int
		wantErr          error
		godebug          string
	}{
		{values: 1000},
		{values: 1001, wantErr: ErrMessageTooLarge},
		{values: 500, files: 500},
		{values: 501, files: 500, wantErr: ErrMessageTooLarge},
		{files: 1000},
		{files: 1001, wantErr: ErrMessageTooLarge},
		{files: 1, extraKeysPerFile: 9998}, // plus Content-Disposition and Content-Type
		{files: 1, extraKeysPerFile: 10000, wantErr: ErrMessageTooLarge},
		{godebug: "multipartmaxparts=100", values: 100},
		{godebug: "multipartmaxparts=100", values: 101, wantErr: ErrMessageTooLarge},
		{godebug: "multipartmaxheaders=100", files: 2, extraKeysPerFile: 48},
		{godebug: "multipartmaxheaders=100", files: 2, extraKeysPerFile: 50, wantErr: ErrMessageTooLarge},
	} {
		name := fmt.Sprintf("values=%v/files=%v/extraKeysPerFile=%v", test.values, test.files, test.extraKeysPerFile)
		if test.godebug != "" {
			name += fmt.Sprintf("/godebug=%v", test.godebug)
		}
		t.Run(name, func(t *testing.T) {
			if test.godebug != "" {
				t.Setenv("GODEBUG", test.godebug)
			}
			var buf bytes.Buffer
			fw := NewWriter(&buf)
			for i := 0; i < test.values; i++ {
				w, _ := fw.CreateFormField(fmt.Sprintf("field%v", i))
				fmt.Fprintf(w, "value %v", i)
			}
			for i := 0; i < test.files; i++ {
				h := make(textproto.MIMEHeader)
				h.Set("Content-Disposition",
					fmt.Sprintf(`form-data; name="file%v"; filename="file%v"`, i, i))
				h.Set("Content-Type", "application/octet-stream")
				for j := 0; j < test.extraKeysPerFile; j++ {
					h.Set(fmt.Sprintf("k%v", j), "v")
				}
				w, _ := fw.CreatePart(h)
				fmt.Fprintf(w, "value %v", i)
			}
			if err := fw.Close(); err != nil {
				t.Fatal(err)
			}
			fr := NewReader(bytes.NewReader(buf.Bytes()), fw.Boundary())
			form, err := fr.ReadForm(1 << 10)
			if err == nil {
				defer form.RemoveAll()
			}
			if err != test.wantErr {
				t.Errorf("ReadForm = %v, want %v", err, test.wantErr)
			}
		})
	}
}

func TestReadFormEndlessHeaderLine(t *testing.T) {
	for _, test := range []struct {
		name   string
		prefix string
	}{{
		name:   "name",
		prefix: "X-",
	}, {
		name:   "value",
		prefix: "X-Header: ",
	}, {
		name:   "continuation",
		prefix: "X-Header: foo\r\n  ",
	}} {
		t.Run(test.name, func(t *testing.T) {
			const eol = "\r\n"
			s := `--boundary` + eol
			s += `Content-Disposition: form-data; name="a"` + eol
			s += `Content-Type: text/plain` + eol
			s += test.prefix
			fr := io.MultiReader(
				strings.NewReader(s),
				neverendingReader('X'),
			)
			r := NewReader(fr, "boundary")
			_, err := r.ReadForm(1 << 20)
			if err != ErrMessageTooLarge {
				t.Fatalf("ReadForm(1 << 20): %v, want ErrMessageTooLarge", err)
			}
		})
	}
}

type neverendingReader byte

func (r neverendingReader) Read(p []byte) (n int, err error) {
	for i := range p {
		p[i] = byte(r)
	}
	return len(p), nil
}

func BenchmarkReadForm(b *testing.B) {
	for _, test := range []struct {
		name string
		form func(fw *Writer, count int)
	}{{
		name: "fields",
		form: func(fw *Writer, count int) {
			for i := 0; i < count; i++ {
				w, _ := fw.CreateFormField(fmt.Sprintf("field%v", i))
				fmt.Fprintf(w, "value %v", i)
			}
		},
	}, {
		name: "files",
		form: func(fw *Writer, count int) {
			for i := 0; i < count; i++ {
				w, _ := fw.CreateFormFile(fmt.Sprintf("field%v", i), fmt.Sprintf("file%v", i))
				fmt.Fprintf(w, "value %v", i)
			}
		},
	}} {
		b.Run(test.name, func(b *testing.B) {
			for _, maxMemory := range []int64{
				0,
				1 << 20,
			} {
				var buf bytes.Buffer
				fw := NewWriter(&buf)
				test.form(fw, 10)
				if err := fw.Close(); err != nil {
					b.Fatal(err)
				}
				b.Run(fmt.Sprintf("maxMemory=%v", maxMemory), func(b *testing.B) {
					b.ReportAllocs()
					for i := 0; i < b.N; i++ {
						fr := NewReader(bytes.NewReader(buf.Bytes()), fw.Boundary())
						form, err := fr.ReadForm(maxMemory)
						if err != nil {
							b.Fatal(err)
						}
						form.RemoveAll()
					}

				})
			}
		})
	}
}

func TestReadFormZeroMaxMemory(t *testing.T) {
	var buf bytes.Buffer
	fw := NewWriter(&buf)
	if err := fw.WriteField("texta", textaValue); err != nil {
		t.Fatal(err)
	}
	if _, err := fw.CreateFormFile("empty", "empty.txt"); err != nil {
		t.Fatal(err)
	}
	if err := fw.Close(); err != nil {
		t.Fatal(err)
	}

	r := NewReader(bytes.NewReader(buf.Bytes()), fw.Boundary())
	r.tempDir = t.TempDir()
	f, err := r.ReadForm(0)
	if err != nil {
		t.Fatalf("ReadForm(0): %v", err)
	}
	defer f.RemoveAll()

	if got := f.Value["texta"]; len(got) != 1 || got[0] != textaValue {
		t.Errorf("Value[texta] = %q, want %q", got, []string{textaValue})
	}
	fd := testFile(t, f.File["empty"][0], "empty.txt", "")
	fd.Close()
	if entries, err := os.ReadDir(r.tempDir); err != nil || len(entries) != 0 {
		t.Errorf("tempDir entries = %v, %v; want 0 entries", len(entries), err)
	}
}

func TestReadFormWithLimits(t *testing.T) {
	type part struct {
		name     string
		filename string
		headers  textproto.MIMEHeader
		content  string
	}
	filePartWithExtraHeaders := func(name, content string, extraHeaders int) part {
		h := make(textproto.MIMEHeader)
		h.Set("Content-Disposition", FileContentDisposition(name, name))
		h.Set("Content-Type", "application/octet-stream")
		for i := range extraHeaders {
			h.Set(fmt.Sprintf("X-Extra-%d", i), "v")
		}
		return part{headers: h, content: content}
	}
	makeForm := func(parts ...part) string {
		var buf bytes.Buffer
		w := NewWriter(&buf)
		w.SetBoundary(boundary)
		for _, p := range parts {
			var (
				pw  io.Writer
				err error
			)
			name := p.name
			if name == "" {
				name = "field"
			}
			switch {
			case p.headers != nil:
				pw, err = w.CreatePart(p.headers)
			case p.filename != "":
				pw, err = w.CreateFormFile(name, p.filename)
			default:
				pw, err = w.CreateFormField(name)
			}
			if err != nil {
				t.Fatal(err)
			}
			if _, err := pw.Write([]byte(p.content)); err != nil {
				t.Fatal(err)
			}
		}
		if err := w.Close(); err != nil {
			t.Fatal(err)
		}
		return buf.String()
	}

	for _, tc := range []struct {
		desc          string
		godebug       string
		parts         []part
		limits        FormLimits
		wantErr       error
		wantValues    map[string]string
		wantFiles     map[string]string
		wantTempFiles int
		checkForm     func(t *testing.T, f *Form)
	}{
		{
			desc:    "disabled by negative MaxMemory",
			parts:   {{content: "hello"}},
			limits:  {MaxMemory: -1},
			wantErr: ErrMessageTooLarge,
		},
		{
			desc:    "disabled by negative MaxMemory on empty form",
			parts:   {},
			limits:  {MaxMemory: -1},
			wantErr: ErrMessageTooLarge,
		},
		{
			desc:    "disabled by negative MaxPartCount",
			parts:   {{content: "hello"}},
			limits:  {MaxPartCount: -1},
			wantErr: ErrMessageTooLarge,
		},
		{
			desc: "default limits store files and values in memory",
			parts: {
				{name: "a", content: "val"},
				{name: "f", filename: "f", content: "hello"},
			},
			limits:     FormLimits{},
			wantValues: {"a": "val"},
			wantFiles:  {"f": "hello"},
		},
		{
			desc: "MaxInt64 MaxMemory",
			parts: {
				{name: "a", content: "val"},
				{name: "f", filename: "f", content: "hello"},
			},
			limits:     {MaxMemory: math.MaxInt64},
			wantValues: {"a": "val"},
			wantFiles:  {"f": "hello"},
		},
		{
			desc:    "MaxMemory exceeded by value",
			parts:   {{name: "a", content: strings.Repeat("x", 2000)}},
			limits:  {MaxMemory: 1000},
			wantErr: ErrMessageTooLarge,
		},
		{
			desc:    "MaxMemory accounts for FileHeader metadata",
			parts:   {{name: "f", filename: "f", content: strings.Repeat("x", 1500)}},
			limits:  {MaxMemory: 2000, MaxFileDisk: -1},
			wantErr: ErrMessageTooLarge,
		},
		{
			desc:      "empty file fits with negative MaxFileDisk",
			parts:     {{name: "f", filename: "f"}},
			limits:    {MaxMemory: 2000, MaxFileDisk: -1},
			wantFiles: {"f": ""},
		},
		{
			desc:          "default disk limit is permissive",
			parts:         {{name: "f", filename: "f", content: strings.Repeat("x", 5000)}},
			limits:        {MaxMemory: 2000},
			wantFiles:     {"f": strings.Repeat("x", 5000)},
			wantTempFiles: 1,
		},
		{
			desc:          "disk limit exact fit",
			parts:         {{name: "f", filename: "f", content: strings.Repeat("x", 5000)}},
			limits:        {MaxMemory: 2000, MaxFileDisk: 5000},
			wantFiles:     {"f": strings.Repeat("x", 5000)},
			wantTempFiles: 1,
		},
		{
			desc:    "disk limit exceeded in initial buffer",
			parts:   {{name: "f", filename: "f", content: strings.Repeat("x", 1500)}},
			limits:  {MaxMemory: 2000, MaxFileDisk: 500},
			wantErr: ErrMessageTooLarge,
		},
		{
			desc:    "disk limit exceeded while streaming to disk",
			parts:   {{name: "f", filename: "f", content: strings.Repeat("x", 1500)}},
			limits:  {MaxMemory: 2000, MaxFileDisk: 1499},
			wantErr: ErrMessageTooLarge,
		},
		{
			desc:    "disk limit exceeded across multiple copy chunks",
			parts:   {{name: "f", filename: "f", content: strings.Repeat("x", 50000)}},
			limits:  {MaxMemory: 2000, MaxFileDisk: 40000},
			wantErr: ErrMessageTooLarge,
		},
		{
			desc:    "negative MaxFileDisk rejects disk files",
			parts:   {{name: "f", filename: "f", content: strings.Repeat("x", 1500)}},
			limits:  {MaxMemory: 2000, MaxFileDisk: -1},
			wantErr: ErrMessageTooLarge,
		},
		{
			desc: "spill in-memory file to disk for later value",
			parts: {
				{name: "f", filename: "f", content: strings.Repeat("f", 2000)},
				{name: "a", content: strings.Repeat("a", 2000)},
			},
			limits:        {MaxMemory: 4000, MaxFileDisk: 2000},
			wantValues:    {"a": strings.Repeat("a", 2000)},
			wantFiles:     {"f": strings.Repeat("f", 2000)},
			wantTempFiles: 1,
		},
		{
			desc: "spill fails when MaxFileDisk exceeded",
			parts: {
				{name: "f", filename: "f", content: strings.Repeat("f", 2000)},
				{name: "a", content: strings.Repeat("a", 2000)},
			},
			limits:  {MaxMemory: 4000, MaxFileDisk: 1999},
			wantErr: ErrMessageTooLarge,
		},
		{
			desc: "spill fails when MaxMemory still exceeded after spilling",
			parts: {
				{name: "f", filename: "f", content: strings.Repeat("f", 2000)},
				{name: "a", content: strings.Repeat("a", 3000)},
			},
			limits:  {MaxMemory: 4000, MaxFileDisk: 10000},
			wantErr: ErrMessageTooLarge,
		},
		{
			desc: "spill subset of multiple files combined",
			parts: {
				{name: "f1", filename: "f1", content: strings.Repeat("1", 1000)},
				{name: "f2", filename: "f2", content: strings.Repeat("2", 1000)},
				{name: "f3", filename: "f3", content: strings.Repeat("3", 1000)},
				{name: "a", content: strings.Repeat("a", 2500)},
			},
			limits:     {MaxMemory: 8000, MaxFileDisk: 2000},
			wantValues: {"a": strings.Repeat("a", 2500)},
			wantFiles: {
				"f1": strings.Repeat("1", 1000),
				"f2": strings.Repeat("2", 1000),
				"f3": strings.Repeat("3", 1000),
			},
			wantTempFiles: 1,
		},
		{
			desc:    "spill subset of multiple files distinct",
			godebug: "multipartfiles=distinct",
			parts: {
				{name: "f1", filename: "f1", content: strings.Repeat("1", 1000)},
				{name: "f2", filename: "f2", content: strings.Repeat("2", 1000)},
				{name: "f3", filename: "f3", content: strings.Repeat("3", 1000)},
				{name: "a", content: strings.Repeat("a", 2500)},
			},
			limits:     {MaxMemory: 8000, MaxFileDisk: 2000},
			wantValues: {"a": strings.Repeat("a", 2500)},
			wantFiles: {
				"f1": strings.Repeat("1", 1000),
				"f2": strings.Repeat("2", 1000),
				"f3": strings.Repeat("3", 1000),
			},
			wantTempFiles: 2,
		},
		{
			desc: "spill small file then large file across multiple iterations",
			parts: {
				{name: "f1", filename: "f1", content: strings.Repeat("1", 3000)},
				{name: "f2", filename: "f2", content: strings.Repeat("2", 200)},
				{name: "a", content: strings.Repeat("a", 4000)},
			},
			limits:     {MaxMemory: 7500, MaxFileDisk: 3200},
			wantValues: {"a": strings.Repeat("a", 4000)},
			wantFiles: {
				"f1": strings.Repeat("1", 3000),
				"f2": strings.Repeat("2", 200),
			},
			wantTempFiles: 1,
		},
		{
			desc: "memory accounting preserved after multi-iteration spill",
			parts: {
				{name: "f1", filename: "f1", content: strings.Repeat("1", 3000)},
				{name: "f2", filename: "f2", content: strings.Repeat("2", 200)},
				{name: "a", content: strings.Repeat("a", 4000)},
				{name: "b", content: strings.Repeat("b", 1000)},
			},
			limits:  {MaxMemory: 7500, MaxFileDisk: 3200},
			wantErr: ErrMessageTooLarge,
		},
		{
			desc: "spill triggered by next part headers and field metadata",
			parts: {
				{name: "f1", filename: "f1", content: strings.Repeat("1", 2600)},
				{name: "a", content: "hi"},
			},
			limits:        {MaxMemory: 4000, MaxFileDisk: 3000},
			wantValues:    {"a": "hi"},
			wantFiles:     {"f1": strings.Repeat("1", 2600)},
			wantTempFiles: 1,
		},
		{
			desc: "spill triggered by next file part headers and metadata",
			parts: {
				{name: "f1", filename: "f1", content: strings.Repeat("1", 2600)},
				{name: "f2", filename: "f2", content: strings.Repeat("2", 2000)},
			},
			limits: {MaxMemory: 4000, MaxFileDisk: 5000},
			wantFiles: {
				"f1": strings.Repeat("1", 2600),
				"f2": strings.Repeat("2", 2000),
			},
			wantTempFiles: 1,
		},
		{
			desc: "MaxPartCount exact fit",
			parts: {
				{name: "a", content: "1"},
				{name: "b", content: "2"},
				{name: "f", filename: "f", content: "3"},
			},
			limits:     {MaxPartCount: 3},
			wantValues: {"a": "1", "b": "2"},
			wantFiles:  {"f": "3"},
		},
		{
			desc: "MaxPartCount exceeded",
			parts: {
				{name: "a", content: "1"},
				{name: "b", content: "2"},
				{name: "f", filename: "f", content: "3"},
			},
			limits:  {MaxPartCount: 2},
			wantErr: ErrMessageTooLarge,
		},
		{
			desc:      "negative MaxHeaderValueCount does not retain headers",
			parts:     {{name: "f", filename: "f", content: "hello"}},
			limits:    {MaxHeaderValueCount: -1},
			wantFiles: {"f": "hello"},
			checkForm: func(t *testing.T, f *Form) {
				if len(f.File["f"]) != 1 {
					t.Fatalf("expected 1 file, got %v", len(f.File["f"]))
				}
				if f.File["f"][0].Header != nil {
					t.Errorf("expected nil Header, got %v", f.File["f"][0].Header)
				}
			},
		},
		{
			desc: "MaxHeaderValueCount exact fit with trailing non-file parts",
			parts: {
				{name: "f1", filename: "f1", content: "1"},
				{name: "f2", filename: "f2", content: "2"},
				{name: "a", content: "3"},
				{name: "b", content: "4"},
			},
			limits:     {MaxHeaderValueCount: 4},
			wantValues: {"a": "3", "b": "4"},
			wantFiles:  {"f1": "1", "f2": "2"},
		},
		{
			desc: "MaxHeaderValueCount does not limit non-file part headers",
			parts: {{
				headers: {
					"Content-Disposition": {`form-data; name="a"`},
					"Content-Type":        {"text/plain"},
					"X-Extra":             {"v"},
				},
				content: "hello",
			}},
			limits:     {MaxHeaderValueCount: 1},
			wantValues: {"a": "hello"},
		},
		{
			desc: "MaxHeaderValueCount exceeded",
			parts: {
				{name: "f1", filename: "f1", content: "1"},
				{name: "f2", filename: "f2", content: "2"},
			},
			limits:  {MaxHeaderValueCount: 3},
			wantErr: ErrMessageTooLarge,
		},
		{
			desc:      "MaxHeaderValueCount overrides lower GODEBUG multipartmaxheaders",
			godebug:   "multipartmaxheaders=2",
			parts:     {filePartWithExtraHeaders("f", "hello", 2)},
			limits:    {MaxHeaderValueCount: 4},
			wantFiles: {"f": "hello"},
		},
		{
			desc:      "MaxHeaderValueCount negative and GODEBUG multipartmaxheaders 0",
			godebug:   "multipartmaxheaders=0",
			parts:     {filePartWithExtraHeaders("f", "hello", 2)},
			limits:    {MaxHeaderValueCount: -1},
			wantFiles: {"f": "hello"},
		},
		{
			desc: "MaxFileMemory exceeded",
			parts: {
				{name: "f1", filename: "f1", content: "1"},
				{name: "f2", filename: "f2", content: "2"},
				{name: "f3", filename: "f3", content: "3"},
			},
			limits: {MaxFileMemory: 2},
			wantFiles: {
				"f1": "1",
				"f2": "2",
				"f3": "3",
			},
			wantTempFiles: 1,
		},
		{
			desc:       "MaxFileMemory less than minus one",
			parts:      {{name: "a", content: "val"}},
			limits:     {MaxFileMemory: -(11 << 20)},
			wantValues: {"a": "val"},
		},
		{
			desc:          "default MaxFileMemory allowed",
			parts:         {{name: "f", filename: "f1", content: strings.Repeat("x", 500)}},
			limits:        {MaxMemory: 2000, MaxFileDisk: 0},
			wantFiles:     {"f": strings.Repeat("x", 500)},
			wantTempFiles: 0,
		},
		{
			desc:          "default MaxFileMemory denied",
			parts:         {{name: "f", filename: "f1", content: strings.Repeat("x", 1500)}},
			limits:        {MaxMemory: 2000, MaxFileDisk: 0},
			wantFiles:     {"f": strings.Repeat("x", 1500)},
			wantTempFiles: 1,
		},
	} {
		t.Run(tc.desc, func(t *testing.T) {
			if tc.godebug != "" {
				t.Setenv("GODEBUG", tc.godebug)
			}
			form := makeForm(tc.parts...)
			r := NewReader(strings.NewReader(form), boundary)
			r.tempDir = t.TempDir()
			f, err := r.ReadFormWithLimits(tc.limits)
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("got err %v, want %v", err, tc.wantErr)
			}
			if err != nil {
				if entries, err := os.ReadDir(r.tempDir); err != nil || len(entries) != 0 {
					t.Errorf("tempDir entries after error = %v, %v; want 0", len(entries), err)
				}
				return
			}
			if entries, err := os.ReadDir(r.tempDir); err != nil || len(entries) != tc.wantTempFiles {
				t.Errorf("tempDir entries = %v, %v; want %v", len(entries), err, tc.wantTempFiles)
			}
			if tc.checkForm != nil {
				tc.checkForm(t, f)
			}
			if len(f.Value) != len(tc.wantValues) {
				t.Errorf("got %d value keys, want %d", len(f.Value), len(tc.wantValues))
			}
			for name, wantVal := range tc.wantValues {
				if got := f.Value[name]; len(got) != 1 || got[0] != wantVal {
					t.Errorf("value %q: got %q, want %q", name, got, []string{wantVal})
				}
			}
			if len(f.File) != len(tc.wantFiles) {
				t.Errorf("got %d file keys, want %d", len(f.File), len(tc.wantFiles))
			}
			for name, wantContent := range tc.wantFiles {
				if len(f.File[name]) != 1 {
					t.Fatalf("file %q: got %d entries, want 1", name, len(f.File[name]))
				}
				fh := f.File[name][0]
				if fh.Size != int64(len(wantContent)) {
					t.Errorf("file %q: Size = %d, want %d", name, fh.Size, len(wantContent))
				}
				file, err := fh.Open()
				if err != nil {
					t.Fatal(err)
				}
				got, err := io.ReadAll(file)
				file.Close()
				if err != nil {
					t.Fatal(err)
				}
				if string(got) != wantContent {
					t.Errorf("file %q: got %d bytes, want %d bytes", name, len(got), len(wantContent))
				}
			}
			if err := f.RemoveAll(); err != nil {
				t.Errorf("RemoveAll: %v", err)
			}
			if entries, err := os.ReadDir(r.tempDir); err != nil || len(entries) != 0 {
				t.Errorf("tempDir entries after RemoveAll = %v, %v; want 0", len(entries), err)
			}
		})
	}
}
