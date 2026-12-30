// Copyright 2011 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package multipart

import (
	"bytes"
	"errors"
	"internal/godebug"
	"io"
	"math"
	"net/textproto"
	"os"
	"strconv"
)

// ErrMessageTooLarge is returned by [Reader.ReadForm] and [Reader.ReadFormWithLimits]
// if the message form data is too large to be processed.
var ErrMessageTooLarge = errors.New("multipart: message too large")

// FormLimits sets limits on the size of parsed multipart forms.
//
// The zero value permits storing 42 MB of data in memory,
// and an unlimited amount of data in temporary files on disk.
type FormLimits struct {
	// MaxMemory controls the maximum amount of memory that may be
	// used for parsed form data from all parts (keys, values,
	// file content, headers, and overhead).
	//
	// If zero, the limit is 10MB more than the MaxFileMemory limit.
	// If negative, parsing always fails.
	MaxMemory int64

	// MaxFileMemory controls the maximum amount of memory that may be
	// used for file data. This limit is capped to the MaxMemory limit.
	//
	// This limit mostly exists for historical reasons.
	// Most users can just set MaxMemory.
	//
	// If zero, the limit is MaxMemory.
	// If MaxMemory is also zero, the limit is 32MB.
	// If negative, file data is never stored in memory.
	MaxFileMemory int64

	// MaxFileDisk controls the maximum amount of file data that will be
	// stored in temporary disk files.
	//
	// If zero, there is no limit.
	// If negative, file data is never stored on disk.
	MaxFileDisk int64

	// MaxPartCount controls the maximum number of form parts
	// (both values and files) that will be parsed.
	//
	// If zero, the limit is the multipartmaxparts GODEBUG setting (1000 by default).
	// If negative, parsing always fails.
	MaxPartCount int

	// MaxHeaderValueCount controls the maximum number of header values
	// that will be stored in [FileHeader] values.
	//
	// If zero, the limit is the multipartmaxheaders GODEBUG setting (10000 by default).
	// If negative, part headers are not retained.
	MaxHeaderValueCount int
}

// ReadForm parses an entire multipart message whose parts have
// a Content-Disposition of "form-data".
// It stores up to maxMemory bytes + 10MB (reserved for non-file parts)
// in memory. File parts which can't be stored in memory will be stored on
// disk in temporary files.
// It returns [ErrMessageTooLarge] if all non-file parts can't be stored in
// memory.
//
// Most users should use [Reader.ReadFormWithLimits] instead,
// which gives better control over memory usage and permits control of
// temporary file usage.
func (r *Reader) ReadForm(maxMemory int64) (*Form, error) {
	// maxMemory (despite the name) is a limit on the amount of file data we will store.
	if maxMemory <= 0 {
		maxMemory = -1
	}
	return r.ReadFormWithLimits({MaxFileMemory: maxMemory})
}

// ReadFormWithLimits parses an entire multipart message whose parts have
// a Content-Disposition of "form-data".
//
// With a zero [FormLimits], it stores up to 42 MB of form data in memory
// and an unlimited amount of file data in temporary files on disk.
// Use [Form.RemoveAll] to remove temporary files.
//
// It returns [ErrMessageTooLarge] if the form exceeds any of the provided limits.
func (r *Reader) ReadFormWithLimits(limits FormLimits) (*Form, error) {
	if limits.MaxFileMemory == 0 {
		if limits.MaxMemory == 0 {
			// 32 MB, based on original default from net/http.
			limits.MaxFileMemory = int64(32 << 20)
		} else {
			limits.MaxFileMemory = limits.MaxMemory
		}
	}
	if limits.MaxMemory == 0 {
		// MaxFileMemory + 10MB, based on historical behavior of ReadForm.
		if limits.MaxFileMemory > math.MaxInt64-int64(10<<20) {
			limits.MaxMemory = math.MaxInt64
		} else {
			limits.MaxMemory = max(limits.MaxFileMemory, 0) + int64(10<<20)
		}
	}
	if limits.MaxFileDisk == 0 {
		// Lamentable legacy default.
		// Kept because a consistent bad default is better than an inconsistently bad one.
		limits.MaxFileDisk = math.MaxInt64
	}
	return r.readForm(limits)
}

var (
	multipartfiles    = godebug.New("#multipartfiles") // TODO: document and remove #
	multipartmaxparts = godebug.New("multipartmaxparts")
)

func (r *Reader) readForm(limits FormLimits) (_ *Form, err error) {
	if limits.MaxMemory < 0 || limits.MaxPartCount < 0 {
		return nil, ErrMessageTooLarge
	}
	form := &Form{make(map[string][]string), make(map[string][]*FileHeader)}
	combineFiles := true
	if multipartfiles.Value() == "distinct" {
		combineFiles = false
		// multipartfiles.IncNonDefault() // TODO: uncomment after documenting
	}
	maxParts := limits.MaxPartCount
	if maxParts == 0 {
		maxParts = 1000
		if s := multipartmaxparts.Value(); s != "" {
			if v, err := strconv.Atoi(s); err == nil && v >= 0 {
				maxParts = v
				multipartmaxparts.IncNonDefault()
			}
		}
	}
	// maxHeaders is the number of file part headers we'll retain,
	// decreased as we parse and retain headers.
	//
	// minParseHeaders is the smallest limit we'll set when parsing a part's headers.
	// (If maxHeaders drops to a small value, minParseHeaders lets us keep parsing
	// non-file part headers.)
	maxHeaders := int64(limits.MaxHeaderValueCount)
	minParseHeaders := int64(10)
	switch {
	case maxHeaders == 0:
		// Default to the GODEBUG limit.
		maxHeaders = maxMIMEHeaders()
	case maxHeaders < 0:
		// We discard headers after parsing.
		// Set the limit on the number we'll parse (and discard) from the GODEBUG.
		maxHeaders = 0
		minParseHeaders = max(minParseHeaders, maxMIMEHeaders())
	}

	state := &formReader{
		combineFiles:     combineFiles,
		maxMemoryBytes:   max(limits.MaxMemory, 0),
		maxFileDiskBytes: max(limits.MaxFileDisk, 0),
		tempDir:          r.tempDir,
	}
	// Cap file memory to max memory.
	state.maxFileMemoryBytes = min(state.maxMemoryBytes, max(limits.MaxFileMemory, 0))
	defer func() {
		err = state.finish(form, err)
	}()

	// Reused across parts: values are copied out to strings.
	var (
		lr       io.LimitedReader
		valueBuf bytes.Buffer
	)
	for {
		// Maximum header size: remaining memory, plus files currently stored in memory
		// which could be spilled to disk.
		maxPartHeaderSize := state.maxMemoryBytes + min(state.memFileBytes, state.maxFileDiskBytes)
		maxParseHeaders := max(minParseHeaders, maxHeaders)
		p, err := r.nextPart(false, maxPartHeaderSize, maxParseHeaders)
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
		if maxParts <= 0 {
			return nil, ErrMessageTooLarge
		}
		maxParts--

		name := p.FormName()
		if name == "" {
			continue
		}
		filename := p.FileName()
		isFile := filename != ""

		// Multiple values for the same key (one map entry, longer slice) are cheaper
		// than the same number of values for different keys (many map entries), but
		// using a consistent per-value cost for overhead is simpler.
		const mapEntryOverhead = 200
		if err := state.consumeMemory(int64(len(name)+mapEntryOverhead), false); err != nil {
			return nil, err
		}

		var fh *FileHeader
		if isFile {
			fh = &FileHeader{
				Filename: filename,
			}
			const fileHeaderSize = 100
			fileHeaderBytes := int64(mapEntryOverhead + fileHeaderSize + len(filename))
			if limits.MaxHeaderValueCount >= 0 {
				fh.Header = p.Header
				numBytes, numValues := mimeHeaderSize(p.Header)
				fileHeaderBytes += numBytes
				maxHeaders -= numValues
			}
			if maxHeaders < 0 {
				return nil, ErrMessageTooLarge
			}
			if err := state.consumeMemory(fileHeaderBytes, false); err != nil {
				return nil, err
			}
		}

		// We read the part content in a loop.
		// If we run out of memory for a non-file part,
		// we will attempt to spill a currently in-memory file to disk
		// and continue reading.
		b := &valueBuf
		if isFile {
			// FileHeader.content retains the buffer.
			b = new(bytes.Buffer)
		} else {
			b.Reset()
		}
		for {
			memLimit := min(state.availableMemory(isFile), math.MaxInt64-1)
			n, err := copyN(b, &lr, p, memLimit+1)
			if err != nil {
				return nil, err
			}
			if n <= memLimit {
				// This part fits within our limit.
				// consumeMemory can't fail (since we're within the limit).
				state.consumeMemory(n, isFile)
				if isFile {
					fh.content = b.Bytes()
					fh.Size = int64(len(fh.content))
					state.appendMemFile(fh)
				}
				break
			}
			if isFile {
				// This file does not fit in memory: write to disk.
				if err := state.writeToDisk(fh, b.Bytes(), p); err != nil {
					return nil, err
				}
				break
			}
			// This non-file part does not fit in memory,
			// but maybe we can spill files to disk.
			if err := state.consumeMemory(n, isFile); err != nil {
				return nil, err
			}
		}
		if isFile {
			form.File[name] = append(form.File[name], fh)
		} else {
			form.Value[name] = append(form.Value[name], b.String())
		}
	}

	return form, nil
}

// copyN is like [io.CopyN] without the EOF error, using lr to limit src.
func copyN(dst *bytes.Buffer, lr *io.LimitedReader, src io.Reader, n int64) (int64, error) {
	*lr = io.LimitedReader{R: src, N: n}
	written, err := dst.ReadFrom(lr)
	if lr.N == 0 {
		return written, nil
	}
	return written, err
}

func mimeHeaderSize(h textproto.MIMEHeader) (size, count int64) {
	size = 400
	for k, vs := range h {
		size += int64(len(k))
		size += 200 // map entry overhead
		count += int64(len(vs))
		for _, v := range vs {
			size += int64(len(v))
		}
	}
	return size, count
}

// Form is a parsed multipart form.
// Its File parts are stored either in memory or on disk,
// and are accessible via the [*FileHeader]'s Open method.
// Its Value parts are stored as strings.
// Both are keyed by field name.
type Form struct {
	Value map[string][]string
	File  map[string][]*FileHeader
}

// RemoveAll removes any temporary files associated with a [Form].
func (f *Form) RemoveAll() error {
	var err error
	for _, fhs := range f.File {
		for _, fh := range fhs {
			if fh.tmpfile != "" {
				e := os.Remove(fh.tmpfile)
				if e != nil && !errors.Is(e, os.ErrNotExist) && err == nil {
					err = e
				}
			}
		}
	}
	return err
}

// A FileHeader describes a file part of a multipart request.
type FileHeader struct {
	Filename string
	Header   textproto.MIMEHeader
	Size     int64

	content   []byte
	tmpfile   string
	tmpoff    int64
	tmpshared bool
}

// Open opens and returns the [FileHeader]'s associated File.
func (fh *FileHeader) Open() (File, error) {
	if b := fh.content; b != nil {
		r := io.NewSectionReader(bytes.NewReader(b), 0, int64(len(b)))
		return sectionReadCloser{r, nil}, nil
	}
	if fh.tmpshared {
		f, err := os.Open(fh.tmpfile)
		if err != nil {
			return nil, err
		}
		r := io.NewSectionReader(f, fh.tmpoff, fh.Size)
		return sectionReadCloser{r, f}, nil
	}
	return os.Open(fh.tmpfile)
}

// File is an interface to access the file part of a multipart message.
// Its contents may be either stored in memory or on disk.
// If stored on disk, the File's underlying concrete type will be an *os.File.
type File interface {
	io.Reader
	io.ReaderAt
	io.Seeker
	io.Closer
}

// helper types to turn a []byte into a File

type sectionReadCloser struct {
	*io.SectionReader
	io.Closer
}

func (rc sectionReadCloser) Close() error {
	if rc.Closer != nil {
		return rc.Closer.Close()
	}
	return nil
}

// formReader manages various limits over the course of parsing a form,
// and manages spilling files to disk when they won't fit within memory limits.
type formReader struct {
	tempDir            string
	maxMemoryBytes     int64
	maxFileMemoryBytes int64
	maxFileDiskBytes   int64
	combineFiles       bool

	memFiles     []*FileHeader // files stored in memory
	memFileBytes int64         // total file bytes currently stored in memory
	file         *os.File      // current tempfile
	fileOff      int64         // offset within file
	numDiskFiles int           // count of files stored on disk
	copyBuf      []byte        // reusable io.CopyBuffer buffer
}

// consumeMemory consumes size bytes of memory.
// When isFile is true, the memory is charged against both maxMemoryBytes and maxFileMemoryBytes.
//
// If this charge overflows maxMemoryBytes, consumeMemory attempts to spill
// in-memory file parts to disk to free up space.
func (w *formReader) consumeMemory(size int64, isFile bool) error {
	w.maxMemoryBytes -= size
	if isFile {
		w.maxFileMemoryBytes -= size
	}
	if w.maxMemoryBytes+w.memFileBytes < 0 || w.maxFileMemoryBytes+w.memFileBytes < 0 {
		return ErrMessageTooLarge
	}
	for w.maxMemoryBytes < 0 {
		// Look for a file part we can spill to disk.
		if len(w.memFiles) == 0 {
			return ErrMessageTooLarge
		}
		spill := w.memFiles[len(w.memFiles)-1]
		w.memFiles = w.memFiles[:len(w.memFiles)-1]
		w.memFileBytes -= spill.Size
		if err := w.writeToDisk(spill, spill.content, nil); err != nil {
			return err
		}
		w.maxMemoryBytes += spill.Size
		w.maxFileMemoryBytes += spill.Size
	}
	return nil
}

// availableMemory returns the remaining memory limit.
func (w *formReader) availableMemory(isFile bool) int64 {
	if isFile {
		return min(w.maxFileMemoryBytes, w.maxMemoryBytes)
	}
	return w.maxMemoryBytes
}

// appendMemFile records that fh has been stored in memory.
// A later call to consumeMemory may spill this file to disk.
func (w *formReader) appendMemFile(fh *FileHeader) {
	if fh.Size == 0 {
		return
	}
	w.memFiles = append(w.memFiles, fh)
	w.memFileBytes += fh.Size
}

// writeToDisk writes a file to an on-disk temporary file.
// The file content consists of buf, followed by the data read from r.
func (w *formReader) writeToDisk(fh *FileHeader, buf []byte, r io.Reader) error {
	if w.maxFileDiskBytes < int64(len(buf)) {
		return ErrMessageTooLarge
	}
	w.maxFileDiskBytes -= int64(len(buf))
	if w.file == nil {
		var err error
		w.file, err = os.CreateTemp(w.tempDir, "multipart-")
		if err != nil {
			return err
		}
	}
	w.numDiskFiles++
	if _, err := w.file.Write(buf); err != nil {
		return err
	}
	var remainingSize int64
	if r != nil {
		if w.copyBuf == nil {
			w.copyBuf = make([]byte, 32*1024) // same buffer size as io.Copy uses
		}
		var err error
		remainingSize, err = io.CopyBuffer(w, r, w.copyBuf)
		if err != nil {
			return err
		}
	}
	fh.content = nil
	fh.tmpfile = w.file.Name()
	fh.Size = int64(len(buf)) + remainingSize
	fh.tmpoff = w.fileOff
	w.fileOff += fh.Size
	if !w.combineFiles {
		if err := w.file.Close(); err != nil {
			return err
		}
		w.file = nil
		w.fileOff = 0
	}
	return nil
}

// finish cleans up after form parsing.
func (w *formReader) finish(form *Form, err error) error {
	if w.file != nil {
		if cerr := w.file.Close(); err == nil {
			err = cerr
		}
	}
	if w.combineFiles && w.numDiskFiles > 1 {
		for _, fhs := range form.File {
			for _, fh := range fhs {
				fh.tmpshared = true
			}
		}
	}
	if err != nil {
		form.RemoveAll()
		if w.file != nil {
			os.Remove(w.file.Name())
		}
	}
	return err
}

func (w *formReader) Write(p []byte) (int, error) {
	if int64(len(p)) > w.maxFileDiskBytes {
		return 0, ErrMessageTooLarge
	}
	n, err := w.file.Write(p)
	w.maxFileDiskBytes -= int64(n)
	return n, err
}
