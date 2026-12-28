// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Measure duplicate bytes in explicit, immutable build output snapshots.
// Run this command on copies, outside the live cache.
package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"os"
	"sort"
)

const (
	threshold = 2 << 20
	minChunk  = 16 << 10
	maxChunk  = 256 << 10
)

type report struct {
	Files                     int
	WholeBytes, EligibleBytes int64
	FixedWidth                int
	Fixed, Gear               model
}

type model struct {
	References, UniqueBytes, EstimatedBytes int64
}

type digest = [sha256.Size]byte

// Use the same table on every host. The rolling state chooses boundaries
// only. Full SHA-256 digests identify files and chunks in both models.
var table = func() (t [256]uint64) {
	for i := range t {
		h := sha256.Sum256([]byte{byte(i)})
		t[i] = binary.LittleEndian.Uint64(h[:])
	}
	return
}()

// cut returns a nonempty prefix of a window of at most maxChunk bytes.
// After 64 bytes the first byte's contribution has shifted out.
func cut(data []byte) int {
	var state uint64
	for i := minChunk - 64; i < len(data); i++ {
		state = state<<1 + table[data[i]]
		if i+1 >= minChunk && state>>48 == 0 {
			return i + 1
		}
	}
	return len(data)
}

type chunk struct {
	id   digest
	size int
}

// scan stores only chunk metadata and one data window per input.
// A zero width selects Gear boundaries.
func scan(path string, width int) (digest, int64, []chunk, error) {
	info, err := os.Stat(path)
	if err != nil {
		return digest{}, 0, nil, err
	}
	if !info.Mode().IsRegular() {
		return digest{}, 0, nil, fmt.Errorf("%s is not a regular file", path)
	}
	f, err := os.Open(path)
	if err != nil {
		return digest{}, 0, nil, err
	}
	defer f.Close()
	h := sha256.New()
	var chunks []chunk
	if info.Size() <= threshold {
		n, err := io.Copy(h, f)
		if err != nil {
			return digest{}, 0, nil, err
		}
		if n != info.Size() {
			return digest{}, 0, nil, fmt.Errorf("%s changed size", path)
		}
	} else {
		reader := bufio.NewReaderSize(io.TeeReader(f, h), maxChunk)
		var total int64
		for {
			data, err := reader.Peek(maxChunk)
			if err != nil && err != io.EOF {
				return digest{}, 0, nil, err
			}
			if len(data) == 0 {
				break
			}
			n := min(width, len(data))
			if width == 0 {
				n = cut(data)
			}
			chunks = append(chunks, chunk{sha256.Sum256(data[:n]), n})
			total += int64(n)
			if _, err := reader.Discard(n); err != nil {
				return digest{}, 0, nil, err
			}
		}
		if total != info.Size() {
			return digest{}, 0, nil, fmt.Errorf("%s changed size", path)
		}
	}
	return digest(h.Sum(nil)), info.Size(), chunks, nil
}

func (m *model) add(seen map[digest]bool, chunks []chunk) {
	for _, c := range chunks {
		m.References++
		if !seen[c.id] {
			seen[c.id] = true
			m.UniqueBytes += int64(c.size)
		}
	}
}

func measure(paths []string) (report, error) {
	type file struct {
		path string
		id   digest
		size int64
	}
	var r report
	var eligible []file
	whole := make(map[digest]bool)
	seen := make(map[digest]bool)
	for _, path := range paths {
		id, size, chunks, err := scan(path, 0)
		if err != nil {
			return report{}, err
		}
		if whole[id] {
			continue
		}
		whole[id] = true
		r.Files++
		r.WholeBytes += size
		if size > threshold {
			eligible = append(eligible, file{path, id, size})
			r.EligibleBytes += size
			r.Gear.add(seen, chunks)
		}
	}
	if len(eligible) > 0 {
		// Match the measured reference budget, including every file's tail.
		// Choose the smallest fixed width that needs no more references.
		r.FixedWidth = 1 + sort.Search(maxChunk, func(i int) bool {
			var refs int64
			for _, f := range eligible {
				refs += (f.size-1)/int64(i+1) + 1
			}
			return refs <= r.Gear.References
		})
		clear(seen)
		for _, f := range eligible {
			id, _, chunks, err := scan(f.path, r.FixedWidth)
			if err != nil {
				return report{}, err
			}
			if id != f.id {
				return report{}, fmt.Errorf("%s changed between passes", f.path)
			}
			r.Fixed.add(seen, chunks)
		}
	}
	// A reference carries a 32-byte digest and a 4-byte length. Do not
	// charge small payloads a manifest or claim physical disk savings.
	for _, m := range []*model{&r.Fixed, &r.Gear} {
		m.EstimatedBytes = r.WholeBytes - r.EligibleBytes + m.UniqueBytes + (sha256.Size+4)*m.References
	}
	return r, nil
}

func main() {
	if len(os.Args) < 2 {
		log.Fatal("usage: cache-chunks FILE [FILE ...]")
	}
	r, err := measure(os.Args[1:])
	if err != nil {
		log.Fatal(err)
	}
	out := json.NewEncoder(os.Stdout)
	out.SetIndent("", "  ")
	if err := out.Encode(r); err != nil {
		log.Fatal(err)
	}
}
