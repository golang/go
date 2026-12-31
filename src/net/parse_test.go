// Copyright 2009 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package net

import (
	"bufio"
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func TestReadLine(t *testing.T) {
	// /etc/services file does not exist on android, plan9, windows, or wasip1
	// where it would be required to be mounted from the host file system.
	switch runtime.GOOS {
	case "android", "plan9", "windows", "wasip1":
		t.Skipf("not supported on %s", runtime.GOOS)
	}
	filename := "/etc/services" // a nice big file

	fd, err := os.Open(filename)
	if err != nil {
		// The file is missing even on some Unix systems.
		t.Skipf("skipping because failed to open /etc/services: %v", err)
	}
	defer fd.Close()
	br := bufio.NewReader(fd)

	file, err := open(filename)
	if file == nil {
		t.Fatal(err)
	}
	defer file.close()

	lineno := 1
	byteno := 0
	for {
		bline, berr := br.ReadString('\n')
		if n := len(bline); n > 0 {
			bline = bline[0 : n-1]
		}
		line, ok := file.readLine()
		if (berr != nil) != !ok || bline != line {
			t.Fatalf("%s:%d (#%d)\nbufio => %q, %v\nnet => %q, %v", filename, lineno, byteno, bline, berr, line, ok)
		}
		if !ok {
			break
		}
		lineno++
		byteno += len(line) + 1
	}
}

func TestDtoi(t *testing.T) {
	for _, tt := range []struct {
		in  string
		out int
		off int
		ok  bool
	}{
		{"", 0, 0, false},
		{"0", 0, 1, true},
		{"65536", 65536, 5, true},
		{"123456789", big, 8, false},
		{"-0", 0, 0, false},
		{"-1234", 0, 0, false},
	} {
		n, i, ok := dtoi(tt.in)
		if n != tt.out || i != tt.off || ok != tt.ok {
			t.Errorf("got %d, %d, %v; want %d, %d, %v", n, i, ok, tt.out, tt.off, tt.ok)
		}
	}
}

func TestReadLineLong(t *testing.T) {
	const longLen = 100 << 10
	path := filepath.Join(t.TempDir(), "long")
	data := make([]byte, longLen)
	for i := range data {
		data[i] = 'a'
	}
	data = append(data, '\n')
	data = append(data, "short\n"...)
	if err := os.WriteFile(path, data, 0666); err != nil {
		t.Fatal(err)
	}

	file, err := open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.close()

	line, ok := file.readLine()
	if !ok || len(line) != longLen {
		t.Fatalf("first readLine returned ok=%v, len=%d; want true, %d", ok, len(line), longLen)
	}
	line, ok = file.readLine()
	if !ok || line != "short" {
		t.Fatalf("second readLine = %q, %v; want %q, true", line, ok, "short")
	}
	if line, ok := file.readLine(); ok {
		t.Fatalf("third readLine = %q, true; want false", line)
	}
}
