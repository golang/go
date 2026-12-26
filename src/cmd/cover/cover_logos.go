// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"flag"
	"fmt"
	"go/token"
	"internal/coverage"
	"internal/logosfile"
	"io"
	"log"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"

	"cmd/compile/logosparse"
	"cmd/internal/edit"
)

var (
	logosPeersOnce       sync.Once
	logosPeers           []logosparse.CoverPeerFile
	logosPeersIncomplete bool
)

func targetCoverWordBytes() int {
	arch := os.Getenv("GOARCH")
	if arch == "" {
		arch = runtime.GOARCH
	}
	return logosparse.CoverWordBytesForArch(arch)
}

func loadLogosPeerFiles() ([]logosparse.CoverPeerFile, bool) {
	logosPeersOnce.Do(func() {
		if *pkgcfg == "" {
			logosPeersIncomplete = true
		}
		args := flag.Args()
		logosPeers = make([]logosparse.CoverPeerFile, 0, len(args))
		for _, peerName := range args {
			actual, ok := pkgconfig.Overlay[peerName]
			if !ok {
				actual = peerName
			}
			data, err := os.ReadFile(actual)
			if err != nil {
				logosPeersIncomplete = true
				continue
			}
			logosPeers = append(logosPeers, logosparse.CoverPeerFile{
				Name:    peerName,
				Content: data,
			})
		}
	})
	return logosPeers, logosPeersIncomplete
}

func (p *Package) annotateLogosFile(name string, fset *token.FileSet, content []byte, fd io.Writer, parseErr error) bool {
	if !logosfile.Is(name) {
		return false
	}

	origFile := fset.AddFile(name, -1, len(content))
	origFile.SetLinesForContent(content)

	file := &File{
		fset:    fset,
		name:    name,
		content: content,
		edit:    edit.NewBuffer(content),
	}
	if p != nil {
		file.mdb = p.mdb
		file.pkg = p
	}

	tokPos := func(off int) token.Pos {
		if off < 0 {
			off = 0
		}
		if off > len(content) {
			off = len(content)
		}
		return origFile.Pos(off)
	}

	peers, incomplete := loadLogosPeerFiles()
	hooks := &logosparse.CoverHooks{
		Content:       content,
		PeerFiles:     peers,
		IncompletePkg: incomplete,
		WordBytes:     targetCoverWordBytes(),
		PkgPath:       pkgconfig.PkgPath,
		PkgName:       pkgconfig.PkgName,
		Mode:          *mode,
		Granularity:   pkgconfig.Granularity,
		AtomicPkgName: atomicPackageName,
		AtomicPkgPath: atomicPackagePath,
		AtomicPrefix:  atomicPackagePrefix(),
		AtomicSelf:    atomicOnAtomic(),
		Insert: func(off int, text string) {
			file.edit.Insert(off, text)
		},
		Replace: func(start, end int, text string) {
			file.edit.Replace(start, end, text)
		},
		NewCounter: func(startOff, endOff, numStmt int) string {
			return file.newCounter(tokPos(startOff), tokPos(endOff), numStmt)
		},
		InFuncScope: func() bool {
			return file.fn.counterVar != ""
		},
	}
	if *pkgcfg != "" {
		hooks.PreFunc = func() {
			file.fn.units = file.fn.units[:0]
			file.fn.counterVar = mkCounterVarName(len(file.pkg.counterLengths))
		}
		hooks.PostFunc = func(fnOff int, funcname string, flit bool, bodyBraceOff int) {
			fnPos := tokPos(fnOff)
			singleCtr := ""
			if pkgconfig.Granularity == "perfunc" {
				singleCtr = "; " + file.newCounter(fnPos, fnPos, 1)
			}
			nc := len(file.fn.units) + coverage.FirstCtrOffset
			file.pkg.counterLengths = append(file.pkg.counterLengths, nc)

			fnpos := file.fset.Position(fnPos)
			filename := pkgconfig.PkgPath + "/" + filepath.Base(fnpos.Filename)
			if pkgconfig.Local {
				filename = file.name
			}
			fdesc := coverage.FuncDesc{
				Funcname: funcname,
				Srcfile:  filename,
				Units:    file.fn.units,
				Lit:      flit,
			}
			funcId := file.mdb.AddFunc(fdesc)

			hookWrite := func(cv string, which int, val string) string {
				return fmt.Sprintf("%s[%d] = %s", cv, which, val)
			}
			if *mode == "atomic" {
				hookWrite = func(cv string, which int, val string) string {
					return fmt.Sprintf("%sStoreUint32(&%s[%d], %s)",
						atomicPackagePrefix(), cv, which, val)
				}
			}
			cv := file.fn.counterVar
			regHook := hookWrite(cv, 0, strconv.Itoa(len(file.fn.units))) + " ; " +
				hookWrite(cv, 1, mkPackageIdExpression()) + " ; " +
				hookWrite(cv, 2, strconv.Itoa(int(funcId))) + singleCtr

			file.edit.Replace(bodyBraceOff, bodyBraceOff+1, string(file.content[bodyBraceOff])+regHook+" ; ")
			file.fn.counterVar = ""
		}
	}

	advanced, syntaxErr := logosparse.AnnotateCover(name, hooks, counterStmt != nil, parseErr)
	if syntaxErr != nil {
		if advanced {
			log.Fatalf("cover: %s", syntaxErr)
		}
		return false
	}

	newContent := file.edit.Bytes()
	if strings.ContainsAny(name, "\r\n") {
		panic(fmt.Sprintf("annotateLogosFile: name contains unexpected newline character: %q", name))
	}
	fmt.Fprintf(fd, "//line %s:1:1\n", name)
	fd.Write(newContent)

	file.addVariables(fd)
	if *mode == "atomic" {
		fmt.Fprintf(fd, "\nvar _ = %sLoadUint32\n", atomicPackagePrefix())
	}
	return true
}
