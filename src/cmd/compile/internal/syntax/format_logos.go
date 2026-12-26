// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package syntax

import (
	"bytes"
	"fmt"
	"strings"
	"text/tabwriter"
)

type fmtComment struct {
	line    uint
	col     uint
	endLine uint
	text    string
}

// FormatLogos formats a LoGOs or Go source buffer while preserving comments,
// directives, cgo preambles, string interpolations, and LoGOs syntax forms.
func FormatLogos(filename string, src []byte) ([]byte, error) {
	if filename == "" {
		filename = "<standard input>"
	}
	norm := normalizeCRLF(src)
	base := NewFileBase(filename)
	var firstErr error
	errh := func(err error) {
		if firstErr == nil {
			firstErr = err
		}
	}
	file, err := Parse(base, bytes.NewReader(norm), errh, nil, LogosMode|keepParensMode)
	if firstErr != nil {
		return nil, firstErr
	}
	if err != nil {
		return nil, err
	}
	comments := scanFmtComments(norm, &firstErr)
	if firstErr != nil {
		return nil, firstErr
	}

	var raw bytes.Buffer
	tw := tabwriter.NewWriter(&raw, 0, 8, 1, ' ', tabwriter.StripEscape|tabwriter.DiscardEmptyColumns|tabwriter.TabIndent)
	f := &logosFormatter{
		tw:          tw,
		src:         norm,
		lineOffs:    computeLineOffsets(norm),
		comments:    comments,
		atLineStart: true,
	}
	f.formatFile(file)
	f.flushRemainingComments()
	if !f.atLineStart {
		f.writeRaw("\n")
		f.atLineStart = true
	}
	if err := tw.Flush(); err != nil {
		return nil, err
	}
	out := cleanBlankLines(raw.Bytes())
	if len(out) > 0 && out[len(out)-1] != '\n' {
		out = append(out, '\n')
	}

	// Self-verify that the formatted output reparses cleanly and preserves all comments.
	var verifyErr error
	verifyHandler := func(err error) {
		if verifyErr == nil {
			verifyErr = err
		}
	}
	if _, err := Parse(NewFileBase(filename), bytes.NewReader(out), verifyHandler, nil, LogosMode); verifyErr != nil || err != nil {
		if verifyErr != nil {
			return nil, fmt.Errorf("internal format verification failed: %w", verifyErr)
		}
		return nil, fmt.Errorf("internal format verification failed: %w", err)
	}
	outComments := scanFmtComments(out, &verifyErr)
	if verifyErr != nil {
		return nil, fmt.Errorf("internal format comment scan failed: %w", verifyErr)
	}
	if len(outComments) != len(comments) {
		return nil, fmt.Errorf("internal format comment count mismatch: got %d, want %d", len(outComments), len(comments))
	}
	for i := range comments {
		if outComments[i].text != comments[i].text {
			return nil, fmt.Errorf("internal format comment mismatch at %d: got %q, want %q", i, outComments[i].text, comments[i].text)
		}
	}
	return out, nil
}

func normalizeCRLF(src []byte) []byte {
	if bytes.IndexByte(src, '\r') < 0 {
		return src
	}
	out := make([]byte, 0, len(src))
	for i := 0; i < len(src); i++ {
		if src[i] == '\r' && i+1 < len(src) && src[i+1] == '\n' {
			continue
		}
		out = append(out, src[i])
	}
	return out
}

func scanFmtComments(src []byte, firstErr *error) []fmtComment {
	var list []fmtComment
	var s scanner
	handler := func(line, col uint, msg string) {
		if len(msg) >= 2 && msg[0] == '/' && (msg[1] == '/' || msg[1] == '*') {
			text := strings.TrimRight(msg, "\r")
			endLine := line + uint(strings.Count(text, "\n"))
			list = append(list, fmtComment{
				line:    line,
				col:     col,
				endLine: endLine,
				text:    text,
			})
			return
		}
		if firstErr != nil && *firstErr == nil {
			*firstErr = Error{Pos: MakePos(nil, line, col), Msg: msg}
		}
	}
	s.init(bytes.NewReader(src), handler, comments|uint(LogosMode))
	for s.tok != _EOF {
		s.next()
	}
	return list
}

func computeLineOffsets(src []byte) []int {
	offs := []int{0}
	for i, b := range src {
		if b == '\n' {
			offs = append(offs, i+1)
		}
	}
	return offs
}

// protectedLiteralLines marks 0-based line indices in b that lie inside a raw
// string literal (`...` or $`...` text segments) or a /*...*/ block comment so
// cleanBlankLines never alters whitespace-only lines inside literals or comments.
func protectedLiteralLines(b []byte) []bool {
	totalLines := bytes.Count(b, []byte{'\n'}) + 1
	protected := make([]bool, totalLines)
	type interpFrame struct {
		raw        bool
		braceDepth int
	}
	var stack []interpFrame
	line := 0
	for i := 0; i < len(b); {
		if len(stack) > 0 && stack[len(stack)-1].braceDepth == 0 {
			top := &stack[len(stack)-1]
			ch := b[i]
			if !top.raw && ch == '\\' {
				if i+1 < len(b) && b[i+1] == '\n' {
					line++
				}
				i += 2
				continue
			}
			if (top.raw && ch == '`') || (!top.raw && ch == '"') {
				stack = stack[:len(stack)-1]
				i++
				continue
			}
			if ch == '{' {
				if i+1 < len(b) && b[i+1] == '{' {
					i += 2
					continue
				}
				top.braceDepth = 1
				i++
				continue
			}
			if ch == '}' && i+1 < len(b) && b[i+1] == '}' {
				i += 2
				continue
			}
			if ch == '\n' {
				line++
				if top.raw && line < len(protected) {
					protected[line] = true
				}
			}
			i++
			continue
		}

		if i+1 < len(b) && b[i] == '$' && (b[i+1] == '"' || b[i+1] == '`') {
			stack = append(stack, interpFrame{raw: b[i+1] == '`'})
			i += 2
			continue
		}

		switch b[i] {
		case '\n':
			line++
			i++
		case '/':
			if i+1 < len(b) && b[i+1] == '/' {
				i += 2
				for i < len(b) && b[i] != '\n' {
					i++
				}
			} else if i+1 < len(b) && b[i+1] == '*' {
				i += 2
				for i < len(b) {
					if i+1 < len(b) && b[i] == '*' && b[i+1] == '/' {
						i += 2
						break
					}
					if b[i] == '\n' {
						line++
						if line < len(protected) {
							protected[line] = true
						}
					}
					i++
				}
			} else {
				i++
			}
		case '\'', '"':
			q := b[i]
			i++
			for i < len(b) {
				if b[i] == '\\' {
					if i+1 < len(b) && b[i+1] == '\n' {
						line++
					}
					i += 2
					continue
				}
				if b[i] == q {
					i++
					break
				}
				if b[i] == '\n' {
					line++
				}
				i++
			}
		case '`':
			i++
			for i < len(b) {
				if b[i] == '`' {
					i++
					break
				}
				if b[i] == '\n' {
					line++
					if line < len(protected) {
						protected[line] = true
					}
				}
				i++
			}
		case '{':
			if len(stack) > 0 {
				stack[len(stack)-1].braceDepth++
			}
			i++
		case '}':
			if len(stack) > 0 {
				stack[len(stack)-1].braceDepth--
			}
			i++
		default:
			i++
		}
	}
	return protected
}

// cleanBlankLines strips spaces/tabs from lines that contain only whitespace,
// while leaving raw string literals and multiline comments untouched.
func cleanBlankLines(b []byte) []byte {
	protected := protectedLiteralLines(b)
	var out bytes.Buffer
	out.Grow(len(b))
	i := 0
	lineIdx := 0
	for i < len(b) {
		nl := bytes.IndexByte(b[i:], '\n')
		var line []byte
		if nl < 0 {
			line = b[i:]
			i = len(b)
		} else {
			line = b[i : i+nl]
			i += nl + 1
		}
		keep := lineIdx < len(protected) && protected[lineIdx]
		if !keep {
			for _, ch := range line {
				if ch != ' ' && ch != '\t' {
					keep = true
					break
				}
			}
		}
		if keep {
			out.Write(line)
		}
		if nl >= 0 {
			out.WriteByte('\n')
		}
		lineIdx++
	}
	return out.Bytes()
}

type logosFormatter struct {
	tw       *tabwriter.Writer
	src      []byte
	lineOffs []int
	comments []fmtComment
	cidx     int

	indent            int
	atLineStart       bool
	nlCount           int
	wantSpace         bool
	wantVtab          bool
	lastSrcLine       uint
	noBlankBeforeLine uint
}

func (f *logosFormatter) writeRaw(s string) {
	if s == "" {
		return
	}
	_, _ = f.tw.Write([]byte(s))
}

func (f *logosFormatter) writeEscaped(s string) {
	if s == "" {
		return
	}
	if (strings.IndexByte(s, '\t') >= 0 || strings.IndexByte(s, '\n') >= 0 || strings.IndexByte(s, '\v') >= 0) && strings.IndexByte(s, tabwriter.Escape) < 0 {
		_, _ = f.tw.Write([]byte{tabwriter.Escape})
		_, _ = f.tw.Write([]byte(s))
		_, _ = f.tw.Write([]byte{tabwriter.Escape})
		return
	}
	f.writeRaw(s)
}

func (f *logosFormatter) newline() {
	f.wantSpace = false
	f.wantVtab = false
	if f.nlCount >= 2 {
		return
	}
	f.writeRaw("\n")
	f.atLineStart = true
	f.nlCount++
}

func (f *logosFormatter) space() {
	if !f.atLineStart && !f.wantVtab {
		f.wantSpace = true
	}
}

func (f *logosFormatter) vtab() {
	if !f.atLineStart {
		f.wantSpace = false
		f.wantVtab = true
	}
}

func (f *logosFormatter) prepareWrite(noIndent bool) {
	if f.atLineStart {
		f.wantSpace = false
		f.wantVtab = false
		if !noIndent && f.indent > 0 {
			for range f.indent {
				f.writeRaw("\t")
			}
		}
		f.atLineStart = false
		f.nlCount = 0
		return
	}
	if f.wantVtab {
		f.writeRaw("\v")
		f.wantVtab = false
		f.wantSpace = false
	} else if f.wantSpace {
		f.writeRaw(" ")
		f.wantSpace = false
	}
}

func (f *logosFormatter) tokenAt(pos Pos, text string) {
	if pos.IsKnown() {
		f.emitCommentsBefore(pos.Line(), pos.Col())
		if f.atLineStart && f.lastSrcLine > 0 && pos.Line() > f.lastSrcLine+1 && pos.Line() != f.noBlankBeforeLine && f.nlCount < 2 {
			// Preserve at most one user blank line when already at line start.
			if f.nlCount == 1 {
				f.newline()
			}
		}
	}
	f.prepareWrite(false)
	f.writeEscaped(text)
	if pos.IsKnown() {
		endLine := pos.Line() + uint(strings.Count(text, "\n"))
		if endLine > f.lastSrcLine {
			f.lastSrcLine = endLine
		}
	}
}

func (f *logosFormatter) token(text string) {
	f.prepareWrite(false)
	f.writeEscaped(text)
}

func (f *logosFormatter) emitCommentsBefore(line, col uint) {
	for f.cidx < len(f.comments) {
		c := f.comments[f.cidx]
		if c.line > line || (c.line == line && c.col >= col) {
			break
		}
		f.cidx++
		f.emitOneComment(c, line)
	}
}

func (f *logosFormatter) flushSameLineComments() {
	for f.cidx < len(f.comments) {
		c := f.comments[f.cidx]
		if f.lastSrcLine == 0 || c.line > f.lastSrcLine {
			break
		}
		f.cidx++
		f.emitOneComment(c, 0)
	}
}

func (f *logosFormatter) nextLine(nextSrcLine uint) {
	f.flushSameLineComments()
	if !f.atLineStart {
		f.newline()
	}
	if nextSrcLine > 0 && f.lastSrcLine > 0 && nextSrcLine > f.lastSrcLine+1 && f.nlCount < 2 {
		f.newline()
	}
}

func (f *logosFormatter) flushRemainingComments() {
	for f.cidx < len(f.comments) {
		c := f.comments[f.cidx]
		f.cidx++
		f.emitOneComment(c, 0)
	}
}

func (f *logosFormatter) emitOneComment(c fmtComment, nextTokLine uint) {
	isLine := strings.HasPrefix(c.text, "//")
	// Trailing comment on the same source line as the previously printed token.
	if !f.atLineStart && f.lastSrcLine > 0 && c.line == f.lastSrcLine {
		if isLine {
			f.vtab()
			f.prepareWrite(false)
			f.writeEscaped(c.text)
			f.lastSrcLine = c.endLine
			f.newline()
			return
		}
		f.space()
		f.prepareWrite(false)
		f.writeEscaped(c.text)
		f.lastSrcLine = c.endLine
		if nextTokLine == 0 || c.endLine < nextTokLine {
			f.newline()
		} else {
			f.space()
		}
		return
	}

	// Comment starts on its own line (or mid-line before any token on this line).
	if !f.atLineStart {
		f.newline()
	}
	if f.lastSrcLine > 0 && c.line > f.lastSrcLine+1 && c.line != f.noBlankBeforeLine && f.nlCount < 2 {
		f.newline()
	}
	noIndent := strings.HasPrefix(c.text, "//line ")
	f.prepareWrite(noIndent)
	if isLine {
		f.writeEscaped(c.text)
		f.lastSrcLine = c.endLine
		f.newline()
		return
	}
	f.writeEscaped(c.text)
	f.lastSrcLine = c.endLine
	if nextTokLine == 0 || c.endLine < nextTokLine {
		f.newline()
	} else {
		f.space()
	}
}

func (f *logosFormatter) formatFile(file *File) {
	pkgPos := file.Pos()
	f.emitCommentsBefore(pkgPos.Line(), pkgPos.Col())
	if f.lastSrcLine > 0 && pkgPos.Line() > f.lastSrcLine+1 && f.nlCount < 2 {
		f.newline()
	}
	f.tokenAt(pkgPos, "package")
	f.space()
	f.node(file.PkgName)
	if len(file.DeclList) > 0 {
		f.newline()
		f.newline()
		f.formatDeclList(file.DeclList, true)
	}
}

func (f *logosFormatter) formatDeclList(list []Decl, topLevel bool) {
	i := 0
	for i < len(list) {
		_, g := groupFor(list[i])
		if g == nil {
			if i > 0 {
				f.newline()
				if topLevel {
					_, prevFn := list[i-1].(*FuncDecl)
					_, prevCFn := list[i-1].(*ConstFuncDecl)
					_, curFn := list[i].(*FuncDecl)
					_, curCFn := list[i].(*ConstFuncDecl)
					if prevFn || prevCFn || curFn || curCFn || StartPos(list[i]).Line() > f.lastSrcLine+1 {
						f.newline()
					}
				}
			}
			if imp, ok := list[i].(*ImportDecl); ok && imp.Path != nil && imp.Path.Value == `"C"` {
				f.noBlankBeforeLine = imp.Pos().Line()
			}
			f.node(list[i])
			f.noBlankBeforeLine = 0
			f.flushSameLineComments()
			i++
			continue
		}
		j := i + 1
		for j < len(list) {
			_, gj := groupFor(list[j])
			if gj != g {
				break
			}
			j++
		}
		if i > 0 {
			f.newline()
			if topLevel {
				f.newline()
			}
		}
		f.formatDeclGroup(list[i:j], g)
		i = j
	}
}

func (f *logosFormatter) groupKeywordPos(first Decl, tok token) Pos {
	p := StartPos(first)
	for line := p.Line(); line >= 1; line-- {
		off, ok := f.offsetForLine(line)
		if !ok {
			break
		}
		end := len(f.src)
		if int(line) < len(f.lineOffs) {
			end = f.lineOffs[line]
		}
		var s scanner
		s.init(bytes.NewReader(f.src[off:end]), func(uint, uint, string) {}, uint(LogosMode))
		for s.next(); s.tok != _EOF; s.next() {
			if line == p.Line() && s.col >= p.Col() {
				break
			}
			if s.tok == tok {
				return MakePos(p.Base(), line, s.col)
			}
		}
	}
	return p
}

func (f *logosFormatter) formatDeclGroup(decls []Decl, _ *Group) {
	tok, _ := groupFor(decls[0])
	kwPos := f.groupKeywordPos(decls[0], tok)
	f.tokenAt(kwPos, tok.String())
	f.space()
	f.token("(")
	f.newline()
	f.indent++
	for i, d := range decls {
		if i > 0 {
			f.nextLine(StartPos(d).Line())
		}
		f.formatGroupedSpec(d)
		f.flushSameLineComments()
	}
	if closePos, ok := f.groupClosePos(decls); ok {
		f.emitCommentsBefore(closePos.Line(), closePos.Col())
	}
	f.indent--
	if !f.atLineStart {
		f.newline()
	}
	f.token(")")
}

func (f *logosFormatter) groupClosePos(decls []Decl) (Pos, bool) {
	if len(decls) == 0 {
		return Pos{}, false
	}
	lastEnd := EndPos(decls[len(decls)-1])
	start := lastEnd.Line()
	off, ok := f.offsetForLine(start)
	if !ok {
		return Pos{}, false
	}
	depth := 1
	var s scanner
	s.init(bytes.NewReader(f.src[off:]), func(uint, uint, string) {}, uint(LogosMode))
	for s.next(); s.tok != _EOF; s.next() {
		line := start + s.line - linebase
		if line == lastEnd.Line() && s.col < lastEnd.Col() {
			continue
		}
		switch s.tok {
		case _Lparen:
			depth++
		case _Rparen:
			depth--
			if depth == 0 {
				return MakePos(lastEnd.Base(), line, s.col), true
			}
		}
	}
	return Pos{}, false
}

func (f *logosFormatter) offsetForLine(line uint) (int, bool) {
	idx := int(line) - 1
	if idx < 0 || idx >= len(f.lineOffs) {
		return 0, false
	}
	return f.lineOffs[idx], true
}

func (f *logosFormatter) formatGroupedSpec(d Decl) {
	switch d := d.(type) {
	case *ImportDecl:
		if d.LocalPkgName != nil {
			f.node(d.LocalPkgName)
			f.space()
		}
		f.node(d.Path)
	case *ConstDecl:
		f.nameList(d.NameList)
		if d.Type != nil {
			f.vtab()
			f.node(d.Type)
		}
		if d.Values != nil {
			if d.Type == nil {
				f.vtab()
			} else {
				f.space()
			}
			f.token("=")
			f.space()
			f.node(d.Values)
		}
	case *VarDecl:
		f.nameList(d.NameList)
		if d.Type != nil {
			f.vtab()
			f.node(d.Type)
		}
		if d.Values != nil {
			if d.Type == nil {
				f.vtab()
			} else {
				f.space()
			}
			f.token("=")
			f.space()
			f.node(d.Values)
		}
	case *TypeDecl:
		f.node(d.Name)
		if d.TParamList != nil {
			f.paramList(d.TParamList, _Type)
		}
		f.space()
		if d.Alias {
			f.token("=")
			f.space()
		}
		f.node(d.Type)
	default:
		f.node(d)
	}
}

func (f *logosFormatter) node(n Node) {
	if n == nil {
		return
	}
	switch n := n.(type) {
	case *Name:
		f.tokenAt(n.Pos(), n.Value)
	case *BasicLit:
		f.tokenAt(n.Pos(), n.Value)
	case *ParenExpr:
		f.tokenAt(n.Pos(), "(")
		f.node(n.X)
		f.token(")")
	case *SelectorExpr:
		f.node(n.X)
		f.token(".")
		f.node(n.Sel)
	case *IndexExpr:
		f.node(n.X)
		f.tokenAt(n.Pos(), "[")
		f.node(n.Index)
		f.token("]")
	case *SliceExpr:
		f.node(n.X)
		f.tokenAt(n.Pos(), "[")
		if n.Index[0] != nil {
			f.node(n.Index[0])
		}
		f.token(":")
		if n.Index[1] != nil {
			f.node(n.Index[1])
		}
		if n.Index[2] != nil {
			f.token(":")
			f.node(n.Index[2])
		}
		f.token("]")
	case *AssertExpr:
		f.node(n.X)
		f.token(".")
		f.tokenAt(n.Pos(), "(")
		f.node(n.Type)
		f.token(")")
	case *TypeSwitchGuard:
		if n.Lhs != nil {
			f.node(n.Lhs)
			f.space()
			f.token(":=")
			f.space()
		}
		f.node(n.X)
		f.token(".(type)")
	case *CallExpr:
		if needsCallFunParens(n.Fun) {
			f.token("(")
			f.node(n.Fun)
			f.token(")")
		} else {
			f.node(n.Fun)
		}
		f.tokenAt(n.Pos(), "(")
		f.argList(n.ArgList, n.HasDots, n.Pos())
		f.token(")")
	case *Operation:
		if n.Y == nil {
			f.tokenAt(n.Pos(), n.Op.String())
			if unaryNeedsSpace(n.Op, n.X) {
				f.space()
			}
			f.node(n.X)
		} else {
			f.node(n.X)
			f.space()
			f.tokenAt(n.Pos(), n.Op.String())
			f.space()
			f.node(n.Y)
		}
	case *KeyValueExpr:
		f.node(n.Key)
		f.tokenAt(n.Pos(), ":")
		f.space()
		f.node(n.Value)
	case *ListExpr:
		f.exprList(n.ElemList)
	case *CompositeLit:
		if n.Type != nil {
			f.node(n.Type)
		}
		f.formatCompositeBody(n)
	case *FuncLit:
		f.node(n.Type)
		if n.Body != nil {
			f.space()
			f.blockStmt(n.Body)
		}
	case *ArrayType:
		f.tokenAt(n.Pos(), "[")
		if n.Len != nil {
			f.node(n.Len)
		} else {
			f.token("...")
		}
		f.token("]")
		f.node(n.Elem)
	case *SliceType:
		f.tokenAt(n.Pos(), "[]")
		f.node(n.Elem)
	case *DotsType:
		f.tokenAt(n.Pos(), "...")
		f.node(n.Elem)
	case *StructType:
		f.tokenAt(n.Pos(), "struct")
		f.formatStructBody(n)
	case *AssertedStruct:
		f.tokenAt(n.Pos(), "struct")
		f.space()
		f.tokenAt(n.Colon, ":")
		f.space()
		f.exprList(n.Asserts)
		f.formatAssertedStructBody(n)
	case *FuncType:
		f.tokenAt(n.Pos(), "func")
		f.signature(n)
	case *InterfaceType:
		f.tokenAt(n.Pos(), "interface")
		f.formatInterfaceBody(n)
	case *MapType:
		f.tokenAt(n.Pos(), "map[")
		f.node(n.Key)
		f.token("]")
		f.node(n.Value)
	case *ChanType:
		if n.Dir == RecvOnly {
			f.tokenAt(n.Pos(), "<-chan")
		} else if n.Dir == SendOnly {
			f.tokenAt(n.Pos(), "chan<-")
		} else {
			f.tokenAt(n.Pos(), "chan")
		}
		f.space()
		if e, _ := n.Elem.(*ChanType); n.Dir == 0 && e != nil && e.Dir == RecvOnly {
			f.token("(")
			f.node(n.Elem)
			f.token(")")
		} else {
			f.node(n.Elem)
		}

	// Declarations
	case *ImportDecl:
		f.tokenAt(n.Pos(), "import")
		f.space()
		if n.LocalPkgName != nil {
			f.node(n.LocalPkgName)
			f.space()
		}
		f.node(n.Path)
	case *ConstDecl:
		f.tokenAt(n.Pos(), "const")
		f.space()
		f.nameList(n.NameList)
		if n.Type != nil {
			f.space()
			f.node(n.Type)
		}
		if n.Values != nil {
			f.space()
			f.token("=")
			f.space()
			f.node(n.Values)
		}
	case *VarDecl:
		f.tokenAt(n.Pos(), "var")
		f.space()
		f.nameList(n.NameList)
		if n.Type != nil {
			f.space()
			f.node(n.Type)
		}
		if n.Values != nil {
			f.space()
			f.token("=")
			f.space()
			f.node(n.Values)
		}
	case *TypeDecl:
		f.tokenAt(n.Pos(), "type")
		f.space()
		f.node(n.Name)
		if n.TParamList != nil {
			f.paramList(n.TParamList, _Type)
		}
		f.space()
		if n.Alias {
			f.token("=")
			f.space()
		}
		f.node(n.Type)
	case *FuncDecl:
		f.funcDecl(n, Pos{})
	case *ConstFuncDecl:
		f.funcDecl(n.Func, n.Pos())

	// Statements
	case *DeclStmt:
		f.formatDeclList(n.DeclList, false)
	case *EmptyStmt:
		// omitted inside statement lists unless trailing label requires ';'
	case *LabeledStmt:
		prev := f.indent
		if f.indent > 0 {
			f.indent--
		}
		f.node(n.Label)
		f.token(":")
		f.indent = prev
		if _, empty := n.Stmt.(*EmptyStmt); empty {
			f.newline()
			f.token(";")
		} else {
			f.newline()
			f.node(n.Stmt)
		}
	case *ExprStmt:
		f.node(n.X)
	case *SendStmt:
		f.node(n.Chan)
		f.space()
		f.tokenAt(n.Pos(), "<-")
		f.space()
		f.node(n.Value)
	case *AssignStmt:
		f.node(n.Lhs)
		if n.Rhs == nil {
			op := n.Op.String()
			f.tokenAt(n.Pos(), op+op)
		} else {
			f.space()
			op := ""
			if n.Op != 0 {
				op = n.Op.String()
			}
			f.tokenAt(n.Pos(), op+"=")
			f.space()
			f.node(n.Rhs)
		}
	case *CallStmt:
		f.tokenAt(n.Pos(), n.Tok.String())
		f.space()
		f.node(n.Call)
	case *ReturnStmt:
		f.tokenAt(n.Pos(), "return")
		if n.Results != nil {
			f.space()
			f.node(n.Results)
		}
	case *BranchStmt:
		f.tokenAt(n.Pos(), n.Tok.String())
		if n.Label != nil {
			f.space()
			f.node(n.Label)
		}
	case *BlockStmt:
		f.blockStmt(n)
	case *IfStmt:
		f.tokenAt(n.Pos(), "if")
		f.space()
		if n.Init != nil {
			f.node(n.Init)
			f.token(";")
			f.space()
		}
		f.node(n.Cond)
		f.space()
		f.blockStmt(n.Then)
		if n.Else != nil {
			f.space()
			f.token("else")
			f.space()
			f.node(n.Else)
		}
	case *SwitchStmt:
		f.tokenAt(n.Pos(), "switch")
		f.space()
		if n.Init != nil {
			f.node(n.Init)
			f.token(";")
			f.space()
		}
		if n.Tag != nil {
			f.node(n.Tag)
			f.space()
		}
		f.formatSwitchBody(n)
	case *SelectStmt:
		f.tokenAt(n.Pos(), "select")
		f.space()
		f.formatSelectBody(n)
	case *RangeClause:
		if n.Lhs != nil {
			f.node(n.Lhs)
			f.space()
			if n.Def {
				f.token(":=")
			} else {
				f.token("=")
			}
			f.space()
		}
		f.tokenAt(n.Pos(), "range")
		f.space()
		f.node(n.X)
	case *ForStmt:
		f.tokenAt(n.Pos(), "for")
		if n.Init == nil && n.Post == nil {
			if n.Cond != nil {
				f.space()
				f.node(n.Cond)
			}
		} else if _, isRange := n.Init.(*RangeClause); isRange {
			f.space()
			f.node(n.Init)
		} else {
			f.space()
			if n.Init != nil {
				f.node(n.Init)
			}
			f.token(";")
			if n.Cond != nil {
				f.space()
				f.node(n.Cond)
			}
			f.token(";")
			if n.Post != nil {
				f.space()
				f.node(n.Post)
			}
		}
		f.space()
		f.blockStmt(n.Body)

	// LoGOs syntax forms
	case *TryExpr:
		f.node(n.X)
		f.tokenAt(n.Pos(), "?")
	case *SpreadExpr:
		f.tokenAt(n.Pos(), "..")
		f.node(n.X)
	case *InterpExpr:
		f.tokenAt(n.Pos(), n.Raw)
	case *OptionType:
		if _, nested := n.Elem.(*OptionType); nested {
			f.token("(")
			f.node(n.Elem)
			f.token(")")
			f.tokenAt(n.Pos(), "?")
		} else {
			f.node(n.Elem)
			f.tokenAt(n.Pos(), "?")
		}
	case *CoalesceExpr:
		f.node(n.X)
		f.space()
		f.tokenAt(n.Pos(), "??")
		f.space()
		f.node(n.Y)
	case *OptSelectExpr:
		f.node(n.X)
		f.tokenAt(n.Pos(), "?.")
		f.node(n.Sel)
	case *ConstType:
		f.tokenAt(n.Pos(), "const")
		f.space()
		f.node(n.Elem)
	case *ErrdeferStmt:
		f.tokenAt(n.Pos(), "errdefer")
		f.space()
		f.node(n.Call)
	case *YieldStmt:
		f.tokenAt(n.Pos(), "yield")
		f.space()
		f.node(n.Value)
	case *ScopeDeferStmt:
		f.tokenAt(n.Pos(), "scope")
		f.space()
		f.token("defer")
		f.space()
		f.node(n.Call)
	case *GroupStmt:
		f.tokenAt(n.Pos(), "go")
		f.space()
		f.token("group")
		f.space()
		f.token("(")
		f.node(n.Ctx)
		if n.Limit != nil {
			f.token(",")
			f.space()
			f.token("limit")
			f.space()
			f.token("=")
			f.space()
			f.node(n.Limit)
		}
		f.token(")")
		f.space()
		f.blockStmt(n.Body)
	case *GroupChild:
		f.tokenAt(n.Pos(), "go")
		f.space()
		f.blockStmt(n.Body)
	case *SwitchExpr:
		f.formatSwitchExpr(n)
	case *ArmClause:
		if n.Cases != nil {
			f.tokenAt(n.Pos(), "case")
			f.space()
			f.node(n.Cases)
		} else {
			f.tokenAt(n.Pos(), "default")
		}
		f.space()
		f.tokenAt(n.Arrow, "=>")
		f.space()
		f.node(n.Body)
	case *PropertyType:
		if n.Const {
			f.tokenAt(n.Pos(), "const")
			f.space()
		}
		f.node(n.Type)
	case *FieldDefault:
		f.node(n.Type)
		f.space()
		f.tokenAt(n.Pos(), "=")
		f.space()
		f.node(n.Default)
	case *TupleType:
		f.tokenAt(n.Pos(), "(")
		for i, field := range n.Fields {
			if i > 0 {
				f.token(",")
				f.space()
			}
			if field.Name != nil {
				f.node(field.Name)
				f.space()
			}
			f.node(field.Type)
		}
		f.token(")")
	case *TupleLit:
		f.tokenAt(n.Pos(), "(")
		f.exprList(n.Elems)
		f.token(")")
	case *LambdaExpr:
		if len(n.Params) == 1 {
			f.node(n.Params[0])
		} else {
			f.tokenAt(n.Pos(), "(")
			for i, p := range n.Params {
				if i > 0 {
					f.token(",")
					f.space()
				}
				f.node(p)
			}
			f.token(")")
		}
		f.space()
		f.tokenAt(n.Arrow, "=>")
		f.space()
		if blk, ok := n.Body.(*BlockStmt); ok {
			f.blockStmt(blk)
		} else {
			f.node(n.Body)
		}
	case *ConstIfStmt:
		f.tokenAt(n.Pos(), "const")
		f.space()
		f.token("if")
		f.space()
		f.node(n.Cond)
		f.space()
		f.blockStmt(n.Then)
		if n.Else != nil {
			f.space()
			f.token("else")
			f.space()
			f.node(n.Else)
		}
	case *ConstSwitchStmt:
		f.formatConstSwitch(n)
	case *ConstForStmt:
		f.tokenAt(n.Pos(), "const")
		f.space()
		f.token("for")
		f.space()
		if n.Index != nil {
			f.node(n.Index)
			f.token(",")
			f.space()
		}
		f.node(n.Field)
		f.space()
		f.token(":=")
		f.space()
		f.token("range")
		f.space()
		f.node(n.Range)
		f.space()
		f.blockStmt(n.Body)
	case *FieldProjExpr:
		f.node(n.X)
		f.tokenAt(n.Pos(), ".[")
		f.node(n.Field)
		f.tokenAt(n.Rbrack, "]")
	}
}

func needsCallFunParens(fun Expr) bool {
	switch fn := fun.(type) {
	case *FuncType:
		return true
	case *ChanType:
		return fn.Dir == RecvOnly
	case *Operation:
		return fn.Y == nil && (fn.Op == Mul || fn.Op == Recv)
	}
	return false
}

func unaryNeedsSpace(op Operator, x Expr) bool {
	inner, ok := x.(*Operation)
	if !ok || inner.Y != nil {
		return false
	}
	switch op {
	case Sub:
		return inner.Op == Sub
	case Add:
		return inner.Op == Add
	case And:
		return inner.Op == Xor
	case Recv:
		return inner.Op == Sub
	}
	return false
}

func (f *logosFormatter) funcDecl(n *FuncDecl, constPos Pos) {
	if constPos.IsKnown() {
		f.tokenAt(constPos, "const")
		f.space()
		f.token("func")
	} else {
		f.tokenAt(n.Pos(), "func")
	}
	f.space()
	if r := n.Recv; r != nil {
		f.tokenAt(r.Pos(), "(")
		if r.Name != nil {
			f.node(r.Name)
			f.space()
		}
		f.node(r.Type)
		f.token(")")
		f.space()
	}
	f.node(n.Name)
	if n.TParamList != nil {
		f.paramList(n.TParamList, _Func)
	}
	f.signature(n.Type)
	if n.Body != nil {
		f.space()
		f.blockStmt(n.Body)
	}
}

func (f *logosFormatter) signature(sig *FuncType) {
	f.paramList(sig.ParamList, 0)
	if list := sig.ResultList; list != nil {
		f.space()
		if len(list) == 1 && list[0].Name == nil {
			if _, isTuple := list[0].Type.(*TupleType); isTuple {
				f.paramList(list, 0)
			} else {
				f.node(list[0].Type)
			}
			return
		}
		f.paramList(list, 0)
	}
}

func (f *logosFormatter) paramList(list []*Field, tok token) {
	openTok, closeTok := "(", ")"
	if tok != 0 {
		openTok, closeTok = "[", "]"
	}
	f.token(openTok)
	for i, field := range list {
		if i > 0 {
			f.token(",")
			f.space()
		}
		if field.Name != nil {
			f.node(field.Name)
			if i+1 < len(list) && list[i+1].Name != nil && list[i+1].Type == field.Type {
				continue
			}
			f.space()
		}
		f.node(field.Type)
	}
	if tok == _Type && len(list) == 1 && combinesWithName(list[0].Type) {
		f.token(",")
	}
	f.token(closeTok)
}

func (f *logosFormatter) nameList(list []*Name) {
	for i, x := range list {
		if i > 0 {
			f.token(",")
			f.space()
		}
		f.node(x)
	}
}

func (f *logosFormatter) exprList(list []Expr) {
	for i, x := range list {
		if i > 0 {
			f.token(",")
			f.space()
		}
		f.node(x)
	}
}

func (f *logosFormatter) argList(list []Expr, hasDots bool, openPos Pos) {
	if len(list) == 0 {
		return
	}
	closePos, hasClose := ParenEnd(f.src, openPos, LogosMode)
	multi := hasClose && closePos.Line() > EndPos(list[len(list)-1]).Line()
	if multi {
		f.newline()
		f.indent++
		for i, arg := range list {
			if i > 0 {
				f.newline()
			}
			f.formatCallArg(arg)
			if i+1 == len(list) && hasDots {
				f.token("...")
			}
			f.token(",")
		}
		f.emitCommentsBefore(closePos.Line(), closePos.Col())
		f.indent--
		if !f.atLineStart {
			f.newline()
		}
		return
	}
	prevLine := openPos.Line()
	indented := false
	for i, arg := range list {
		if i > 0 {
			f.token(",")
			argLine := StartPos(arg).Line()
			if prevLine > 0 && argLine > prevLine {
				if !indented {
					f.indent++
					indented = true
				}
				f.newline()
			} else {
				f.space()
			}
		}
		f.formatCallArg(arg)
		prevLine = EndPos(arg).Line()
	}
	if hasDots {
		f.token("...")
	}
	if indented {
		f.indent--
	}
}

func (f *logosFormatter) formatCallArg(arg Expr) {
	if kv, ok := arg.(*KeyValueExpr); ok {
		f.node(kv.Key)
		f.space()
		f.tokenAt(kv.Pos(), "=")
		f.space()
		f.node(kv.Value)
		return
	}
	f.node(arg)
}

func (f *logosFormatter) formatCompositeBody(n *CompositeLit) {
	f.tokenAt(n.Pos(), "{")
	if len(n.ElemList) == 0 {
		if n.Rbrace.IsKnown() && n.Rbrace.Line() > n.Pos().Line() && f.hasCommentBetween(n.Pos(), n.Rbrace) {
			f.newline()
			f.indent++
			f.emitCommentsBefore(n.Rbrace.Line(), n.Rbrace.Col())
			f.indent--
			if !f.atLineStart {
				f.newline()
			}
		}
		f.tokenAt(n.Rbrace, "}")
		return
	}
	multi := n.Rbrace.IsKnown() && n.Rbrace.Line() > n.Pos().Line()
	if !multi {
		f.exprList(n.ElemList)
		f.tokenAt(n.Rbrace, "}")
		return
	}
	f.newline()
	f.indent++
	prevLine := n.Pos().Line()
	for i, elem := range n.ElemList {
		elemLine := StartPos(elem).Line()
		if i > 0 {
			if elemLine > prevLine {
				f.token(",")
				f.newline()
				if elemLine > f.lastSrcLine+1 {
					f.newline()
				}
			} else {
				f.token(",")
				f.space()
			}
		}
		f.node(elem)
		prevLine = EndPos(elem).Line()
	}
	f.token(",")
	if n.Rbrace.IsKnown() {
		f.emitCommentsBefore(n.Rbrace.Line(), n.Rbrace.Col())
	}
	f.indent--
	if !f.atLineStart {
		f.newline()
	}
	f.tokenAt(n.Rbrace, "}")
}

func (f *logosFormatter) hasCommentBetween(openPos, closePos Pos) bool {
	for i := f.cidx; i < len(f.comments); i++ {
		c := f.comments[i]
		if c.line > closePos.Line() || (c.line == closePos.Line() && c.col >= closePos.Col()) {
			return false
		}
		if c.line > openPos.Line() || (c.line == openPos.Line() && c.col > openPos.Col()) {
			return true
		}
	}
	return false
}

func (f *logosFormatter) formatStructBody(n *StructType) {
	if len(n.FieldList) == 0 {
		f.token("{}")
		return
	}
	f.space()
	f.token("{")
	f.newline()
	f.indent++
	f.formatStructFields(n.FieldList, n.TagList)
	f.indent--
	if !f.atLineStart {
		f.newline()
	}
	f.token("}")
}

func (f *logosFormatter) formatAssertedStructBody(n *AssertedStruct) {
	f.space()
	f.tokenAt(n.Lbrace, "{")
	if len(n.Struct.FieldList) == 0 {
		f.token("}")
		return
	}
	f.newline()
	f.indent++
	f.formatStructFields(n.Struct.FieldList, n.Struct.TagList)
	f.indent--
	if !f.atLineStart {
		f.newline()
	}
	f.token("}")
}

func (f *logosFormatter) formatStructFields(fields []*Field, tags []*BasicLit) {
	i0 := 0
	var typ Expr
	firstRow := true
	for i, field := range fields {
		if field.Name == nil || field.Type != typ {
			if i0 < i {
				if !firstRow {
					f.nextLine(StartPos(fields[i0]).Line())
				}
				f.formatFieldRow(fields, tags, i0, i)
				f.flushSameLineComments()
				firstRow = false
				i0 = i
			}
			typ = field.Type
		}
	}
	if !firstRow {
		f.nextLine(StartPos(fields[i0]).Line())
	}
	f.formatFieldRow(fields, tags, i0, len(fields))
	f.flushSameLineComments()
}

func (f *logosFormatter) formatFieldRow(fields []*Field, tags []*BasicLit, i, j int) {
	if i+1 == j && fields[i].Name == nil {
		f.node(fields[i].Type)
	} else {
		for k := i; k < j; k++ {
			if k > i {
				f.token(",")
				f.space()
			}
			f.node(fields[k].Name)
		}
		f.vtab()
		f.node(fields[i].Type)
	}
	if i < len(tags) && tags[i] != nil {
		f.vtab()
		f.node(tags[i])
	}
}

func (f *logosFormatter) formatInterfaceBody(n *InterfaceType) {
	if len(n.MethodList) == 0 {
		f.token("{}")
		return
	}
	f.space()
	f.token("{")
	f.newline()
	f.indent++
	for i, m := range n.MethodList {
		if i > 0 {
			f.nextLine(StartPos(m).Line())
		}
		if m.Name != nil {
			if pt, ok := m.Type.(*PropertyType); ok {
				if pt.Const {
					f.tokenAt(pt.Pos(), "const")
					f.space()
				}
				f.node(m.Name)
				f.space()
				f.node(pt.Type)
			} else {
				if m.Const {
					f.tokenAt(m.Pos(), "const")
					f.space()
				}
				f.node(m.Name)
				if ft, ok := m.Type.(*FuncType); ok {
					f.signature(ft)
				} else {
					f.space()
					f.node(m.Type)
				}
			}
		} else {
			f.node(m.Type)
		}
	}
	f.indent--
	if !f.atLineStart {
		f.newline()
	}
	f.token("}")
}

func (f *logosFormatter) blockStmt(b *BlockStmt) {
	f.tokenAt(b.Pos(), "{")
	hasComments := b.Rbrace.IsKnown() && f.hasCommentBetween(b.Pos(), b.Rbrace)
	if len(b.List) == 0 && !hasComments {
		f.tokenAt(b.Rbrace, "}")
		return
	}
	singleLine := len(b.List) == 1 && !hasComments && b.Rbrace.IsKnown() && b.Pos().Line() == b.Rbrace.Line()
	if singleLine {
		f.space()
		f.node(b.List[0])
		f.space()
		f.tokenAt(b.Rbrace, "}")
		return
	}
	f.newline()
	f.indent++
	f.stmtList(b.List)
	if b.Rbrace.IsKnown() {
		f.emitCommentsBefore(b.Rbrace.Line(), b.Rbrace.Col())
	}
	f.indent--
	if !f.atLineStart {
		f.newline()
	}
	f.tokenAt(b.Rbrace, "}")
}

func (f *logosFormatter) stmtList(list []Stmt) {
	first := true
	for _, s := range list {
		if _, empty := s.(*EmptyStmt); empty {
			continue
		}
		if !first {
			f.nextLine(StartPos(s).Line())
		}
		f.node(s)
		f.flushSameLineComments()
		first = false
	}
}

func (f *logosFormatter) formatSwitchBody(n *SwitchStmt) {
	f.token("{")
	if len(n.Body) == 0 && (!n.Rbrace.IsKnown() || !f.hasCommentBetween(n.Pos(), n.Rbrace)) {
		f.tokenAt(n.Rbrace, "}")
		return
	}
	f.newline()
	for i, c := range n.Body {
		if i > 0 {
			f.newline()
			if c.Pos().Line() > f.lastSrcLine+1 {
				f.newline()
			}
		}
		if c.Cases != nil {
			f.tokenAt(c.Pos(), "case")
			f.space()
			f.node(c.Cases)
		} else {
			f.tokenAt(c.Pos(), "default")
		}
		f.tokenAt(c.Colon, ":")
		if len(c.Body) > 0 {
			f.newline()
			f.indent++
			f.stmtList(c.Body)
			f.indent--
		}
	}
	if n.Rbrace.IsKnown() {
		f.indent++
		f.emitCommentsBefore(n.Rbrace.Line(), n.Rbrace.Col())
		f.indent--
	}
	if !f.atLineStart {
		f.newline()
	}
	f.tokenAt(n.Rbrace, "}")
}

func (f *logosFormatter) formatSelectBody(n *SelectStmt) {
	f.token("{")
	if len(n.Body) == 0 && (!n.Rbrace.IsKnown() || !f.hasCommentBetween(n.Pos(), n.Rbrace)) {
		f.tokenAt(n.Rbrace, "}")
		return
	}
	f.newline()
	for i, c := range n.Body {
		if i > 0 {
			f.newline()
			if c.Pos().Line() > f.lastSrcLine+1 {
				f.newline()
			}
		}
		if c.Comm != nil {
			f.tokenAt(c.Pos(), "case")
			f.space()
			f.node(c.Comm)
		} else {
			f.tokenAt(c.Pos(), "default")
		}
		f.tokenAt(c.Colon, ":")
		if len(c.Body) > 0 {
			f.newline()
			f.indent++
			f.stmtList(c.Body)
			f.indent--
		}
	}
	if n.Rbrace.IsKnown() {
		f.indent++
		f.emitCommentsBefore(n.Rbrace.Line(), n.Rbrace.Col())
		f.indent--
	}
	if !f.atLineStart {
		f.newline()
	}
	f.tokenAt(n.Rbrace, "}")
}

func (f *logosFormatter) formatSwitchExpr(n *SwitchExpr) {
	f.tokenAt(n.Pos(), "switch")
	f.space()
	if n.Init != nil {
		f.node(n.Init)
		f.token(";")
		f.space()
	}
	if n.Tag != nil {
		f.node(n.Tag)
		f.space()
	}
	f.tokenAt(n.Lbrace, "{")
	if len(n.Arms) == 0 {
		f.tokenAt(n.Rbrace, "}")
		return
	}
	f.newline()
	f.indent++
	for i, arm := range n.Arms {
		if i > 0 {
			f.nextLine(arm.Pos().Line())
		}
		f.node(arm)
		f.flushSameLineComments()
	}
	if n.Rbrace.IsKnown() {
		f.emitCommentsBefore(n.Rbrace.Line(), n.Rbrace.Col())
	}
	f.indent--
	if !f.atLineStart {
		f.newline()
	}
	f.tokenAt(n.Rbrace, "}")
}

func (f *logosFormatter) formatConstSwitch(n *ConstSwitchStmt) {
	f.tokenAt(n.Pos(), "const")
	f.space()
	f.token("switch")
	f.space()
	f.node(n.Targ)
	f.space()
	f.tokenAt(n.Lbrace, "{")
	if len(n.Cases) == 0 && (!n.Rbrace.IsKnown() || !f.hasCommentBetween(n.Lbrace, n.Rbrace)) {
		f.tokenAt(n.Rbrace, "}")
		return
	}
	f.newline()
	for i, c := range n.Cases {
		if i > 0 {
			f.newline()
			if c.Case.Line() > f.lastSrcLine+1 {
				f.newline()
			}
		}
		if c.Default {
			f.tokenAt(c.Case, "default")
		} else {
			f.tokenAt(c.Case, "case")
			f.space()
			for j, elem := range c.Elems {
				if j > 0 {
					f.token(",")
					f.space()
				}
				if elem.Tilde {
					f.tokenAt(elem.TildePos, "~")
				}
				f.node(elem.Type)
			}
		}
		f.tokenAt(c.Colon, ":")
		if len(c.Body) > 0 {
			f.newline()
			f.indent++
			f.stmtList(c.Body)
			f.indent--
		}
	}
	if n.Rbrace.IsKnown() {
		f.indent++
		f.emitCommentsBefore(n.Rbrace.Line(), n.Rbrace.Col())
		f.indent--
	}
	if !f.atLineStart {
		f.newline()
	}
	f.tokenAt(n.Rbrace, "}")
}
