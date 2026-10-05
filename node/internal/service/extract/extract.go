// Package extract turns a file's bytes into the text FileNest embeds, the
// input of the embedding function E for a file (paper Section 4.1). The
// format is chosen by the file name's extension, case-insensitively; adding
// a format is one entry in the formats table.
package extract

import (
	"bytes"
	"errors"
	"fmt"
	"maps"
	"mime"
	"net/http"
	"path/filepath"
	"slices"
	"strings"
	"unicode/utf8"

	"golang.org/x/net/html"
)

// ErrUnsupported is wrapped by every error of Text: the file's type has no
// extractor, or its content is not text that can be embedded.
var ErrUnsupported = errors.New("unsupported file")

// SnippetLength is the length of a snippet, in characters.
const SnippetLength = 400

// format is how FileNest reads one file type.
type format struct {
	mediaType string
	text      func(data []byte) (string, error)
}

// formats maps lower-case extensions to their format. Media types are kept
// here rather than taken from the operating system because Windows'
// registry maps some of these extensions to unrelated types (e.g. .csv to a
// spreadsheet application).
var formats = map[string]format{
	".txt":      {"text/plain; charset=utf-8", plainText},
	".log":      {"text/plain; charset=utf-8", plainText},
	".md":       {"text/markdown; charset=utf-8", plainText},
	".markdown": {"text/markdown; charset=utf-8", plainText},
	".rst":      {"text/x-rst; charset=utf-8", plainText},
	".csv":      {"text/csv; charset=utf-8", plainText},
	".json":     {"application/json", plainText},
	".html":     {"text/html; charset=utf-8", htmlText},
	".htm":      {"text/html; charset=utf-8", htmlText},
}

// Text returns the text to embed for a file named name with content data.
// Only the name's extension is used.
func Text(name string, data []byte) (string, error) {
	ext := strings.ToLower(filepath.Ext(name))
	f, ok := formats[ext]
	if !ok {
		kind := "files without an extension"
		if ext != "" {
			kind = ext + " files"
		}
		return "", fmt.Errorf("%w: cannot index %s; supported types are %s",
			ErrUnsupported, kind, strings.Join(slices.Sorted(maps.Keys(formats)), ", "))
	}
	return f.text(data)
}

// MediaType returns the media type of a file named name (may be empty)
// whose content starts with head: the type of a supported format, else the
// type the system associates with the extension, else the type sniffed from
// head.
func MediaType(name string, head []byte) string {
	ext := strings.ToLower(filepath.Ext(name))
	if f, ok := formats[ext]; ok {
		return f.mediaType
	}
	if t := mime.TypeByExtension(ext); ext != "" && t != "" {
		return t
	}
	return http.DetectContentType(head)
}

// Snippet returns the first SnippetLength characters of the text of a file
// of the given media type whose content starts with prefix, whitespace
// collapsed; "" if the type is not text or the content cannot be read as
// text. The media type, not the name, selects the extractor so that files
// whose name this node does not know (found in other peers' libraries) are
// previewed from their sniffed type. A character cut at the end of prefix
// is dropped.
func Snippet(mediaType string, prefix []byte) string {
	t, _, err := mime.ParseMediaType(mediaType)
	if err != nil {
		return ""
	}
	read := plainText
	switch {
	case t == "text/html":
		read = htmlText
	case strings.HasPrefix(t, "text/"), t == "application/json":
	default:
		return ""
	}
	text, err := read(trimCutRune(prefix))
	if err != nil {
		return ""
	}
	snippet := strings.Join(strings.Fields(text), " ")
	if utf8.RuneCountInString(snippet) > SnippetLength {
		snippet = strings.TrimSpace(string([]rune(snippet)[:SnippetLength]))
	}
	return snippet
}

// plainText reads data as UTF-8 text, dropping a byte-order mark. Blank
// text is rejected: it has no meaningful embedding and the embedding
// service refuses empty input.
func plainText(data []byte) (string, error) {
	data = bytes.TrimPrefix(data, []byte("\uFEFF"))
	if !utf8.Valid(data) {
		return "", fmt.Errorf("%w: the content is not UTF-8 text", ErrUnsupported)
	}
	text := string(data)
	if strings.TrimSpace(text) == "" {
		return "", fmt.Errorf("%w: the file has no text to index", ErrUnsupported)
	}
	return text, nil
}

// htmlText returns the text content of an HTML document with entities
// decoded, without markup and without the content of script and style
// elements, whitespace collapsed. Every tag separates words, which keeps
// block elements apart at the cost of splitting words around inline tags.
func htmlText(data []byte) (string, error) {
	doc, err := plainText(data)
	if err != nil {
		return "", err
	}
	var b strings.Builder
	inRaw := false // inside <script> or <style>
	z := html.NewTokenizer(strings.NewReader(doc))
	for {
		switch z.Next() {
		case html.ErrorToken: // io.EOF, the only error reading a string
			// plainText rejects a document without text.
			return plainText([]byte(strings.Join(strings.Fields(b.String()), " ")))
		case html.TextToken:
			if !inRaw {
				b.Write(z.Text())
			}
		case html.StartTagToken:
			name, _ := z.TagName()
			inRaw = string(name) == "script" || string(name) == "style"
			b.WriteByte(' ')
		case html.EndTagToken, html.SelfClosingTagToken:
			inRaw = false
			b.WriteByte(' ')
		}
	}
}

// trimCutRune drops an incomplete UTF-8 sequence at the end of b, left by
// cutting a file after a fixed number of bytes.
func trimCutRune(b []byte) []byte {
	i := len(b) - 1
	for i >= 0 && len(b)-i < utf8.UTFMax && !utf8.RuneStart(b[i]) {
		i--
	}
	if i >= 0 && !utf8.FullRune(b[i:]) {
		return b[:i]
	}
	return b
}
