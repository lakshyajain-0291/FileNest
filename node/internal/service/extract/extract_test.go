package extract

import (
	"errors"
	"strings"
	"testing"
	"unicode/utf8"
)

// bom is the UTF-8 byte-order mark.
var bom = string([]byte{0xEF, 0xBB, 0xBF})

func TestText(t *testing.T) {
	tests := []struct {
		name, file, content string
		want                string // when wantErr is empty
		wantErr             string // substring of the ErrUnsupported error
	}{
		{name: "plain", file: "a.txt", content: "hello world", want: "hello world"},
		{name: "extension case", file: "README.MD", content: "# Title\n", want: "# Title\n"},
		{name: "byte-order mark", file: "a.csv", content: bom + "x,y\n1,2", want: "x,y\n1,2"},
		{name: "json", file: "a.json", content: `{"k": "v"}`, want: `{"k": "v"}`},
		{name: "log", file: "dir/server.log", content: "started", want: "started"},
		{
			name:    "html",
			file:    "page.HTM",
			content: "<html><head><title>T</title><style>p{color:red}</style><script>var x = '<p>';</script></head><body><p>Fish &amp; chips</p><br/><p>second</p><!-- note --></body></html>",
			want:    "T Fish & chips second",
		},
		{name: "unsupported", file: "paper.pdf", content: "%PDF", wantErr: ".pdf files"},
		{name: "no extension", file: "Makefile", content: "all:", wantErr: "without an extension"},
		{name: "not UTF-8", file: "a.txt", content: "caf\xe9", wantErr: "not UTF-8"},
		{name: "blank", file: "a.md", content: " \n\t", wantErr: "no text"},
		{name: "html without text", file: "a.html", content: "<script>x()</script>", wantErr: "no text"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := Text(tt.file, []byte(tt.content))
			if tt.wantErr != "" {
				if !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("Text = %q, %v; want ErrUnsupported containing %q", got, err, tt.wantErr)
				}
				return
			}
			if err != nil || got != tt.want {
				t.Fatalf("Text = %q, %v; want %q", got, err, tt.want)
			}
		})
	}
}

func TestUnsupportedNamesSupportedTypes(t *testing.T) {
	_, err := Text("a.docx", []byte("x"))
	if err == nil || !strings.Contains(err.Error(), ".csv, .htm, .html, .json") {
		t.Fatalf("error %v does not list the supported types", err)
	}
}

func TestMediaType(t *testing.T) {
	tests := []struct {
		name, file string
		head       []byte
		want       string
	}{
		{"supported format", "notes.Md", nil, "text/markdown; charset=utf-8"},
		{"csv not taken from the system", "a.csv", nil, "text/csv; charset=utf-8"},
		{"system type", "photo.png", nil, "image/png"},
		{"unknown name, text", "", []byte("just words"), "text/plain; charset=utf-8"},
		{"unknown name, html", "", []byte("<!DOCTYPE html><p>x"), "text/html; charset=utf-8"},
		{"unknown name, binary", "", []byte{0, 1, 2, 3}, "application/octet-stream"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := MediaType(tt.file, tt.head); got != tt.want {
				t.Fatalf("MediaType(%q) = %q, want %q", tt.file, got, tt.want)
			}
		})
	}
}

func TestSnippet(t *testing.T) {
	long := strings.Repeat("é ", 300) // 600 characters
	tests := []struct {
		name, mediaType, prefix, want string
	}{
		{"whitespace collapsed", "text/plain; charset=utf-8", "  a\n\n b\t c ", "a b c"},
		{"markdown", "text/markdown; charset=utf-8", "# T\nbody", "# T body"},
		{"json", "application/json", `{"a": 1}`, `{"a": 1}`},
		{"html", "text/html; charset=utf-8", "<h1>Title</h1><p>Body</p>", "Title Body"},
		{"truncated", "text/plain", long, ""}, // checked below
		{"cut character dropped", "text/plain", "ab\xc3", "ab"},
		{"binary type", "application/octet-stream", "abc", ""},
		{"not UTF-8", "text/plain", "a\xffb", ""},
		{"malformed type", "", "abc", ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := Snippet(tt.mediaType, []byte(tt.prefix))
			if tt.name == "truncated" {
				if n := utf8.RuneCountInString(got); n > SnippetLength || n < SnippetLength-1 || !strings.HasPrefix(long, got) {
					t.Fatalf("Snippet has %d characters, want %d, a prefix of the text", n, SnippetLength)
				}
				return
			}
			if got != tt.want {
				t.Fatalf("Snippet = %q, want %q", got, tt.want)
			}
		})
	}
}
