package httpapi

import (
	"bytes"
	"io/fs"
	"net/http"
	"os/exec"
	"path"
	"regexp"
	"strings"
	"testing"
)

func TestUIServed(t *testing.T) {
	h := New(&fakeService{}, Options{Version: "v9 <b>", MaxUploadBytes: 5 << 20})
	cases := []struct{ path, ctype, contains string }{
		{"/", "text/html; charset=utf-8", `content="v9 &lt;b&gt;"`},
		{"/library", "text/html; charset=utf-8", `content="5242880"`},
		{"/network/", "text/html; charset=utf-8", "<title>FileNest</title>"},
		{"/css/base.css", "text/css; charset=utf-8", "--accent"},
		{"/css/views.css", "text/css; charset=utf-8", ".searchbar"},
		{"/js/main.js", "text/javascript; charset=utf-8", "import"},
		{"/js/views/search.js", "text/javascript; charset=utf-8", "export function mount"},
		{"/favicon.svg", "image/svg+xml", "<svg"},
	}
	for _, c := range cases {
		rec := serve(h, local("GET", c.path, nil))
		if rec.Code != http.StatusOK || rec.Header().Get("Content-Type") != c.ctype {
			t.Errorf("%s: status %d, type %q; want 200 %q", c.path, rec.Code, rec.Header().Get("Content-Type"), c.ctype)
		}
		if !strings.Contains(rec.Body.String(), c.contains) {
			t.Errorf("%s does not contain %q", c.path, c.contains)
		}
	}
	if body := serve(h, local("GET", "/", nil)).Body.String(); strings.Contains(body, "{{") {
		t.Error("index.html has unfilled placeholders")
	}

	if rec := serve(h, local("GET", "/js/missing.js", nil)); rec.Code != http.StatusNotFound {
		t.Errorf("missing asset: status %d, want 404", rec.Code)
	}
	if rec := serve(h, local("POST", "/", nil)); rec.Code != http.StatusMethodNotAllowed {
		t.Errorf("POST /: status %d, want 405", rec.Code)
	}

	rec := serve(h, local("GET", "/js/api.js", nil))
	etag := rec.Header().Get("ETag")
	req := local("GET", "/js/api.js", nil)
	req.Header.Set("If-None-Match", etag)
	if rec := serve(h, req); etag == "" || rec.Code != http.StatusNotModified {
		t.Errorf("revalidation with ETag %q: status %d, want 304", etag, rec.Code)
	}
}

// uiPaths lists the embedded UI files.
func uiPaths(t *testing.T) []string {
	t.Helper()
	var paths []string
	err := fs.WalkDir(uiFiles, "ui", func(p string, d fs.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			paths = append(paths, p)
		}
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	return paths
}

// The UI must work offline on a LAN: no CDN, fonts or other external
// resources. The SVG namespace is an identifier, not a fetch.
func TestUIHasNoExternalURLs(t *testing.T) {
	url := regexp.MustCompile(`(?i)(https?:)?//[a-z0-9.-]+\.[a-z]{2,}[^\s"'<>)]*`)
	for _, p := range uiPaths(t) {
		data, _ := fs.ReadFile(uiFiles, p)
		for _, m := range url.FindAllString(string(data), -1) {
			if m != "http://www.w3.org/2000/svg" {
				t.Errorf("%s refers to %s", p, m)
			}
		}
	}
}

// Every relative module import resolves to an embedded file, and every
// file type has a content type.
func TestUIModulesResolve(t *testing.T) {
	importRe := regexp.MustCompile(`(?m)^\s*(?:import|export)\b[^"']*?from\s+"(\.[^"]+)"`)
	for _, p := range uiPaths(t) {
		if _, ok := uiTypes[path.Ext(p)]; !ok {
			t.Errorf("%s has no content type", p)
		}
		if path.Ext(p) != ".js" {
			continue
		}
		data, _ := fs.ReadFile(uiFiles, p)
		for _, m := range importRe.FindAllStringSubmatch(string(data), -1) {
			target := path.Join(path.Dir(p), m[1])
			if _, err := fs.Stat(uiFiles, target); err != nil {
				t.Errorf("%s imports %s, which does not exist", p, m[1])
			}
		}
	}
}

// TestUIJavaScriptSyntax runs node --check on every script when Node.js is
// installed. The source goes through stdin with --input-type=module: given
// a .js path, node guesses the module type and lets a broken ES module
// pass.
func TestUIJavaScriptSyntax(t *testing.T) {
	node, err := exec.LookPath("node")
	if err != nil {
		t.Skip("node not installed")
	}
	for _, p := range uiPaths(t) {
		if path.Ext(p) != ".js" {
			continue
		}
		src, _ := fs.ReadFile(uiFiles, p)
		cmd := exec.Command(node, "--input-type=module", "--check")
		cmd.Stdin = bytes.NewReader(src)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Errorf("node --check %s: %v\n%s", p, err, out)
		}
	}
}
