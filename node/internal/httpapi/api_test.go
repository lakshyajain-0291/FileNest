package httpapi

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/service"
)

func TestStatus(t *testing.T) {
	fake := &fakeService{status: service.Status{
		Version: "1.2.3", PeerID: "12D3KooW", Network: "lab", Addresses: []string{"/ip4/10.0.0.1/tcp/4001"},
		ConnectedPeers: 2, Model: "m", Dimension: 384, MaxDepth: 3, Replication: 2, DefaultThreshold: 0.4,
		RootVectors: 16, HostedNodes: 5, HostedEntries: 40, LibraryFiles: 7,
		Embedder: service.Healthy, IPFS: service.Unavailable,
	}}
	rec := serve(New(fake, Options{}), local("GET", "/api/v1/status", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d", rec.Code)
	}
	m := decode(t, rec)
	assertKeys(t, "Status", m, "version", "peerId", "network", "addresses", "connectedPeers", "peers", "model",
		"dimension", "maxDepth", "replication", "defaultThreshold", "rootVectors", "hostedNodes", "hostedEntries",
		"libraryFiles", "health")
	assertKeys(t, "health", m["health"], "embedder", "ipfs")
	if h := m["health"].(map[string]any); h["embedder"] != "ok" || h["ipfs"] != "unavailable" {
		t.Errorf("health = %v", h)
	}
	if peers, ok := m["peers"].([]any); !ok || len(peers) != 0 {
		t.Errorf("peers = %#v, want an empty array (not null)", m["peers"])
	}
	if m["peerId"] != "12D3KooW" || m["defaultThreshold"] != 0.4 || m["hostedEntries"] != 40.0 {
		t.Errorf("status = %v", m)
	}
}

func TestLibrary(t *testing.T) {
	at := time.Date(2026, 10, 5, 9, 30, 0, 0, time.UTC)
	fake := &fakeService{library: []service.LibraryEntry{
		{Name: "notes.md", CID: "bafy1", Size: 12, Status: service.Duplicate, AddedAt: at},
	}}
	m := decode(t, serve(New(fake, Options{}), local("GET", "/api/v1/files", nil)))
	files := m["files"].([]any)
	if len(files) != 1 {
		t.Fatalf("files = %v", files)
	}
	assertKeys(t, "LibraryEntry", files[0], "name", "cid", "size", "status", "addedAt")
	e := files[0].(map[string]any)
	if e["addedAt"] != "2026-10-05T09:30:00Z" || e["status"] != "duplicate" || e["size"] != 12.0 {
		t.Errorf("entry = %v", e)
	}

	m = decode(t, serve(New(&fakeService{}, Options{}), local("GET", "/api/v1/files", nil)))
	if files, ok := m["files"].([]any); !ok || len(files) != 0 {
		t.Errorf("empty library = %#v, want []", m["files"])
	}
}

func TestSearch(t *testing.T) {
	fake := &fakeService{searchRes: service.SearchResult{
		Query: "space shuttle", Threshold: 0.35, Complete: false, Took: 1500 * time.Microsecond,
		Hits: []service.Hit{
			{CID: "bafy1", Similarity: 0.81, Origins: []string{"p1", "p2"}, Name: "shuttle.txt"},
			{CID: "bafy2", Similarity: 0.52},
		},
	}}
	h := New(fake, Options{})
	rec := serve(h, local("GET", "/api/v1/search?q=+space+shuttle+&threshold=0.35", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d: %s", rec.Code, rec.Body)
	}
	if fake.searchReq.Text != "space shuttle" || fake.searchReq.Threshold == nil ||
		*fake.searchReq.Threshold != 0.35 || fake.searchReq.Limit != defaultLimit {
		t.Errorf("request = %+v", fake.searchReq)
	}
	m := decode(t, rec)
	assertKeys(t, "SearchResult", m, "query", "threshold", "complete", "hits", "tookMs")
	if m["tookMs"] != 1.5 || m["complete"] != false {
		t.Errorf("result = %v", m)
	}
	hits := m["hits"].([]any)
	assertKeys(t, "Hit with name", hits[0], "cid", "similarity", "origins", "name")
	assertKeys(t, "Hit without name", hits[1], "cid", "similarity", "origins")
	if o, ok := hits[1].(map[string]any)["origins"].([]any); !ok || len(o) != 0 {
		t.Errorf("origins = %#v, want []", hits[1])
	}

	serve(h, local("GET", "/api/v1/search?q=x&limit=0", nil))
	if fake.searchReq.Limit != 0 || fake.searchReq.Threshold != nil {
		t.Errorf("limit=0 request = %+v, want all hits and the default threshold", fake.searchReq)
	}
	serve(h, local("GET", "/api/v1/search?q=x&limit=1000&threshold=-1", nil))
	if fake.searchReq.Limit != 1000 || *fake.searchReq.Threshold != -1 {
		t.Errorf("request = %+v", fake.searchReq)
	}
}

func TestSearchValidation(t *testing.T) {
	h := New(&fakeService{}, Options{})
	for _, q := range []string{
		"", "?q=", "?q=%20%20", "?q=x&threshold=1.01", "?q=x&threshold=-2", "?q=x&threshold=NaN",
		"?q=x&threshold=abc", "?q=x&limit=-1", "?q=x&limit=1001", "?q=x&limit=2.5", "?q=x&limit=ten",
	} {
		t.Run(q, func(t *testing.T) {
			assertError(t, serve(h, local("GET", "/api/v1/search"+q, nil)), http.StatusBadRequest, codeInvalid)
		})
	}
}

func TestPreview(t *testing.T) {
	fake := &fakeService{preview: service.Preview{Size: 42, MediaType: "text/plain; charset=utf-8", Snippet: "Hello"}}
	m := decode(t, serve(New(fake, Options{}), local("GET", "/api/v1/files/bafyX/preview", nil)))
	assertKeys(t, "Preview", m, "cid", "size", "mediaType", "snippet")
	if m["cid"] != "bafyX" || m["snippet"] != "Hello" {
		t.Errorf("preview = %v", m)
	}
	fake.preview.Name = "a.txt"
	m = decode(t, serve(New(fake, Options{}), local("GET", "/api/v1/files/bafyX/preview", nil)))
	if m["name"] != "a.txt" {
		t.Errorf("preview name = %v", m["name"])
	}
}

// closeTracker records Close.
type closeTracker struct {
	io.Reader
	closed bool
}

func (c *closeTracker) Close() error {
	c.closed = true
	return nil
}

func TestContent(t *testing.T) {
	data := bytes.Repeat([]byte("0123456789"), 100_000)
	body := &closeTracker{Reader: bytes.NewReader(data)}
	fake := &fakeService{content: service.Content{Body: body, Name: "Résumé \"final\".txt", Size: int64(len(data)), MediaType: "text/plain; charset=utf-8"}}
	rec := serve(New(fake, Options{}), local("GET", "/api/v1/files/bafy1/content?download=true", nil))
	if rec.Code != http.StatusOK || !bytes.Equal(rec.Body.Bytes(), data) {
		t.Fatalf("status = %d, %d bytes", rec.Code, rec.Body.Len())
	}
	if !body.closed {
		t.Error("content body not closed")
	}
	h := rec.Header()
	want := map[string]string{
		"Content-Type":        "text/plain; charset=utf-8",
		"Content-Length":      fmt.Sprint(len(data)),
		"Content-Disposition": `attachment; filename="R_sum_ _final_.txt"; filename*=UTF-8''R%C3%A9sum%C3%A9%20%22final%22.txt`,
	}
	for k, v := range want {
		if h.Get(k) != v {
			t.Errorf("%s = %q, want %q", k, h.Get(k), v)
		}
	}
	if !strings.HasPrefix(h.Get("Content-Security-Policy"), "sandbox;") {
		t.Errorf("CSP = %q, want a sandbox", h.Get("Content-Security-Policy"))
	}

	// Unknown name, size and type; shown inline.
	fake.content = service.Content{Body: io.NopCloser(strings.NewReader("<script>alert(1)</script>"))}
	rec = serve(New(fake, Options{}), local("GET", "/api/v1/files/bafy2/content", nil))
	h = rec.Header()
	if h.Get("Content-Type") != "application/octet-stream" || h.Get("Content-Length") != "" ||
		h.Get("Content-Disposition") != `inline; filename="bafy2"; filename*=UTF-8''bafy2` {
		t.Errorf("headers = %v", h)
	}

	// Active content opened inline is shown as text; downloads keep the type.
	for _, tc := range []struct{ query, ctype string }{
		{"", "text/plain; charset=utf-8"},
		{"?download=true", "text/html; charset=utf-8"},
	} {
		fake.content = service.Content{Body: io.NopCloser(strings.NewReader("<script>")), Name: "x.html", MediaType: "text/html; charset=utf-8"}
		rec = serve(New(fake, Options{}), local("GET", "/api/v1/files/bafy4/content"+tc.query, nil))
		if ct := rec.Header().Get("Content-Type"); ct != tc.ctype {
			t.Errorf("HTML%s: Content-Type = %q, want %q", tc.query, ct, tc.ctype)
		}
		if rec.Header().Get("X-Content-Type-Options") != "nosniff" || !strings.HasPrefix(rec.Header().Get("Content-Security-Policy"), "sandbox;") {
			t.Errorf("HTML%s: headers = %v", tc.query, rec.Header())
		}
	}

	// PDFs are not sandboxed (browsers would refuse to render them).
	fake.content = service.Content{Body: io.NopCloser(strings.NewReader("%PDF")), MediaType: "application/pdf"}
	rec = serve(New(fake, Options{}), local("GET", "/api/v1/files/bafy3/content", nil))
	if csp := rec.Header().Get("Content-Security-Policy"); strings.Contains(csp, "sandbox") || !strings.Contains(csp, "default-src 'none'") {
		t.Errorf("PDF CSP = %q", csp)
	}
}

func TestContentRejectsBadDownload(t *testing.T) {
	fake := &fakeService{}
	assertError(t, serve(New(fake, Options{}), local("GET", "/api/v1/files/bafy1/content?download=maybe", nil)),
		http.StatusBadRequest, codeInvalid)
	if fake.openCalled {
		t.Error("Open called for an invalid request")
	}
}

func TestErrorMapping(t *testing.T) {
	cases := []struct {
		err    error
		status int
		code   string
	}{
		{fmt.Errorf("%w: malformed CID", service.ErrInvalid), http.StatusBadRequest, codeInvalid},
		{fmt.Errorf("%w: bafy1", service.ErrNotFound), http.StatusNotFound, codeNotFound},
		{fmt.Errorf("%w: .exe", service.ErrUnsupported), http.StatusUnsupportedMediaType, codeUnsupported},
		{fmt.Errorf("%w: embedding service", service.ErrUnavailable), http.StatusServiceUnavailable, codeUnavailable},
		{errors.New("dial tcp 10.9.9.9:5001: secret detail"), http.StatusInternalServerError, codeInternal},
	}
	paths := []string{"/api/v1/status", "/api/v1/files", "/api/v1/search?q=x", "/api/v1/files/c/preview", "/api/v1/files/c/content"}

	var logs bytes.Buffer
	defer slog.SetDefault(slog.Default())
	slog.SetDefault(slog.New(slog.NewTextHandler(&logs, nil)))
	for _, c := range cases {
		h := New(&fakeService{err: c.err}, Options{})
		for _, p := range paths {
			t.Run(c.code+p, func(t *testing.T) {
				msg := assertError(t, serve(h, local("GET", p, nil)), c.status, c.code)
				if c.status == http.StatusInternalServerError {
					if strings.Contains(msg, "secret") {
						t.Errorf("500 message leaks details: %q", msg)
					}
				} else if want := strings.TrimPrefix(c.err.Error(), "service: "); msg != want {
					t.Errorf("message = %q, want %q", msg, want)
				}
			})
		}
	}
	if !strings.Contains(logs.String(), "secret detail") {
		t.Errorf("unexpected error not logged; log: %s", logs.String())
	}
}

func TestRouting(t *testing.T) {
	h := New(&fakeService{}, Options{})
	rec := serve(h, local("DELETE", "/api/v1/files", nil))
	assertError(t, rec, http.StatusMethodNotAllowed, codeMethod)
	if allow := rec.Header().Get("Allow"); allow != "GET, HEAD, POST" {
		t.Errorf("Allow = %q", allow)
	}
	rec = serve(h, local("POST", "/api/v1/search?q=x", nil))
	assertError(t, rec, http.StatusMethodNotAllowed, codeMethod)
	if allow := rec.Header().Get("Allow"); allow != "GET, HEAD" {
		t.Errorf("Allow = %q", allow)
	}
	assertError(t, serve(h, local("GET", "/api/v1/nope", nil)), http.StatusNotFound, codeNotFound)
	assertError(t, serve(h, local("GET", "/api/v2/status", nil)), http.StatusNotFound, codeNotFound)
}

func TestSecurityHeaders(t *testing.T) {
	h := New(&fakeService{}, Options{})
	for _, p := range []string{"/", "/api/v1/status"} {
		hdr := serve(h, local("GET", p, nil)).Header()
		for k, want := range map[string]string{
			"X-Content-Type-Options":       "nosniff",
			"Referrer-Policy":              "no-referrer",
			"X-Frame-Options":              "DENY",
			"Cross-Origin-Resource-Policy": "same-origin",
		} {
			if hdr.Get(k) != want {
				t.Errorf("%s %s = %q, want %q", p, k, hdr.Get(k), want)
			}
		}
		csp := hdr.Get("Content-Security-Policy")
		for _, d := range []string{"default-src 'none'", "script-src 'self'", "frame-ancestors 'none'"} {
			if !strings.Contains(csp, d) {
				t.Errorf("%s CSP %q lacks %q", p, csp, d)
			}
		}
	}
}

func TestContentDisposition(t *testing.T) {
	cases := map[string]string{
		"plain.txt":   `inline; filename="plain.txt"; filename*=UTF-8''plain.txt`,
		"a b;c.txt":   `inline; filename="a b;c.txt"; filename*=UTF-8''a%20b%3Bc.txt`,
		"日本.md":       `inline; filename="__.md"; filename*=UTF-8''%E6%97%A5%E6%9C%AC.md`,
		"x\r\ny\\z":   `inline; filename="x__y_z"; filename*=UTF-8''x%0D%0Ay%5Cz`,
		"it's (1).md": `inline; filename="it's (1).md"; filename*=UTF-8''it%27s%20%281%29.md`,
	}
	for name, want := range cases {
		if got := contentDisposition("inline", name); got != want {
			t.Errorf("contentDisposition(%q) = %s, want %s", name, got, want)
		}
	}
}
