package httpapi

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"sort"
	"strings"
	"sync"
	"testing"

	"github.com/lakshyajain-0291/FileNest/node/internal/service"
)

// fakeService is a scriptable service.API.
type fakeService struct {
	mu    sync.Mutex
	added []addedFile
	// addFn replaces the default Add, which reads everything and indexes
	// it, except that names ending in .bin are unsupported.
	addFn func(name string, r io.Reader) service.AddResult

	library    []service.LibraryEntry
	searchReq  service.SearchRequest
	searchRes  service.SearchResult
	preview    service.Preview
	content    service.Content
	status     service.Status
	err        error // returned by every method that returns an error
	openCalled bool
}

type addedFile struct {
	name string
	data string
}

var _ service.API = (*fakeService)(nil)

func (f *fakeService) Add(ctx context.Context, name string, r io.Reader) service.AddResult {
	if f.addFn != nil {
		return f.addFn(name, r)
	}
	if strings.HasSuffix(name, ".bin") {
		return service.AddResult{Name: name, Status: service.Failed, Error: "unsupported file type .bin"}
	}
	data, err := io.ReadAll(r)
	if err != nil {
		return service.AddResult{Name: name, Status: service.Failed, Error: err.Error()}
	}
	f.mu.Lock()
	f.added = append(f.added, addedFile{name, string(data)})
	f.mu.Unlock()
	return service.AddResult{Name: name, CID: "bafy-" + name, Size: int64(len(data)), Status: service.Indexed}
}

func (f *fakeService) Library(ctx context.Context) ([]service.LibraryEntry, error) {
	return f.library, f.err
}

func (f *fakeService) Search(ctx context.Context, req service.SearchRequest) (service.SearchResult, error) {
	f.searchReq = req
	return f.searchRes, f.err
}

func (f *fakeService) Preview(ctx context.Context, cid string) (service.Preview, error) {
	if f.err != nil {
		return service.Preview{}, f.err
	}
	p := f.preview
	p.CID = cid
	return p, nil
}

func (f *fakeService) Open(ctx context.Context, cid string) (service.Content, error) {
	f.openCalled = true
	return f.content, f.err
}

func (f *fakeService) Status(ctx context.Context) (service.Status, error) {
	return f.status, f.err
}

// tokenSet is a TokenChecker accepting its members.
type tokenSet map[string]bool

func (s tokenSet) Valid(token string) bool { return s[token] }

// local is a request from this machine; remote turns it into one from
// another machine on the LAN.
func local(method, target string, body io.Reader) *http.Request {
	r := httptest.NewRequest(method, target, body)
	r.RemoteAddr = "127.0.0.1:50123"
	r.Host = "127.0.0.1:7080"
	return r
}

func remote(r *http.Request) *http.Request {
	r.RemoteAddr = "192.168.1.20:50123"
	r.Host = "192.168.1.10:7080"
	return r
}

func serve(h http.Handler, r *http.Request) *httptest.ResponseRecorder {
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, r)
	return rec
}

// decode parses a JSON object response.
func decode(t *testing.T, rec *httptest.ResponseRecorder) map[string]any {
	t.Helper()
	if ct := rec.Header().Get("Content-Type"); ct != "application/json; charset=utf-8" {
		t.Fatalf("Content-Type = %q, want JSON", ct)
	}
	var m map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &m); err != nil {
		t.Fatalf("body %q: %v", rec.Body.String(), err)
	}
	return m
}

// assertKeys checks that a JSON object has exactly the given fields.
func assertKeys(t *testing.T, what string, v any, want ...string) {
	t.Helper()
	m, ok := v.(map[string]any)
	if !ok {
		t.Fatalf("%s is %T, want an object", what, v)
	}
	var got []string
	for k := range m {
		got = append(got, k)
	}
	sort.Strings(got)
	sort.Strings(want)
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Errorf("%s fields = %v, want %v", what, got, want)
	}
}

// assertError checks an OpenAPI Error response.
func assertError(t *testing.T, rec *httptest.ResponseRecorder, status int, code string) string {
	t.Helper()
	if rec.Code != status {
		t.Fatalf("status = %d, want %d (body %s)", rec.Code, status, rec.Body.String())
	}
	m := decode(t, rec)
	assertKeys(t, "error body", m, "error")
	e := m["error"].(map[string]any)
	assertKeys(t, "error", e, "code", "message")
	if e["code"] != code {
		t.Errorf("code = %v, want %s", e["code"], code)
	}
	return e["message"].(string)
}
