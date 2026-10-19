package client

import (
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strconv"
	"strings"
	"testing"
)

// fakeNode emulates the endpoints of api/openapi/filenest-v1.yaml.
type fakeNode struct {
	token    string // required bearer token; empty accepts all
	maxBytes int64  // request bodies above it get 413; 0 for no limit
	files    map[string]string
	lastAdd  []string // names of the last add request
	lastAuth string
	// refuseStop makes stop requests fail as they do from another
	// machine; stops counts the accepted ones.
	refuseStop bool
	stops      int
}

func (f *fakeNode) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	f.lastAuth = r.Header.Get("Authorization")
	if f.token != "" && f.lastAuth != "Bearer "+f.token {
		writeError(w, http.StatusUnauthorized, "unauthenticated", "a valid access token is required")
		return
	}
	switch {
	case r.Method == http.MethodGet && r.URL.Path == "/api/v1/status":
		writeJSON(w, map[string]any{
			"version": "1.0", "peerId": "12D3KooWA", "network": "lab", "connectedPeers": 2,
			"model": "m", "defaultThreshold": 0.4,
			"health": map[string]string{"embedder": "ok", "ipfs": "unavailable"},
		})
	case r.Method == http.MethodPost && r.URL.Path == "/api/v1/files":
		f.add(w, r)
	case r.Method == http.MethodGet && r.URL.Path == "/api/v1/search":
		q := r.URL.Query()
		if q.Get("q") == "" {
			writeError(w, http.StatusBadRequest, "invalid_argument", "empty query")
			return
		}
		threshold, _ := strconv.ParseFloat(q.Get("threshold"), 64)
		writeJSON(w, map[string]any{
			"query": q.Get("q"), "threshold": threshold, "complete": q.Get("limit") != "1",
			"hits":   []map[string]any{{"cid": "bafy1", "similarity": 0.9, "origins": []string{"A"}, "name": "a.txt"}},
			"tookMs": 12.5,
		})
	case r.Method == http.MethodGet && strings.HasPrefix(r.URL.Path, "/api/v1/files/"):
		f.file(w, r)
	case r.Method == http.MethodPost && r.URL.Path == "/api/v1/node/stop":
		if f.refuseStop {
			writeError(w, http.StatusForbidden, "forbidden", "a node can only be stopped from its own machine")
			return
		}
		f.stops++
		w.WriteHeader(http.StatusAccepted)
	default:
		http.NotFound(w, r)
	}
}

func (f *fakeNode) add(w http.ResponseWriter, r *http.Request) {
	if f.maxBytes > 0 {
		r.Body = http.MaxBytesReader(w, r.Body, f.maxBytes)
	}
	mr, err := r.MultipartReader()
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_argument", err.Error())
		return
	}
	f.lastAdd = nil
	var results []map[string]any
	for {
		part, err := mr.NextPart()
		if err == io.EOF {
			break
		}
		if _, tooLarge := errors.AsType[*http.MaxBytesError](err); tooLarge {
			writeError(w, http.StatusRequestEntityTooLarge, "too_large", "request too large")
			return
		}
		if err != nil {
			writeError(w, http.StatusBadRequest, "invalid_argument", err.Error())
			return
		}
		data, err := io.ReadAll(part)
		if _, tooLarge := errors.AsType[*http.MaxBytesError](err); tooLarge {
			writeError(w, http.StatusRequestEntityTooLarge, "too_large", "request too large")
			return
		}
		name := part.FileName()
		f.lastAdd = append(f.lastAdd, name)
		if strings.HasSuffix(name, ".bin") {
			results = append(results, map[string]any{"name": name, "status": "failed", "error": "unsupported file type"})
			continue
		}
		cid := "bafy-" + name
		f.files[cid] = string(data)
		results = append(results, map[string]any{"name": name, "cid": cid, "size": len(data), "status": "indexed"})
	}
	writeJSON(w, map[string]any{"files": results})
}

func (f *fakeNode) file(w http.ResponseWriter, r *http.Request) {
	rest := strings.TrimPrefix(r.URL.Path, "/api/v1/files/")
	cid, op, _ := strings.Cut(rest, "/")
	content, ok := f.files[cid]
	if !ok {
		writeError(w, http.StatusNotFound, "not_found", "no file with CID "+cid)
		return
	}
	switch op {
	case "preview":
		writeJSON(w, map[string]any{"cid": cid, "size": len(content), "snippet": content, "mediaType": "text/plain"})
	case "content":
		if r.URL.Query().Get("download") == "true" {
			w.Header().Set("Content-Disposition", `attachment; filename="../notes.txt"`)
		}
		io.WriteString(w, content)
	default:
		http.NotFound(w, r)
	}
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, code, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(map[string]any{"error": map[string]string{"code": code, "message": msg}})
}

func newClient(t *testing.T, node *fakeNode, token string) *Client {
	t.Helper()
	if node.files == nil {
		node.files = map[string]string{}
	}
	srv := httptest.NewServer(node)
	t.Cleanup(srv.Close)
	c, err := New(srv.URL+"/", token)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func TestNewRejectsBadURL(t *testing.T) {
	for _, u := range []string{"", "127.0.0.1:7080", "ftp://node", "http://"} {
		if _, err := New(u, ""); err == nil {
			t.Errorf("New(%q) succeeded", u)
		}
	}
}

func TestStatus(t *testing.T) {
	c := newClient(t, &fakeNode{}, "")
	s, err := c.Status(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	if s.Network != "lab" || s.ConnectedPeers != 2 || s.Health != (Health{Embedder: "ok", IPFS: "unavailable"}) {
		t.Errorf("Status = %+v", s)
	}
}

func TestAddSearchPreviewGet(t *testing.T) {
	node := &fakeNode{}
	c := newClient(t, node, "")
	results, err := c.Add(t.Context(), []Upload{
		{Name: "notes.txt", Body: strings.NewReader("space shuttle missions")},
		{Name: "blob.bin", Body: strings.NewReader("\x00\x01")},
	})
	if err != nil {
		t.Fatal(err)
	}
	want := []AddResult{
		{Name: "notes.txt", CID: "bafy-notes.txt", Size: 22, Status: "indexed"},
		{Name: "blob.bin", Status: "failed", Error: "unsupported file type"},
	}
	if !reflect.DeepEqual(results, want) {
		t.Errorf("Add = %+v\nwant %+v", results, want)
	}

	threshold, limit := 0.5, 1
	r, err := c.Search(t.Context(), SearchRequest{Text: "space & shuttle", Threshold: &threshold, Limit: &limit})
	if err != nil {
		t.Fatal(err)
	}
	if r.Query != "space & shuttle" || r.Complete || len(r.Hits) != 1 || r.Hits[0].Name != "a.txt" || r.TookMs != 12.5 {
		t.Errorf("Search = %+v", r)
	}

	p, err := c.Preview(t.Context(), "bafy-notes.txt")
	if err != nil || p.Snippet != "space shuttle missions" || p.Size != 22 {
		t.Errorf("Preview = %+v, %v", p, err)
	}

	content, err := c.Get(t.Context(), "bafy-notes.txt")
	if err != nil {
		t.Fatal(err)
	}
	data, _ := io.ReadAll(content.Body)
	content.Body.Close()
	if string(data) != "space shuttle missions" || content.Name != "notes.txt" {
		t.Errorf("Get = %q named %q; want the content named notes.txt (no path)", data, content.Name)
	}
}

func TestAPIErrors(t *testing.T) {
	c := newClient(t, &fakeNode{maxBytes: 100}, "")
	_, err := c.Preview(t.Context(), "bafy-missing")
	var apiErr *Error
	if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusNotFound || apiErr.Code != "not_found" {
		t.Errorf("Preview of an unknown CID = %v, want a 404 Error", err)
	}
	if _, err := c.Get(t.Context(), "bafy-missing"); !errors.As(err, &apiErr) || apiErr.StatusCode != 404 {
		t.Errorf("Get of an unknown CID = %v, want a 404 Error", err)
	}
	_, err = c.Add(t.Context(), []Upload{{Name: "big.txt", Body: strings.NewReader(strings.Repeat("x", 1000))}})
	if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusRequestEntityTooLarge {
		t.Errorf("Add of a large file = %v, want a 413 Error", err)
	}
	_, err = c.Search(t.Context(), SearchRequest{})
	if !errors.As(err, &apiErr) || apiErr.Code != "invalid_argument" || !strings.Contains(err.Error(), "empty query") {
		t.Errorf("empty Search = %v, want invalid_argument", err)
	}
}

func TestStop(t *testing.T) {
	node := &fakeNode{}
	if err := newClient(t, node, "").Stop(t.Context()); err != nil || node.stops != 1 {
		t.Errorf("Stop = %v after %d stop requests, want success after one", err, node.stops)
	}
	node.refuseStop = true
	err := newClient(t, node, "").Stop(t.Context())
	var apiErr *Error
	if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusForbidden || !strings.Contains(err.Error(), "own machine") {
		t.Errorf("refused Stop = %v, want the node's 403 Error", err)
	}
}

func TestToken(t *testing.T) {
	node := &fakeNode{token: "secret"}
	_, err := newClient(t, node, "").Status(t.Context())
	var apiErr *Error
	if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusUnauthorized {
		t.Errorf("Status without token = %v, want 401", err)
	}
	if _, err := newClient(t, node, "wrong").Status(t.Context()); !errors.As(err, &apiErr) || apiErr.StatusCode != 401 {
		t.Errorf("Status with a wrong token = %v, want 401", err)
	}
	if _, err := newClient(t, node, "secret").Status(t.Context()); err != nil {
		t.Errorf("Status with the token = %v", err)
	}
	if node.lastAuth != "Bearer secret" {
		t.Errorf("Authorization = %q", node.lastAuth)
	}
}

func TestUnreachable(t *testing.T) {
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := lis.Addr().String()
	lis.Close()
	c, err := New("http://"+addr, "")
	if err != nil {
		t.Fatal(err)
	}
	_, err = c.Status(t.Context())
	var unreachable *UnreachableError
	if !errors.As(err, &unreachable) || unreachable.URL != "http://"+addr {
		t.Errorf("Status of a stopped node = %v, want an UnreachableError", err)
	}
}

func TestAttachmentName(t *testing.T) {
	cases := map[string]string{
		`attachment; filename="report.pdf"`:       "report.pdf",
		`attachment; filename="..\\..\\evil.exe"`: "evil.exe",
		`attachment; filename="/etc/passwd"`:      "passwd",
		`attachment; filename=".."`:               "",
		`attachment`:                              "",
		``:                                        "",
	}
	for header, want := range cases {
		if got := attachmentName(header); got != want {
			t.Errorf("attachmentName(%q) = %q, want %q", header, got, want)
		}
	}
}

func TestErrorCarriesOperation(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-FileNest-Op", "00000000000000d4")
		writeError(w, http.StatusServiceUnavailable, "unavailable", "the embedding service did not answer")
	}))
	t.Cleanup(srv.Close)
	c, err := New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	_, err = c.Search(t.Context(), SearchRequest{Text: "q"})
	var apiErr *Error
	if !errors.As(err, &apiErr) || apiErr.Op != "00000000000000d4" || apiErr.StatusCode != http.StatusServiceUnavailable {
		t.Errorf("Search = %#v, want a 503 Error with the operation ID", err)
	}
}
