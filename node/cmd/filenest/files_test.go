package main

import (
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
)

// apiNode emulates a node's HTTP API (api/openapi/filenest-v1.yaml) for the
// client commands.
type apiNode struct {
	token    string // required bearer token; empty for none
	maxFiles int    // add requests with more files get 413; 0 for no limit

	mu       sync.Mutex
	requests []int // files per add request
}

func (n *apiNode) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if n.token != "" && r.Header.Get("Authorization") != "Bearer "+n.token {
		apiError(w, 401, "unauthenticated", "token required")
		return
	}
	switch {
	case r.URL.Path == "/api/v1/status":
		apiJSON(w, map[string]any{"version": "1.0", "peerId": "12D3KooWA", "network": "lab", "connectedPeers": 3,
			"model": "m", "dimension": 2, "defaultThreshold": 0.4, "libraryFiles": 7,
			"addresses": []string{"/ip4/10.0.0.1/tcp/4001/p2p/12D3KooWA"},
			"health":    map[string]string{"embedder": "wrong-model", "ipfs": "ok"}})
	case r.URL.Path == "/api/v1/files" && r.Method == http.MethodPost:
		n.add(w, r)
	case r.URL.Path == "/api/v1/search":
		hits := []map[string]any{
			{"cid": "bafy1", "similarity": 0.91, "origins": []string{"A"}, "name": "shuttle.txt"},
			{"cid": "bafy2", "similarity": 0.55, "origins": []string{"B"}},
		}
		apiJSON(w, map[string]any{"query": r.URL.Query().Get("q"), "threshold": 0.4,
			"complete": r.URL.Query().Get("limit") != "1", "hits": hits, "tookMs": 8})
	case r.URL.Path == "/api/v1/files/bafy1/preview":
		apiJSON(w, map[string]any{"cid": "bafy1", "size": 10, "snippet": "The space\n\nshuttle   flew."})
	case r.URL.Path == "/api/v1/files/bafy2/preview":
		apiError(w, 503, "unavailable", "IPFS timeout")
	case r.URL.Path == "/api/v1/files/bafy1/content":
		w.Header().Set("Content-Disposition", `attachment; filename="shuttle.txt"`)
		io.WriteString(w, "The space shuttle flew.")
	default:
		apiError(w, 404, "not_found", "no such file")
	}
}

func (n *apiNode) add(w http.ResponseWriter, r *http.Request) {
	mr, err := r.MultipartReader()
	if err != nil {
		apiError(w, 400, "invalid_argument", err.Error())
		return
	}
	var results []map[string]any
	for {
		part, err := mr.NextPart()
		if err != nil {
			break
		}
		data, _ := io.ReadAll(part)
		name := part.FileName()
		switch {
		case strings.HasSuffix(name, ".bin"):
			results = append(results, map[string]any{"name": name, "status": "failed", "error": "unsupported file type"})
		case string(data) == "dup":
			results = append(results, map[string]any{"name": name, "cid": "bafy-dup", "status": "duplicate"})
		default:
			results = append(results, map[string]any{"name": name, "cid": "bafy-" + name, "status": "indexed",
				"size": len(data)})
		}
	}
	n.mu.Lock()
	n.requests = append(n.requests, len(results))
	n.mu.Unlock()
	if n.maxFiles > 0 && len(results) > n.maxFiles {
		apiError(w, 413, "too_large", "request too large")
		return
	}
	apiJSON(w, map[string]any{"files": results})
}

func apiJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(v)
}

func apiError(w http.ResponseWriter, status int, code, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(map[string]any{"error": map[string]string{"code": code, "message": msg}})
}

// withNode starts node and points the environment's FILENEST_NODE at it.
func withNode(t *testing.T, te *testEnv, node *apiNode) string {
	srv := httptest.NewServer(node)
	t.Cleanup(srv.Close)
	te.vars[nodeEnv] = srv.URL
	return srv.URL
}

func writeTree(t *testing.T, files map[string]string) string {
	t.Helper()
	root := t.TempDir()
	for name, content := range files {
		path := filepath.Join(root, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return root
}

func TestAdd(t *testing.T) {
	te := newTestEnv(t)
	node := &apiNode{}
	withNode(t, te, node)
	root := writeTree(t, map[string]string{
		"notes/a.txt":         "alpha",
		"notes/sub/b.txt":     "dup",
		"notes/c.bin":         "\x00",
		"notes/.secret.txt":   "hidden",
		"notes/.git/config":   "hidden dir",
		"single.txt":          "one",
		"notes/sub/.DS_Store": "x",
	})
	code := te.run(t.Context(), "add", filepath.Join(root, "notes"), filepath.Join(root, "single.txt"))
	if code != 1 {
		t.Errorf("exit %d, want 1 (one file failed)", code)
	}
	out := te.out.String()
	for _, want := range []string{
		"indexed    " + filepath.Join(root, "notes", "a.txt") + "  bafy-a.txt",
		"duplicate  " + filepath.Join(root, "notes", "sub", "b.txt"),
		"failed     " + filepath.Join(root, "notes", "c.bin") + "  (unsupported file type)",
		"indexed    " + filepath.Join(root, "single.txt"),
		"2 indexed, 1 already in the network, 1 failed; 3 hidden files skipped.",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("output lacks %q:\n%s", want, out)
		}
	}
	if strings.Contains(out, "secret") || strings.Contains(out, ".git") {
		t.Errorf("hidden files were added:\n%s", out)
	}
	if !strings.Contains(te.err.String(), "1 of 4 files could not be added") {
		t.Errorf("stderr %q", te.err)
	}
}

func TestAddRetriesTooLargeBatchOneByOne(t *testing.T) {
	te := newTestEnv(t)
	node := &apiNode{maxFiles: 1}
	withNode(t, te, node)
	root := writeTree(t, map[string]string{"a.txt": "a", "b.txt": "b", "c.txt": "c"})
	out := te.mustRun(t, "add", root)
	if !strings.Contains(out, "3 indexed") {
		t.Errorf("output:\n%s", out)
	}
	if want := []int{3, 1, 1, 1}; !slices.Equal(node.requests, want) {
		t.Errorf("files per request %v, want %v", node.requests, want)
	}
}

func TestAddMissingPath(t *testing.T) {
	te := newTestEnv(t)
	withNode(t, te, &apiNode{})
	if code := te.run(t.Context(), "add", filepath.Join(t.TempDir(), "absent")); code != 1 ||
		!strings.Contains(te.err.String(), "absent") {
		t.Errorf("exit %d, stderr %s", code, te.err)
	}
}

func TestBatchSize(t *testing.T) {
	small := make([]localFile, 40)
	if n := batchSize(small); n != batchFiles {
		t.Errorf("batch of 40 small files = %d, want %d", n, batchFiles)
	}
	big := []localFile{{"a", batchBytes + 1}, {"b", 1}}
	if n := batchSize(big); n != 1 {
		t.Errorf("batch starting with a big file = %d, want 1", n)
	}
	mixed := []localFile{{"a", batchBytes / 2}, {"b", batchBytes / 2}, {"c", 1}}
	if n := batchSize(mixed); n != 2 {
		t.Errorf("mixed batch = %d, want 2", n)
	}
}

func TestSearch(t *testing.T) {
	te := newTestEnv(t)
	withNode(t, te, &apiNode{})
	out := te.mustRun(t, "search", "space", "shuttle", "--limit", "1")
	for _, want := range []string{
		`2 results for "space shuttle"`,
		"  1. 0.910  shuttle.txt\n          bafy1\n          The space shuttle flew.\n",
		"  2. 0.550  bafy2\n",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("output lacks %q:\n%s", want, out)
		}
	}
	if !strings.Contains(te.err.String(), "did not answer") {
		t.Errorf("no warning for an incomplete search: %q", te.err)
	}
}

func TestGet(t *testing.T) {
	te := newTestEnv(t)
	withNode(t, te, &apiNode{})
	dir := t.TempDir()
	t.Chdir(dir)
	te.mustRun(t, "get", "bafy1")
	if data, err := os.ReadFile(filepath.Join(dir, "shuttle.txt")); err != nil || string(data) != "The space shuttle flew." {
		t.Errorf("saved %q, %v", data, err)
	}
	if code := te.run(t.Context(), "get", "bafy1"); code != 1 || !strings.Contains(te.err.String(), "already exists") {
		t.Errorf("second get: exit %d, stderr %s", code, te.err)
	}
	te.mustRun(t, "get", "bafy1", "--out", "copy.txt")
	if out := te.mustRun(t, "get", "bafy1", "--out", "-"); out != "The space shuttle flew." {
		t.Errorf("get --out - = %q", out)
	}
	if code := te.run(t.Context(), "get", "bafy-missing"); code != 1 || !strings.Contains(te.err.String(), "no such file") {
		t.Errorf("get of an unknown CID: exit %d, stderr %s", code, te.err)
	}
}

func TestStatus(t *testing.T) {
	te := newTestEnv(t)
	url := withNode(t, te, &apiNode{})
	out := te.mustRun(t, "status")
	for _, want := range []string{"Node          " + url, "Peers         3 connected", "wrong-model: ",
		"IPFS          ok\n", "Library       7 files", "/ip4/10.0.0.1/tcp/4001/p2p/12D3KooWA"} {
		if !strings.Contains(out, want) {
			t.Errorf("output lacks %q:\n%s", want, out)
		}
	}
}

func TestTokenErrors(t *testing.T) {
	te := newTestEnv(t)
	url := withNode(t, te, &apiNode{token: "secret"})
	if code := te.run(t.Context(), "status"); code != 1 ||
		!strings.Contains(te.err.String(), "the node at "+url+" needs an access token") {
		t.Errorf("without token: exit %d, stderr %s", code, te.err)
	}
	te.err = &syncBuffer{}
	te.stderr = te.err
	if code := te.run(t.Context(), "--token", "wrong", "status"); code != 1 ||
		!strings.Contains(te.err.String(), "rejected the access token") {
		t.Errorf("wrong token: exit %d, stderr %s", code, te.err)
	}
	te.vars[tokenEnv] = "secret"
	te.mustRun(t, "status")
}

func TestNodeNotRunning(t *testing.T) {
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	url := "http://" + lis.Addr().String()
	lis.Close()

	te := newTestEnv(t)
	if code := te.run(t.Context(), "--node", url, "status"); code != 1 ||
		!strings.Contains(te.err.String(), "the node at "+url+" is not running: start it with `filenest start`") {
		t.Errorf("exit %d, stderr %s", code, te.err)
	}

	// Without --node, the joined node's configured port is used.
	te = newTestEnv(t)
	te.mustRun(t, "join", createNetwork(t, te))
	cfg, err := te.home.LoadConfig()
	if err != nil {
		t.Fatal(err)
	}
	cfg.Node.UIPort = lis.Addr().(*net.TCPAddr).Port
	if err := te.home.SaveConfig(cfg); err != nil {
		t.Fatal(err)
	}
	if code := te.run(t.Context(), "search", "x"); code != 1 || !strings.Contains(te.err.String(), url+" is not running") {
		t.Errorf("exit %d, stderr %s", code, te.err)
	}
}

func TestOneLine(t *testing.T) {
	if got := oneLine("a\n\n b\tc ", 10); got != "a b c" {
		t.Errorf("oneLine = %q", got)
	}
	if got := oneLine("abcdefghij", 5); got != "abcd…" {
		t.Errorf("oneLine = %q", got)
	}
}

func TestHumanBytes(t *testing.T) {
	for n, want := range map[int64]string{0: "0 bytes", 1023: "1023 bytes", 1536: "1.5 KB", 5 << 20: "5.0 MB"} {
		if got := humanBytes(n); got != want {
			t.Errorf("humanBytes(%d) = %q, want %q", n, got, want)
		}
	}
}

func TestServerErrorNamesOperation(t *testing.T) {
	te := newTestEnv(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-FileNest-Op", "00000000000000e5")
		apiError(w, http.StatusServiceUnavailable, "unavailable", "searching the network: no peers")
	}))
	t.Cleanup(srv.Close)
	te.vars[nodeEnv] = srv.URL
	if code := te.run(t.Context(), "search", "x"); code != 1 ||
		!strings.Contains(te.err.String(), "no peers") || !strings.Contains(te.err.String(), "operation 00000000000000e5") {
		t.Errorf("exit %d, stderr %s", code, te.err)
	}
}
