package service

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"

	gocid "github.com/ipfs/go-cid"
	mh "github.com/multiformats/go-multihash"

	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
	"github.com/lakshyajain-0291/FileNest/node/internal/network"
	"github.com/lakshyajain-0291/FileNest/node/internal/overlay"
	"github.com/lakshyajain-0291/FileNest/node/internal/service/embedding"
	"github.com/lakshyajain-0291/FileNest/node/internal/service/storage"
)

const (
	testModel = "test/model"
	testDim   = 3
)

// fakeNode is an overlay node whose answers each test sets.
type fakeNode struct {
	mu        sync.Mutex
	duplicate bool
	dedupErr  error
	indexErr  error
	searchErr error
	matches   []overlay.Match
	indexed   map[string]hierarchy.Vector
	queries   []overlay.Query
	status    overlay.Status
}

func newFakeNode() *fakeNode {
	return &fakeNode{
		indexed: make(map[string]hierarchy.Vector),
		status: overlay.Status{
			PeerID:         "peer-self",
			ConnectedPeers: 2,
			Parameters: overlay.Parameters{
				Model: testModel, Dimension: testDim, Alpha: []float64{0.9, 0.5, 0.2}, Replication: 3,
			},
			RootVectors: 8, HostedNodes: 5, HostedEntries: 13,
		},
	}
}

func (n *fakeNode) Deduplicate(_ context.Context, _ string) (bool, error) {
	n.mu.Lock()
	defer n.mu.Unlock()
	return n.duplicate, n.dedupErr
}

func (n *fakeNode) Index(_ context.Context, cid string, e hierarchy.Vector) (hierarchy.Key, error) {
	n.mu.Lock()
	defer n.mu.Unlock()
	if n.indexErr != nil {
		return hierarchy.Key{}, n.indexErr
	}
	n.indexed[cid] = e
	return hierarchy.Key{}, nil
}

func (n *fakeNode) Search(_ context.Context, q overlay.Query) (overlay.SearchResult, error) {
	n.mu.Lock()
	defer n.mu.Unlock()
	n.queries = append(n.queries, q)
	return overlay.SearchResult{Matches: n.matches, Complete: true}, n.searchErr
}

func (n *fakeNode) Status() overlay.Status {
	n.mu.Lock()
	defer n.mu.Unlock()
	return n.status
}

// fakeStore is IPFS in memory, addressed by real CIDv1 raw CIDs.
type fakeStore struct {
	mu        sync.Mutex
	files     map[string][]byte
	adds      int
	addErr    error
	healthErr error
}

func cidOf(data []byte) string {
	h, err := mh.Sum(data, mh.SHA2_256, -1)
	if err != nil {
		panic(err)
	}
	return gocid.NewCidV1(gocid.Raw, h).String()
}

func (f *fakeStore) Add(_ context.Context, r io.Reader) (string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.adds++
	if f.addErr != nil {
		return "", f.addErr
	}
	data, err := io.ReadAll(r)
	if err != nil {
		return "", err
	}
	if f.files == nil {
		f.files = make(map[string][]byte)
	}
	cid := cidOf(data)
	f.files[cid] = data
	return cid, nil
}

func (f *fakeStore) get(cid string) ([]byte, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	data, ok := f.files[cid]
	if !ok {
		return nil, fmt.Errorf("%s %w", cid, storage.ErrNotFound)
	}
	return data, nil
}

func (f *fakeStore) Cat(_ context.Context, cid string, limit int64) (io.ReadCloser, error) {
	data, err := f.get(cid)
	if err != nil {
		return nil, err
	}
	if limit > 0 && int64(len(data)) > limit {
		data = data[:limit]
	}
	return io.NopCloser(bytes.NewReader(data)), nil
}

func (f *fakeStore) Size(_ context.Context, cid string) (int64, error) {
	data, err := f.get(cid)
	return int64(len(data)), err
}

func (f *fakeStore) Health(context.Context) error { return f.healthErr }

func (f *fakeStore) count() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.files)
}

// fakeEmbedder embeds every text as the same unit vector and records the
// texts by side.
type fakeEmbedder struct {
	mu        sync.Mutex
	info      embedding.ModelInfo
	infoErr   error
	embedErr  error
	infoCalls int
	documents []string
	queries   []string
}

func (f *fakeEmbedder) EmbedDocument(_ context.Context, text string) (hierarchy.Vector, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.documents = append(f.documents, text)
	return hierarchy.Vector{1, 0, 0}, f.embedErr
}

func (f *fakeEmbedder) EmbedQuery(_ context.Context, text string) (hierarchy.Vector, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.queries = append(f.queries, text)
	if f.embedErr != nil {
		return nil, f.embedErr
	}
	return hierarchy.Vector{0, 1, 0}, nil
}

func (f *fakeEmbedder) ModelInfo(context.Context) (embedding.ModelInfo, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.infoCalls++
	return f.info, f.infoErr
}

// env is a Service over fakes.
type env struct {
	svc   *Service
	node  *fakeNode
	store *fakeStore
	emb   *fakeEmbedder
}

func newEnv(t *testing.T, edit func(*Config)) *env {
	t.Helper()
	e := &env{
		node:  newFakeNode(),
		store: &fakeStore{},
		emb:   &fakeEmbedder{info: embedding.ModelInfo{Model: testModel, Dimension: testDim}},
	}
	cfg := Config{
		Node:             e.node,
		Peers:            func() []string { return []string{"peer-a", "peer-b"} },
		Addresses:        func() []string { return []string{"/ip4/10.0.0.1/tcp/4001/p2p/peer-self"} },
		LibraryPath:      filepath.Join(t.TempDir(), "library.json"),
		NetworkName:      "lab",
		DefaultThreshold: 0.4,
		Version:          "v-test",
		Logger:           slog.New(slog.DiscardHandler),
	}
	if edit != nil {
		edit(&cfg)
	}
	svc, err := newService(cfg, e.store, e.emb)
	if err != nil {
		t.Fatal(err)
	}
	e.svc = svc
	return e
}

func (e *env) add(t *testing.T, name, content string) AddResult {
	t.Helper()
	return e.svc.Add(context.Background(), name, strings.NewReader(content))
}

func TestAddIndexed(t *testing.T) {
	e := newEnv(t, nil)
	const content = "# Shuttle\nThe space shuttle launched."
	res := e.add(t, "notes.md", content)
	want := AddResult{Name: "notes.md", CID: cidOf([]byte(content)), Size: int64(len(content)), Status: Indexed}
	if res != want {
		t.Fatalf("Add = %+v, want %+v", res, want)
	}
	if !slices.Equal(e.emb.documents, []string{content}) || len(e.emb.queries) != 0 {
		t.Fatalf("embedded documents %q queries %q; want the text on the document side", e.emb.documents, e.emb.queries)
	}
	if !slices.Equal(e.node.indexed[res.CID], hierarchy.Vector{1, 0, 0}) {
		t.Fatalf("indexed %v", e.node.indexed)
	}
	lib, _ := e.svc.Library(context.Background())
	if len(lib) != 1 || lib[0].Name != "notes.md" || lib[0].CID != res.CID || lib[0].Status != Indexed || lib[0].Size != res.Size || lib[0].AddedAt.IsZero() {
		t.Fatalf("library = %+v", lib)
	}
}

func TestAddDuplicate(t *testing.T) {
	e := newEnv(t, nil)
	e.node.duplicate = true
	res := e.add(t, "copy.txt", "known content")
	if res.Status != Duplicate || res.CID == "" || res.Error != "" {
		t.Fatalf("Add = %+v, want duplicate", res)
	}
	if len(e.emb.documents) != 0 || len(e.node.indexed) != 0 {
		t.Fatal("a duplicate was embedded or indexed")
	}
	if lib, _ := e.svc.Library(context.Background()); len(lib) != 1 || lib[0].Status != Duplicate {
		t.Fatalf("library = %+v", lib)
	}
}

func TestAddFailures(t *testing.T) {
	tests := []struct {
		name     string
		file     string
		content  string
		setup    func(*env)
		maxSize  int64
		wantErr  string
		stored   bool // whether the content reached IPFS
		embedded bool
	}{
		{name: "unsupported", file: "paper.pdf", content: "%PDF-1.7", wantErr: ".pdf"},
		{name: "not text", file: "a.txt", content: "\xff\xfe", wantErr: "not UTF-8"},
		{name: "too large", file: "a.txt", content: "12345678901", maxSize: 10, wantErr: "larger than"},
		{
			name: "wrong model", file: "a.txt", content: "text",
			setup:   func(e *env) { e.emb.info = embedding.ModelInfo{Model: "other/model", Dimension: 768} },
			wantErr: "serves other/model (768 dimensions) but the network uses test/model (3 dimensions)",
		},
		{
			name: "embedder unavailable", file: "a.txt", content: "text",
			setup:   func(e *env) { e.emb.infoErr = errors.New("embedding service at x: connection refused") },
			wantErr: "connection refused",
		},
		{
			name: "store failure", file: "a.txt", content: "text",
			setup:   func(e *env) { e.store.addErr = errors.New("IPFS API at x: connection refused") },
			wantErr: "storing the file in IPFS: IPFS API at x: connection refused",
		},
		{
			name: "dedup failure", file: "a.txt", content: "text", stored: true,
			setup:   func(e *env) { e.node.dedupErr = errors.New("no peers") },
			wantErr: "checking the network for this content: no peers",
		},
		{
			name: "embedding failure", file: "a.txt", content: "text", stored: true, embedded: true,
			setup:   func(e *env) { e.emb.embedErr = errors.New("out of memory") },
			wantErr: "embedding the text: out of memory",
		},
		{
			name: "index failure", file: "a.txt", content: "text", stored: true, embedded: true,
			setup:   func(e *env) { e.node.indexErr = errors.New("leaf did not confirm") },
			wantErr: "indexing in the network: leaf did not confirm",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			e := newEnv(t, func(c *Config) { c.MaxFileSize = tt.maxSize })
			if tt.setup != nil {
				tt.setup(e)
			}
			res := e.add(t, tt.file, tt.content)
			if res.Status != Failed || !strings.Contains(res.Error, tt.wantErr) || res.Name != tt.file {
				t.Fatalf("Add = %+v, want failed with %q", res, tt.wantErr)
			}
			if stored := e.store.count() > 0; stored != tt.stored || (res.CID != "") != tt.stored {
				t.Fatalf("stored = %v, CID %q; want stored %v", stored, res.CID, tt.stored)
			}
			if embedded := len(e.emb.documents) > 0; embedded != tt.embedded {
				t.Fatalf("embedded = %v, want %v", embedded, tt.embedded)
			}
			if lib, _ := e.svc.Library(context.Background()); len(lib) != 0 {
				t.Fatalf("a failed file entered the library: %+v", lib)
			}
		})
	}
}

func TestAddDefaultMaxFileSize(t *testing.T) {
	e := newEnv(t, nil)
	res := e.svc.Add(context.Background(), "big.txt", io.LimitReader(endless{}, 64<<20+1))
	if res.Status != Failed || res.Error != "file is larger than 64 MiB" {
		t.Fatalf("Add = %+v", res)
	}
}

// endless is an endless stream of the letter a.
type endless struct{}

func (endless) Read(p []byte) (int, error) {
	for i := range p {
		p[i] = 'a'
	}
	return len(p), nil
}

func TestAddAgainUpdatesLibrary(t *testing.T) {
	e := newEnv(t, nil)
	first := e.add(t, "a.txt", "same content")
	e.node.duplicate = true
	second := e.add(t, "renamed.txt", "same content")
	lib, _ := e.svc.Library(context.Background())
	if first.CID != second.CID || len(lib) != 1 || lib[0].Name != "renamed.txt" || lib[0].Status != Duplicate {
		t.Fatalf("library = %+v", lib)
	}
}

func TestModelCheckedOnceAndAfterFailures(t *testing.T) {
	e := newEnv(t, nil)
	e.add(t, "a.txt", "one")
	e.add(t, "b.txt", "two")
	if _, err := e.svc.Search(context.Background(), SearchRequest{Text: "q"}); err != nil {
		t.Fatal(err)
	}
	if e.emb.infoCalls != 1 {
		t.Fatalf("model checked %d times, want once", e.emb.infoCalls)
	}
	// The embedding service fails, then comes back serving another model.
	e.emb.embedErr = errors.New("connection reset")
	if _, err := e.svc.Search(context.Background(), SearchRequest{Text: "q"}); !errors.Is(err, ErrUnavailable) {
		t.Fatalf("Search error = %v, want ErrUnavailable", err)
	}
	e.emb.embedErr = nil
	e.emb.info.Dimension = 1024
	_, err := e.svc.Search(context.Background(), SearchRequest{Text: "q"})
	if !errors.Is(err, ErrUnavailable) || !strings.Contains(err.Error(), "1024 dimensions") {
		t.Fatalf("Search error = %v, want the wrong-model refusal", err)
	}
	if res := e.add(t, "c.txt", "three"); res.Status != Failed || !strings.Contains(res.Error, "1024 dimensions") {
		t.Fatalf("Add = %+v, want the wrong-model refusal", res)
	}
}

func TestSearch(t *testing.T) {
	e := newEnv(t, nil)
	added := e.add(t, "shuttle.txt", "space shuttle")
	other := cidOf([]byte("someone else's file"))
	e.node.matches = []overlay.Match{
		{CID: added.CID, Similarity: 0.9, Origins: []network.PeerID{"peer-self"}},
		{CID: other, Similarity: 0.7, Origins: []network.PeerID{"peer-a", "peer-b"}},
	}
	res, err := e.svc.Search(context.Background(), SearchRequest{Text: "  shuttle launch ", Limit: 5})
	if err != nil {
		t.Fatal(err)
	}
	want := []Hit{
		{CID: added.CID, Similarity: 0.9, Origins: []string{"peer-self"}, Name: "shuttle.txt"},
		{CID: other, Similarity: 0.7, Origins: []string{"peer-a", "peer-b"}},
	}
	if !slices.EqualFunc(res.Hits, want, func(a, b Hit) bool {
		return a.CID == b.CID && a.Similarity == b.Similarity && a.Name == b.Name && slices.Equal(a.Origins, b.Origins)
	}) {
		t.Fatalf("hits = %+v, want %+v", res.Hits, want)
	}
	if res.Query != "shuttle launch" || res.Threshold != 0.4 || !res.Complete || res.Took < 0 {
		t.Fatalf("result = %+v", res)
	}
	if !slices.Equal(e.emb.queries, []string{"shuttle launch"}) {
		t.Fatalf("queries embedded: %q, want the query on the query side", e.emb.queries)
	}
	q := e.node.queries[0]
	if *q.Threshold != 0.4 || q.Limit != 5 || !slices.Equal(q.Embedding, hierarchy.Vector{0, 1, 0}) {
		t.Fatalf("overlay query = %+v (threshold %v)", q, *q.Threshold)
	}

	threshold := -0.25
	if res, err := e.svc.Search(context.Background(), SearchRequest{Text: "x", Threshold: &threshold}); err != nil || res.Threshold != -0.25 || *e.node.queries[1].Threshold != -0.25 {
		t.Fatalf("explicit threshold: %+v, %v", res, err)
	}
}

func TestSearchNoMatchesIsEmptyList(t *testing.T) {
	e := newEnv(t, nil)
	res, err := e.svc.Search(context.Background(), SearchRequest{Text: "x"})
	if err != nil || res.Hits == nil || len(res.Hits) != 0 {
		t.Fatalf("Search = %+v, %v; want an empty, non-nil list", res, err)
	}
}

func TestSearchErrors(t *testing.T) {
	ptr := func(f float64) *float64 { return &f }
	tests := []struct {
		name  string
		req   SearchRequest
		setup func(*env)
		want  error
	}{
		{"empty", SearchRequest{Text: " \t"}, nil, ErrInvalid},
		{"threshold above 1", SearchRequest{Text: "x", Threshold: ptr(1.5)}, nil, ErrInvalid},
		{"threshold below -1", SearchRequest{Text: "x", Threshold: ptr(-1.01)}, nil, ErrInvalid},
		{"threshold NaN", SearchRequest{Text: "x", Threshold: ptr(math.NaN())}, nil, ErrInvalid},
		{"negative limit", SearchRequest{Text: "x", Limit: -1}, nil, ErrInvalid},
		{"wrong model", SearchRequest{Text: "x"}, func(e *env) { e.emb.info.Model = "other" }, ErrUnavailable},
		{"embedder down", SearchRequest{Text: "x"}, func(e *env) { e.emb.infoErr = errors.New("refused") }, ErrUnavailable},
		{"network failure", SearchRequest{Text: "x"}, func(e *env) { e.node.searchErr = errors.New("not running") }, ErrUnavailable},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			e := newEnv(t, nil)
			if tt.setup != nil {
				tt.setup(e)
			}
			if _, err := e.svc.Search(context.Background(), tt.req); !errors.Is(err, tt.want) {
				t.Fatalf("Search error = %v, want %v", err, tt.want)
			}
		})
	}
}

func TestPreview(t *testing.T) {
	e := newEnv(t, nil)
	added := e.add(t, "notes.md", "# Title\n\n"+strings.Repeat("word ", 200))
	p, err := e.svc.Preview(context.Background(), added.CID)
	if err != nil {
		t.Fatal(err)
	}
	if p.CID != added.CID || p.Name != "notes.md" || p.Size != added.Size || p.MediaType != "text/markdown; charset=utf-8" {
		t.Fatalf("Preview = %+v", p)
	}
	if !strings.HasPrefix(p.Snippet, "# Title word word") || len(p.Snippet) > 400 {
		t.Fatalf("snippet = %q", p.Snippet)
	}

	// Content this node did not add: no name, type sniffed.
	text, _ := e.store.Add(context.Background(), strings.NewReader("Someone else's\nplain text"))
	if p, err := e.svc.Preview(context.Background(), text); err != nil || p.Name != "" ||
		p.MediaType != "text/plain; charset=utf-8" || p.Snippet != "Someone else's plain text" {
		t.Fatalf("Preview of unnamed text = %+v, %v", p, err)
	}
	binary, _ := e.store.Add(context.Background(), bytes.NewReader([]byte{0, 1, 2, 0xff}))
	if p, err := e.svc.Preview(context.Background(), binary); err != nil || p.Snippet != "" || p.MediaType != "application/octet-stream" || p.Size != 4 {
		t.Fatalf("Preview of binary = %+v, %v", p, err)
	}
}

func TestPreviewReadsAPrefix(t *testing.T) {
	e := newEnv(t, func(c *Config) { c.MaxFileSize = 1 << 20 })
	// The 64 KiB cut falls inside a two-byte character.
	content := strings.Repeat("a", previewBytes-1) + "é tail"
	added := e.add(t, "long.txt", content)
	p, err := e.svc.Preview(context.Background(), added.CID)
	if err != nil || p.Size != int64(len(content)) || len([]rune(p.Snippet)) != 400 {
		t.Fatalf("Preview = size %d snippet %d characters, %v", p.Size, len([]rune(p.Snippet)), err)
	}
}

func TestPreviewAndOpenErrors(t *testing.T) {
	e := newEnv(t, nil)
	missing := cidOf([]byte("nobody has this"))
	for _, tt := range []struct {
		cid  string
		want error
	}{{"not-a-cid", ErrInvalid}, {"", ErrInvalid}, {missing, ErrNotFound}} {
		if _, err := e.svc.Preview(context.Background(), tt.cid); !errors.Is(err, tt.want) {
			t.Errorf("Preview(%q) error = %v, want %v", tt.cid, err, tt.want)
		}
		if _, err := e.svc.Open(context.Background(), tt.cid); !errors.Is(err, tt.want) {
			t.Errorf("Open(%q) error = %v, want %v", tt.cid, err, tt.want)
		}
	}
}

func TestOpen(t *testing.T) {
	e := newEnv(t, nil)
	content := "<!DOCTYPE html><title>Page</title><p>" + strings.Repeat("x", 2000)
	added := e.add(t, "page.html", content)
	c, err := e.svc.Open(context.Background(), added.CID)
	if err != nil {
		t.Fatal(err)
	}
	data, err := io.ReadAll(c.Body)
	c.Body.Close()
	if err != nil || string(data) != content {
		t.Fatalf("read %d bytes, %v; want the whole file", len(data), err)
	}
	if c.Name != "page.html" || c.Size != int64(len(content)) || c.MediaType != "text/html; charset=utf-8" {
		t.Fatalf("Content = %+v", c)
	}

	unnamed, _ := e.store.Add(context.Background(), strings.NewReader("%PDF-1.7 ..."))
	c, err = e.svc.Open(context.Background(), unnamed)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Body.Close()
	if c.Name != "" || c.MediaType != "application/pdf" {
		t.Fatalf("Content = %+v, want the sniffed type", c)
	}
}

func TestStatus(t *testing.T) {
	e := newEnv(t, nil)
	e.add(t, "a.txt", "one")
	st, err := e.svc.Status(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	want := Status{
		Version: "v-test", PeerID: "peer-self", Network: "lab",
		ConnectedPeers: 2, Model: testModel, Dimension: testDim, MaxDepth: 3, Replication: 3,
		DefaultThreshold: 0.4, RootVectors: 8, HostedNodes: 5, HostedEntries: 13, LibraryFiles: 1,
		Embedder: Healthy, IPFS: Healthy,
	}
	got := st
	got.Addresses, got.Peers = nil, nil // checked below
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("Status = %+v, want %+v", got, want)
	}
	if !slices.Equal(st.Peers, []string{"peer-a", "peer-b"}) || len(st.Addresses) != 1 {
		t.Fatalf("peers %v addresses %v", st.Peers, st.Addresses)
	}
}

func TestStatusHealth(t *testing.T) {
	tests := []struct {
		name         string
		setup        func(*env)
		embedder, ip Health
	}{
		{"wrong model", func(e *env) { e.emb.info.Dimension = 384 }, WrongModel, Healthy},
		{"embedder down", func(e *env) { e.emb.infoErr = errors.New("refused") }, Unavailable, Healthy},
		{"IPFS down", func(e *env) { e.store.healthErr = errors.New("refused") }, Healthy, Unavailable},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			e := newEnv(t, nil)
			tt.setup(e)
			st, err := e.svc.Status(context.Background())
			if err != nil || st.Embedder != tt.embedder || st.IPFS != tt.ip {
				t.Fatalf("health embedder %q IPFS %q, %v; want %q %q", st.Embedder, st.IPFS, err, tt.embedder, tt.ip)
			}
		})
	}
}

func TestNewWithUnreachableDependencies(t *testing.T) {
	ipfs := httptest.NewServer(http.NotFoundHandler())
	ipfs.Close()
	svc, err := New(context.Background(), Config{
		Node:             newFakeNode(),
		IPFSAPI:          ipfs.URL,
		Embedder:         "127.0.0.1:1",
		LibraryPath:      filepath.Join(t.TempDir(), "library.json"),
		DefaultThreshold: 0.4,
		Logger:           slog.New(slog.DiscardHandler),
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer svc.Close()
	st, err := svc.Status(context.Background())
	if err != nil || st.Embedder != Unavailable || st.IPFS != Unavailable {
		t.Fatalf("Status health embedder %q IPFS %q, %v; want both unavailable", st.Embedder, st.IPFS, err)
	}
	if res := svc.Add(context.Background(), "a.txt", strings.NewReader("text")); res.Status != Failed || !strings.Contains(res.Error, "127.0.0.1:1") {
		t.Fatalf("Add = %+v, want a failure naming the embedding service", res)
	}
	if _, err := svc.Search(context.Background(), SearchRequest{Text: "x"}); !errors.Is(err, ErrUnavailable) {
		t.Fatalf("Search error = %v, want ErrUnavailable", err)
	}
}

func TestNewRejectsBadConfig(t *testing.T) {
	good := Config{Node: newFakeNode(), IPFSAPI: "http://127.0.0.1:5001", Embedder: "127.0.0.1:50051", LibraryPath: filepath.Join(t.TempDir(), "l.json")}
	for name, edit := range map[string]func(*Config){
		"no node":           func(c *Config) { c.Node = nil },
		"no IPFS":           func(c *Config) { c.IPFSAPI = "" },
		"no embedder":       func(c *Config) { c.Embedder = "" },
		"no library":        func(c *Config) { c.LibraryPath = "" },
		"threshold":         func(c *Config) { c.DefaultThreshold = 2 },
		"negative max size": func(c *Config) { c.MaxFileSize = -1 },
	} {
		cfg := good
		edit(&cfg)
		if svc, err := New(context.Background(), cfg); err == nil {
			svc.Close()
			t.Errorf("%s: New accepted the config", name)
		}
	}
}

// TestAddAnchorsNewContentOnly checks that the anchor hook is called once
// for newly indexed content and not for duplicates or failures, which are
// either already held elsewhere or not stored at all.
func TestAddAnchorsNewContentOnly(t *testing.T) {
	var anchored []string
	e := newEnv(t, func(c *Config) {
		c.Anchor = func(_ context.Context, cid string) { anchored = append(anchored, cid) }
	})
	first := e.add(t, "a.txt", "the space shuttle launched")
	if first.Status != Indexed {
		t.Fatalf("first add %+v, want indexed", first)
	}
	e.node.duplicate = true // the fake's Deduplicate answers by flag
	if again := e.add(t, "b.txt", "the space shuttle launched"); again.Status != Duplicate {
		t.Fatalf("second add %+v, want duplicate", again)
	}
	if bad := e.add(t, "c.pdf", "%PDF"); bad.Status != Failed {
		t.Fatalf("unsupported add %+v, want failed", bad)
	}
	if len(anchored) != 1 || anchored[0] != first.CID {
		t.Fatalf("anchored %v, want [%s]", anchored, first.CID)
	}
}
