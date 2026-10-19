// Package service is FileNest's application service: what a person does with
// FileNest, independent of how they ask (web UI, CLI, thin client).
//
// Adding a file runs the whole pipeline of the paper's indexing procedure
// (Section 4.5) with pre-indexing deduplication (Section 5.2): extract its
// text, store its bytes in IPFS to obtain its CID, register this peer as an
// origin if the CID is already indexed, otherwise embed the text and index
// (CID, embedding) in the overlay. Searching embeds the query on the query
// side of the model and resolves it in the overlay (Section 4.7).
//
// The exported surface in this file is the contract between the service
// (workstream U1), the HTTP API (U2) and the composition in cmd/filenest
// (U3); see docs/APP_PLAN.md.
package service

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"

	gocid "github.com/ipfs/go-cid"

	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
	"github.com/lakshyajain-0291/FileNest/node/internal/oplog"
	"github.com/lakshyajain-0291/FileNest/node/internal/overlay"
	"github.com/lakshyajain-0291/FileNest/node/internal/service/embedding"
	"github.com/lakshyajain-0291/FileNest/node/internal/service/extract"
	"github.com/lakshyajain-0291/FileNest/node/internal/service/storage"
)

// Errors returned by API methods; HTTP and CLI map them to statuses.
var (
	// ErrInvalid reports malformed input (empty query, threshold outside
	// [-1, 1], malformed CID).
	ErrInvalid = errors.New("service: invalid argument")
	// ErrNotFound reports a CID whose content cannot be found.
	ErrNotFound = errors.New("service: not found")
	// ErrUnsupported reports a file type the service cannot extract text from.
	ErrUnsupported = errors.New("service: unsupported file type")
	// ErrUnavailable reports that IPFS, the embedding service or the
	// network did not answer.
	ErrUnavailable = errors.New("service: dependency unavailable")
)

// AddStatus is the outcome of adding one file.
type AddStatus string

const (
	// Indexed: new content, embedded and indexed.
	Indexed AddStatus = "indexed"
	// Duplicate: already indexed in the network; this peer became an origin.
	Duplicate AddStatus = "duplicate"
	// Failed: see AddResult.Error.
	Failed AddStatus = "failed"
)

// AddResult reports one Add.
type AddResult struct {
	Name   string
	CID    string // empty if the file failed before it was stored
	Size   int64
	Status AddStatus
	Error  string // for Failed: what went wrong, for the person
}

// LibraryEntry is a file added through this node.
type LibraryEntry struct {
	Name    string
	CID     string
	Size    int64
	Status  AddStatus
	AddedAt time.Time
}

// SearchRequest is a semantic query.
type SearchRequest struct {
	Text string
	// Threshold is the cosine similarity threshold; nil means
	// Config.DefaultThreshold.
	Threshold *float64
	// Limit caps the hits; 0 means all.
	Limit int
}

// Hit is one search result.
type Hit struct {
	CID        string
	Similarity float64
	Origins    []string // peer IDs
	Name       string   // known only for files in this node's library
}

// SearchResult answers a SearchRequest.
type SearchResult struct {
	Query     string
	Threshold float64
	// Complete is false when part of the network did not answer.
	Complete bool
	Hits     []Hit
	Took     time.Duration
}

// Preview describes a file without its full content.
type Preview struct {
	CID       string
	Name      string // empty unless in this node's library
	Size      int64
	MediaType string
	Snippet   string // first ~400 characters of the extracted text
}

// Content is a file's bytes with what is known about it; the caller closes
// Body.
type Content struct {
	Body      io.ReadCloser
	Name      string
	Size      int64
	MediaType string
}

// Health of a dependency, as reported by Status.
type Health string

const (
	Healthy     Health = "ok"
	Unavailable Health = "unavailable"
	WrongModel  Health = "wrong-model" // embedder serves another model than the network's
)

// Status describes the node, the network and the dependencies.
type Status struct {
	Version          string
	PeerID           string
	Network          string
	Addresses        []string
	ConnectedPeers   int
	Peers            []string
	Model            string
	Dimension        int
	MaxDepth         int
	Replication      int
	DefaultThreshold float64
	RootVectors      int
	HostedNodes      int
	HostedEntries    int
	LibraryFiles     int
	Embedder         Health
	IPFS             Health
}

// API is what the HTTP API and the composition use; *Service implements it.
type API interface {
	// Add indexes one file named name (the name decides the extractor and
	// is kept in the library). Per-file failures are reported in the
	// result, not as an error.
	Add(ctx context.Context, name string, content io.Reader) AddResult
	// Library lists files added through this node, newest first.
	Library(ctx context.Context) ([]LibraryEntry, error)
	// Search resolves a query over the whole network, ranked by similarity.
	Search(ctx context.Context, req SearchRequest) (SearchResult, error)
	// Preview returns a file's description and text snippet.
	Preview(ctx context.Context, cid string) (Preview, error)
	// Open streams a file's bytes from IPFS.
	Open(ctx context.Context, cid string) (Content, error)
	// Status reports node, network and dependency health.
	Status(ctx context.Context) (Status, error)
}

// Node is the part of the overlay engine the service uses; *overlay.Node
// implements it.
type Node interface {
	Deduplicate(ctx context.Context, cid string) (bool, error)
	Index(ctx context.Context, cid string, embedding hierarchy.Vector) (hierarchy.Key, error)
	Search(ctx context.Context, q overlay.Query) (overlay.SearchResult, error)
	Status() overlay.Status
}

// Config wires a Service.
type Config struct {
	Node Node
	// Peers and Addresses report the p2p host's connected peers and its own
	// multiaddrs (network.Network.Peers, p2p.Host.Addrs).
	Peers     func() []string
	Addresses func() []string
	// IPFSAPI is the Kubo RPC base URL, e.g. http://127.0.0.1:5001.
	IPFSAPI string
	// Embedder is the embedding service's gRPC address.
	Embedder string
	// LibraryPath is the JSON file recording this node's library.
	LibraryPath string
	// NetworkName and DefaultThreshold come from the network bundle.
	NetworkName      string
	DefaultThreshold float64
	// MaxFileSize bounds one added file in bytes; 0 means 64 MiB.
	MaxFileSize int64
	// Anchor, when set, is called with the CID of every newly indexed file
	// so that nodes reachable by everyone keep a copy (internal/anchor);
	// peers that cannot be dialled directly set it.
	Anchor  func(ctx context.Context, cid string)
	Version string
	Logger  *slog.Logger
	// Events receives one application event per Add, Search, Preview and
	// Open (docs/TRACING.md), logged with the operation's context so that
	// its handler can stamp the operation ID (internal/oplog); nil
	// discards them.
	Events *slog.Logger
}

// Timeouts and sizes of the service's operations.
const (
	// defaultMaxFileSize is Config.MaxFileSize when unset.
	defaultMaxFileSize = 64 << 20
	// lookupTimeout bounds IPFS's search for content before it delivers
	// the first byte; content not found by then is reported as not found
	// (IPFS would otherwise search for missing content forever).
	lookupTimeout = 20 * time.Second
	// addTimeout bounds storing, deduplicating, embedding and indexing one
	// file; reading it is bounded by the caller. Embedding a long text on
	// an embedding service without a GPU takes the longest.
	addTimeout = 2 * time.Minute
	// searchTimeout bounds a search whose caller set no deadline; the
	// matches received by then are returned with Complete false.
	searchTimeout = 10 * time.Second
	// previewTimeout bounds a Preview; previewBytes is how much of the
	// file it reads for the snippet.
	previewTimeout = 30 * time.Second
	previewBytes   = 64 << 10
	// sniffLen is how many bytes media type sniffing looks at.
	sniffLen = 512
	// probeTimeout bounds a dependency health check.
	probeTimeout = 3 * time.Second
)

// contentStore is the content-addressed store (*storage.Client). Cat and
// Size report content that cannot be found with errors wrapping
// storage.ErrNotFound.
type contentStore interface {
	Add(ctx context.Context, content io.Reader) (string, error)
	Cat(ctx context.Context, cid string, limit int64) (io.ReadCloser, error)
	Size(ctx context.Context, cid string) (int64, error)
	Health(ctx context.Context) error
}

// textEmbedder is the embedding service (*embedding.Client).
type textEmbedder interface {
	EmbedDocument(ctx context.Context, text string) (hierarchy.Vector, error)
	EmbedQuery(ctx context.Context, text string) (hierarchy.Vector, error)
	ModelInfo(ctx context.Context) (embedding.ModelInfo, error)
}

// Service implements API over an overlay node, IPFS and the embedding
// service. It is safe for concurrent use.
type Service struct {
	node        Node
	store       contentStore
	embedder    textEmbedder
	library     *library
	peers       func() []string
	addresses   func() []string
	network     string
	threshold   float64
	maxFileSize int64
	anchor      func(ctx context.Context, cid string)
	version     string
	log         *slog.Logger
	events      *slog.Logger
	close       func() error

	// modelVerified records that the embedding service was found to serve
	// the network's model, so Add and Search do not ask every time. A
	// failed embedding call clears it: the service may have been restarted
	// with another model.
	modelVerified atomic.Bool
}

var _ API = (*Service)(nil)

// New connects to the embedding service and IPFS described by cfg (it does
// not fail if they are unreachable yet: Status reports their health) and
// loads the library.
func New(ctx context.Context, cfg Config) (*Service, error) {
	if cfg.IPFSAPI == "" || cfg.Embedder == "" {
		return nil, errors.New("service: the IPFS API URL and the embedding service address are required")
	}
	emb, err := embedding.Dial(cfg.Embedder)
	if err != nil {
		return nil, fmt.Errorf("service: %w", err)
	}
	store := storage.New(cfg.IPFSAPI, lookupTimeout)
	s, err := newService(cfg, store, emb)
	if err != nil {
		emb.Close()
		return nil, err
	}
	s.close = func() error {
		store.Close()
		return emb.Close()
	}
	return s, nil
}

// newService is New with the store and the embedder supplied (tests supply
// fakes).
func newService(cfg Config, store contentStore, emb textEmbedder) (*Service, error) {
	switch {
	case cfg.Node == nil:
		return nil, errors.New("service: no overlay node")
	case cfg.LibraryPath == "":
		return nil, errors.New("service: no library path")
	case !(cfg.DefaultThreshold >= -1 && cfg.DefaultThreshold <= 1):
		return nil, fmt.Errorf("service: default threshold %v outside [-1, 1]", cfg.DefaultThreshold)
	case cfg.MaxFileSize < 0:
		return nil, fmt.Errorf("service: negative maximum file size %d", cfg.MaxFileSize)
	}
	lib, err := openLibrary(cfg.LibraryPath)
	if err != nil {
		return nil, fmt.Errorf("service: %w", err)
	}
	return &Service{
		node:        cfg.Node,
		store:       store,
		embedder:    emb,
		library:     lib,
		peers:       cfg.Peers,
		addresses:   cfg.Addresses,
		network:     cfg.NetworkName,
		threshold:   cfg.DefaultThreshold,
		maxFileSize: cmp.Or(cfg.MaxFileSize, defaultMaxFileSize),
		anchor:      cfg.Anchor,
		version:     cfg.Version,
		log:         cmp.Or(cfg.Logger, slog.Default()),
		events:      cmp.Or(cfg.Events, slog.New(slog.DiscardHandler)),
	}, nil
}

// Close releases the connections.
func (s *Service) Close() error {
	if s.close == nil {
		return nil
	}
	return s.close()
}

// Add implements API. The order makes each step happen only when needed:
// the text is extracted first, so an unsupported file is never uploaded;
// the content is then stored to obtain its CID; deduplication by CID comes
// before embedding, so content already in the network costs neither an
// inference nor an index insertion. Only files that were indexed or found
// to be duplicates enter the library. Each Add emits an app.add event.
func (s *Service) Add(ctx context.Context, name string, content io.Reader) (res AddResult) {
	ctx, _ = oplog.Ensure(ctx)
	w := newStopwatch("read")
	defer func(opCtx context.Context) { s.logAdd(opCtx, res, w) }(ctx)

	res = AddResult{Name: name, Status: Failed}
	data, err := io.ReadAll(io.LimitReader(content, s.maxFileSize+1))
	if err != nil {
		return s.failed(res, fmt.Errorf("reading the file: %w", err))
	}
	if int64(len(data)) > s.maxFileSize {
		return s.failed(res, fmt.Errorf("file is larger than %s", mebibytes(s.maxFileSize)))
	}
	res.Size = int64(len(data))
	w.start("extract")
	text, err := extract.Text(name, data)
	if err != nil {
		return s.failed(res, err)
	}

	ctx, cancel := context.WithTimeout(ctx, addTimeout)
	defer cancel()
	w.start("model")
	if err := s.requireModel(ctx); err != nil {
		return s.failed(res, err)
	}
	w.start("store")
	cid, err := s.store.Add(ctx, bytes.NewReader(data))
	if err != nil {
		return s.failed(res, fmt.Errorf("storing the file in IPFS: %w", err))
	}
	res.CID = cid
	w.start("dedup")
	duplicate, err := s.node.Deduplicate(ctx, cid)
	if err != nil {
		return s.failed(res, fmt.Errorf("checking the network for this content: %w", err))
	}
	res.Status = Duplicate
	if !duplicate {
		w.start("embed")
		e, err := s.embedder.EmbedDocument(ctx, text)
		if err != nil {
			s.modelVerified.Store(false)
			return s.failed(res, fmt.Errorf("embedding the text: %w", err))
		}
		w.start("index")
		if _, err := s.node.Index(ctx, cid, e); err != nil {
			return s.failed(res, fmt.Errorf("indexing in the network: %w", err))
		}
		res.Status = Indexed
		if s.anchor != nil {
			w.start("anchor")
			s.anchor(ctx, cid)
		}
	}
	w.start("done")

	entry := LibraryEntry{Name: name, CID: cid, Size: res.Size, Status: res.Status, AddedAt: time.Now().UTC()}
	if err := s.library.put(entry); err != nil {
		// The file is in the network; only this node's record of it is
		// incomplete, which does not make the add fail.
		s.log.Error("recording an added file", "name", name, "cid", cid, "err", err)
	}
	return res
}

// failed completes a failed AddResult with err as the message for people.
func (s *Service) failed(res AddResult, err error) AddResult {
	s.log.Warn("adding a file failed", "name", res.Name, "cid", res.CID, "err", err)
	res.Status = Failed
	res.Error = err.Error()
	return res
}

// logAdd emits the app.add event of an Add that ended with res.
func (s *Service) logAdd(ctx context.Context, res AddResult, w *stopwatch) {
	w.end()
	s.events.InfoContext(ctx, "app.add", "name", res.Name, "size", res.Size, "cid", res.CID,
		"status", string(res.Status), "stage", w.step, "err", res.Error,
		"extract_ms", w.ms("extract"), "store_ms", w.ms("store"), "dedup_ms", w.ms("dedup"),
		"embed_ms", w.ms("embed"), "index_ms", w.ms("index"), "anchor_ms", w.ms("anchor"), "ms", w.total())
}

// logFetch emits the event of a Preview or Open of cid that began at start
// and ended with *err.
func (s *Service) logFetch(ctx context.Context, event, cid string, start time.Time, err *error) {
	s.events.InfoContext(ctx, event, "cid", cid, "err", errText(*err), "ms", millis(time.Since(start)))
}

// stopwatch times the steps of one operation for its application event.
// start ends the running step and begins the next; when the operation
// ends, step is "done" or names the step that failed.
type stopwatch struct {
	begin, since time.Time
	step         string
	took         map[string]time.Duration
}

func newStopwatch(first string) *stopwatch {
	now := time.Now()
	return &stopwatch{begin: now, since: now, step: first, took: map[string]time.Duration{}}
}

func (w *stopwatch) start(step string) {
	w.end()
	w.step = step
}

// end adds the time since the running step began to it ("done" is not
// timed).
func (w *stopwatch) end() {
	now := time.Now()
	if w.step != "done" {
		w.took[w.step] += now.Sub(w.since)
	}
	w.since = now
}

// ms is how long step took in milliseconds; 0 if it never ran.
func (w *stopwatch) ms(step string) float64 { return millis(w.took[step]) }

// total is the time since the operation began in milliseconds.
func (w *stopwatch) total() float64 { return millis(time.Since(w.begin)) }

// millis returns d in milliseconds, the unit of events' _ms attributes.
func millis(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }

// errText is err's message, or "" for nil.
func errText(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

// Library implements API.
func (s *Service) Library(context.Context) ([]LibraryEntry, error) {
	return s.library.list(), nil
}

// Search implements API. Each Search emits an app.search event.
func (s *Service) Search(ctx context.Context, req SearchRequest) (res SearchResult, err error) {
	start := time.Now()
	text := strings.TrimSpace(req.Text)
	threshold := s.threshold
	if req.Threshold != nil {
		threshold = *req.Threshold
	}
	ctx, _ = oplog.Ensure(ctx)
	w := newStopwatch("validate")
	defer func() {
		w.end()
		s.events.InfoContext(ctx, "app.search", "chars", utf8.RuneCountInString(text), "threshold", threshold,
			"limit", req.Limit, "hits", len(res.Hits), "complete", res.Complete, "stage", w.step,
			"err", errText(err), "embed_ms", w.ms("embed"), "search_ms", w.ms("search"), "ms", w.total())
	}()

	if text == "" {
		return SearchResult{}, fmt.Errorf("%w: empty query", ErrInvalid)
	}
	if !(threshold >= -1 && threshold <= 1) {
		return SearchResult{}, fmt.Errorf("%w: threshold %v outside [-1, 1]", ErrInvalid, threshold)
	}
	if req.Limit < 0 {
		return SearchResult{}, fmt.Errorf("%w: negative limit %d", ErrInvalid, req.Limit)
	}
	w.start("model")
	if err := s.requireModel(ctx); err != nil {
		return SearchResult{}, fmt.Errorf("%w: %w", ErrUnavailable, err)
	}
	w.start("embed")
	e, err := s.embedder.EmbedQuery(ctx, text)
	if err != nil {
		s.modelVerified.Store(false)
		return SearchResult{}, fmt.Errorf("%w: %w", ErrUnavailable, err)
	}

	w.start("search")
	searchCtx := ctx
	if _, ok := ctx.Deadline(); !ok {
		var cancel context.CancelFunc
		searchCtx, cancel = context.WithTimeout(ctx, searchTimeout)
		defer cancel()
	}
	r, err := s.node.Search(searchCtx, overlay.Query{Embedding: e, Threshold: &threshold, Limit: req.Limit})
	if err != nil {
		return SearchResult{}, fmt.Errorf("%w: searching the network: %w", ErrUnavailable, err)
	}
	w.start("done")
	hits := make([]Hit, 0, len(r.Matches))
	for _, m := range r.Matches {
		origins := make([]string, len(m.Origins))
		for i, p := range m.Origins {
			origins[i] = string(p)
		}
		hits = append(hits, Hit{CID: m.CID, Similarity: m.Similarity, Origins: origins, Name: s.library.name(m.CID)})
	}
	return SearchResult{
		Query:     text,
		Threshold: threshold,
		Complete:  r.Complete,
		Hits:      hits,
		Took:      time.Since(start),
	}, nil
}

// Preview implements API. The snippet comes from the first previewBytes of
// the file; a file that is not text has an empty snippet. Each Preview
// emits an app.preview event.
func (s *Service) Preview(ctx context.Context, cid string) (_ Preview, err error) {
	ctx, _ = oplog.Ensure(ctx)
	defer s.logFetch(ctx, "app.preview", cid, time.Now(), &err)
	if err := validateCID(cid); err != nil {
		return Preview{}, err
	}
	ctx, cancel := context.WithTimeout(ctx, previewTimeout)
	defer cancel()
	size, err := s.store.Size(ctx, cid)
	if err != nil {
		return Preview{}, storeError(err)
	}
	body, err := s.store.Cat(ctx, cid, previewBytes)
	if err != nil {
		return Preview{}, storeError(err)
	}
	defer body.Close()
	prefix, err := io.ReadAll(body)
	if err != nil {
		return Preview{}, storeError(err)
	}
	name := s.library.name(cid)
	mediaType := extract.MediaType(name, prefix)
	return Preview{
		CID:       cid,
		Name:      name,
		Size:      size,
		MediaType: mediaType,
		Snippet:   extract.Snippet(mediaType, prefix),
	}, nil
}

// Open implements API. Without a known name the media type is sniffed from
// the first bytes. Each Open emits an app.open event once the content was
// located or could not be.
func (s *Service) Open(ctx context.Context, cid string) (_ Content, err error) {
	ctx, _ = oplog.Ensure(ctx)
	defer s.logFetch(ctx, "app.open", cid, time.Now(), &err)
	if err := validateCID(cid); err != nil {
		return Content{}, err
	}
	size, err := s.store.Size(ctx, cid)
	if err != nil {
		return Content{}, storeError(err)
	}
	body, err := s.store.Cat(ctx, cid, 0)
	if err != nil {
		return Content{}, storeError(err)
	}
	buffered := bufio.NewReaderSize(body, sniffLen)
	// A failed Peek leaves its error to the caller's first Read.
	head, _ := buffered.Peek(sniffLen)
	name := s.library.name(cid)
	return Content{
		Body: struct {
			io.Reader
			io.Closer
		}{buffered, body},
		Name:      name,
		Size:      size,
		MediaType: extract.MediaType(name, head),
	}, nil
}

// Status implements API. The dependencies are probed concurrently, each
// for at most probeTimeout.
func (s *Service) Status(ctx context.Context) (Status, error) {
	var embedderHealth, ipfsHealth Health
	var wg sync.WaitGroup
	wg.Go(func() { embedderHealth, _ = s.checkModel(ctx) })
	wg.Go(func() {
		ctx, cancel := context.WithTimeout(ctx, probeTimeout)
		defer cancel()
		ipfsHealth = Healthy
		if err := s.store.Health(ctx); err != nil {
			ipfsHealth = Unavailable
		}
	})
	wg.Wait()

	st := s.node.Status()
	return Status{
		Version:          s.version,
		PeerID:           string(st.PeerID),
		Network:          s.network,
		Addresses:        call(s.addresses),
		ConnectedPeers:   st.ConnectedPeers,
		Peers:            call(s.peers),
		Model:            st.Parameters.Model,
		Dimension:        st.Parameters.Dimension,
		MaxDepth:         len(st.Parameters.Alpha),
		Replication:      st.Parameters.Replication,
		DefaultThreshold: s.threshold,
		RootVectors:      st.RootVectors,
		HostedNodes:      st.HostedNodes,
		HostedEntries:    st.HostedEntries,
		LibraryFiles:     s.library.count(),
		Embedder:         embedderHealth,
		IPFS:             ipfsHealth,
	}, nil
}

// requireModel returns nil if the embedding service serves the network's
// model and dimension. Embeddings of another model live in another vector
// space: indexing or searching with them would file content in the wrong
// regions and return meaningless matches, so refusing is the only safe
// outcome.
func (s *Service) requireModel(ctx context.Context) error {
	if s.modelVerified.Load() {
		return nil
	}
	_, err := s.checkModel(ctx)
	return err
}

// checkModel asks the embedding service which model it serves, compares it
// with the network's (from genesis, via the overlay's parameters) and
// records the outcome for requireModel.
func (s *Service) checkModel(ctx context.Context) (Health, error) {
	ctx, cancel := context.WithTimeout(ctx, probeTimeout)
	defer cancel()
	info, err := s.embedder.ModelInfo(ctx)
	if err != nil {
		s.modelVerified.Store(false)
		return Unavailable, err
	}
	p := s.node.Status().Parameters
	if info.Model != p.Model || info.Dimension != p.Dimension {
		s.modelVerified.Store(false)
		return WrongModel, fmt.Errorf("the embedding service serves %s (%d dimensions) but the network uses %s (%d dimensions)",
			info.Model, info.Dimension, p.Model, p.Dimension)
	}
	s.modelVerified.Store(true)
	return Healthy, nil
}

// validateCID rejects a malformed CID before it reaches IPFS.
func validateCID(cid string) error {
	if _, err := gocid.Decode(cid); err != nil {
		return fmt.Errorf("%w: malformed CID %q", ErrInvalid, cid)
	}
	return nil
}

// storeError maps an error of the content store to the API's errors.
func storeError(err error) error {
	if errors.Is(err, storage.ErrNotFound) {
		return fmt.Errorf("%w: %w", ErrNotFound, err)
	}
	return fmt.Errorf("%w: %w", ErrUnavailable, err)
}

// call returns f(), or nil if f is nil.
func call(f func() []string) []string {
	if f == nil {
		return nil
	}
	return f()
}

// mebibytes formats n bytes for people, e.g. "64 MiB".
func mebibytes(n int64) string {
	return strconv.FormatFloat(float64(n)/(1<<20), 'f', -1, 64) + " MiB"
}
