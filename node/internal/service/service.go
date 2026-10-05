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
	"context"
	"errors"
	"io"
	"log/slog"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
	"github.com/lakshyajain-0291/FileNest/node/internal/overlay"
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
	Version     string
	Logger      *slog.Logger
}

// Service implements API. CONTRACT STUB: workstream U1 replaces the fields
// and bodies; the constructor, Close and the API method set are frozen.
type Service struct{}

var _ API = (*Service)(nil)

var errNotImplemented = errors.New("service: not implemented")

// New connects to the embedding service and IPFS described by cfg (it does
// not fail if they are unreachable yet: Status reports their health) and
// loads the library.
func New(ctx context.Context, cfg Config) (*Service, error) { return nil, errNotImplemented }

// Close releases the connections.
func (s *Service) Close() error { return nil }

func (s *Service) Add(ctx context.Context, name string, content io.Reader) AddResult {
	return AddResult{Name: name, Status: Failed, Error: errNotImplemented.Error()}
}

func (s *Service) Library(ctx context.Context) ([]LibraryEntry, error) {
	return nil, errNotImplemented
}

func (s *Service) Search(ctx context.Context, req SearchRequest) (SearchResult, error) {
	return SearchResult{}, errNotImplemented
}

func (s *Service) Preview(ctx context.Context, cid string) (Preview, error) {
	return Preview{}, errNotImplemented
}

func (s *Service) Open(ctx context.Context, cid string) (Content, error) {
	return Content{}, errNotImplemented
}

func (s *Service) Status(ctx context.Context) (Status, error) { return Status{}, errNotImplemented }
