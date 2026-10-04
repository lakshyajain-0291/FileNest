// Package api serves the local gRPC API of a FileNest peer (node.v1) on top
// of the overlay engine. It converts between protobuf messages and the
// engine's domain types, maps engine errors to gRPC status codes and bounds
// the duration of searches; validation and protocol logic stay in the engine.
package api

import (
	"context"
	"time"

	nodev1 "github.com/lakshyajain-0291/FileNest/node/gen/filenest/api/node/v1"
	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
	"github.com/lakshyajain-0291/FileNest/node/internal/overlay"
)

// DefaultSearchTimeout bounds a Search whose caller set no deadline when
// Options.SearchTimeout is not positive.
const DefaultSearchTimeout = 10 * time.Second

// A Search under a caller deadline ends early by a reserve of
// 1/searchReserveDivisor of the remaining time, capped at maxSearchReserve,
// so that its partial answer still reaches the caller before the deadline.
// Delivering a response over the local API takes milliseconds; the cap keeps
// long deadlines from wasting search time.
const (
	searchReserveDivisor = 10
	maxSearchReserve     = 500 * time.Millisecond
)

// Service is the part of the overlay engine (*overlay.Node) the API serves.
// Its methods have the semantics documented on overlay.Node.
type Service interface {
	Deduplicate(ctx context.Context, cid string) (bool, error)
	Index(ctx context.Context, cid string, embedding hierarchy.Vector) (hierarchy.Key, error)
	Search(ctx context.Context, q overlay.Query) (overlay.SearchResult, error)
	Status() overlay.Status
}

// Options configures a Server.
type Options struct {
	// SearchTimeout bounds a Search whose caller set no deadline; when it
	// elapses the matches received so far are returned with complete=false.
	// Non-positive means DefaultSearchTimeout.
	SearchTimeout time.Duration
}

// Server implements nodev1.NodeServiceServer on top of a Service.
type Server struct {
	nodev1.UnimplementedNodeServiceServer

	svc           Service
	searchTimeout time.Duration
}

// NewServer returns a Server that serves svc.
func NewServer(svc Service, opts Options) *Server {
	timeout := opts.SearchTimeout
	if timeout <= 0 {
		timeout = DefaultSearchTimeout
	}
	return &Server{svc: svc, searchTimeout: timeout}
}

// Deduplicate implements nodev1.NodeServiceServer.
func (s *Server) Deduplicate(ctx context.Context, req *nodev1.DeduplicateRequest) (*nodev1.DeduplicateResponse, error) {
	duplicate, err := s.svc.Deduplicate(ctx, req.GetCid())
	if err != nil {
		return nil, statusError(err)
	}
	return &nodev1.DeduplicateResponse{Duplicate: duplicate}, nil
}

// Index implements nodev1.NodeServiceServer. It runs under the caller's
// deadline: the engine waits for the leaf's confirmation until then.
func (s *Server) Index(ctx context.Context, req *nodev1.IndexRequest) (*nodev1.IndexResponse, error) {
	leaf, err := s.svc.Index(ctx, req.GetCid(), hierarchy.Vector(req.GetEmbedding()))
	if err != nil {
		return nil, statusError(err)
	}
	return &nodev1.IndexResponse{LeafKey: leaf[:]}, nil
}

// Search implements nodev1.NodeServiceServer. The search runs under the
// context returned by searchContext, so it ends with a partial answer
// (complete=false) rather than failing when time runs out.
func (s *Server) Search(ctx context.Context, req *nodev1.SearchRequest) (*nodev1.SearchResponse, error) {
	ctx, cancel := s.searchContext(ctx)
	defer cancel()
	result, err := s.svc.Search(ctx, toQuery(req))
	if err != nil {
		return nil, statusError(err)
	}
	return fromSearchResult(result), nil
}

// GetStatus implements nodev1.NodeServiceServer.
func (s *Server) GetStatus(context.Context, *nodev1.GetStatusRequest) (*nodev1.GetStatusResponse, error) {
	return fromStatus(s.svc.Status()), nil
}

// searchContext returns the context a Search runs under. Without a caller
// deadline the search is bounded by the server's search timeout. With one,
// it ends a reserve before the caller's deadline: the engine then returns
// the matches received so far, and the reserve leaves time to deliver them
// instead of the call failing with DEADLINE_EXCEEDED.
func (s *Server) searchContext(ctx context.Context) (context.Context, context.CancelFunc) {
	deadline, ok := ctx.Deadline()
	if !ok {
		return context.WithTimeout(ctx, s.searchTimeout)
	}
	reserve := min(time.Until(deadline)/searchReserveDivisor, maxSearchReserve)
	return context.WithDeadline(ctx, deadline.Add(-reserve))
}
