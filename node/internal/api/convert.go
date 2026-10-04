package api

import (
	"context"
	"errors"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	nodev1 "github.com/lakshyajain-0291/FileNest/node/gen/filenest/api/node/v1"
	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
	"github.com/lakshyajain-0291/FileNest/node/internal/overlay"
)

// toQuery converts a search request. Values are passed through unchecked;
// the engine validates them and reports overlay.ErrInvalidArgument.
func toQuery(req *nodev1.SearchRequest) overlay.Query {
	q := overlay.Query{
		Embedding: hierarchy.Vector(req.GetEmbedding()),
		Limit:     int(req.GetLimit()),
	}
	if req.Threshold != nil {
		threshold := req.GetThreshold()
		q.Threshold = &threshold
	}
	// An empty list selects the node's default shrink factors, which the
	// engine expresses as nil.
	if len(req.GetShrink()) > 0 {
		q.Shrink = req.GetShrink()
	}
	return q
}

func fromSearchResult(r overlay.SearchResult) *nodev1.SearchResponse {
	results := make([]*nodev1.SearchResult, len(r.Matches))
	for i, m := range r.Matches {
		origins := make([]string, len(m.Origins))
		for j, p := range m.Origins {
			origins[j] = string(p)
		}
		results[i] = &nodev1.SearchResult{Cid: m.CID, Similarity: m.Similarity, Origins: origins}
	}
	return &nodev1.SearchResponse{
		Results:        results,
		Complete:       r.Complete,
		FailedBranches: uint32(r.FailedBranches),
	}
}

func fromStatus(s overlay.Status) *nodev1.GetStatusResponse {
	p := s.Parameters
	return &nodev1.GetStatusResponse{
		PeerId:         string(s.PeerID),
		ConnectedPeers: uint32(s.ConnectedPeers),
		Parameters: &nodev1.Parameters{
			Model:       p.Model,
			Dimension:   uint32(p.Dimension),
			MaxDepth:    uint32(len(p.Alpha)),
			Alpha:       p.Alpha,
			Beta0:       p.Beta0,
			Replication: uint32(p.Replication),
			Shrink:      p.Shrink,
		},
		RootVectors:   uint32(s.RootVectors),
		HostedNodes:   uint32(s.HostedNodes),
		HostedEntries: uint64(s.HostedEntries),
	}
}

// statusError maps an engine error to a gRPC status error carrying its
// message: malformed input is INVALID_ARGUMENT, an expired or cancelled
// context keeps its meaning, anything else is INTERNAL.
func statusError(err error) error {
	code := codes.Internal
	switch {
	case errors.Is(err, overlay.ErrInvalidArgument):
		code = codes.InvalidArgument
	case errors.Is(err, context.DeadlineExceeded):
		code = codes.DeadlineExceeded
	case errors.Is(err, context.Canceled):
		code = codes.Canceled
	}
	return status.Error(code, err.Error())
}
