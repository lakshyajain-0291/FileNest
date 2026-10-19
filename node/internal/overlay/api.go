// Package overlay is the FileNest protocol engine: the distributed
// tagging-vector hierarchy of paper Section 4 with the replication and
// deduplication mechanisms of Section 5, running over any network.Network.
//
// The exported surface in this file is the contract consumed by the local
// API (package api) and the daemon (cmd/filenestd). The engine never sees
// files, text, IPFS or the embedding model: callers hand it content
// identifiers and embeddings.
package overlay

import (
	"errors"
	"log/slog"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
	"github.com/lakshyajain-0291/FileNest/node/internal/network"
)

// ErrInvalidArgument is wrapped by every error caused by a malformed
// caller-supplied value (embedding, threshold, shrink factors, CID).
var ErrInvalidArgument = errors.New("overlay: invalid argument")

// Config configures a Node.
type Config struct {
	// Network-wide parameters; every peer must use the same values (they
	// come from the genesis file).

	// Model names the embedding model; informational (reported by Status).
	Model string
	// Dimension is n, the length of every embedding and tagging vector.
	Dimension int
	// Schedule holds D, alpha_1..alpha_D and beta0.
	Schedule hierarchy.Schedule
	// Replication is k_r >= 1, the size of each tagging vector's replica set.
	Replication int
	// Roots is the genesis depth-1 view T_1. Radius must be 0.
	Roots []hierarchy.Centroid

	// Peer-local parameters.

	// AckTimeout is tau, the per-attempt time to wait for a peer to
	// acknowledge a request before trying the next replica.
	AckTimeout time.Duration
	// ReadWeights is the distribution pi over replica positions used to
	// pick the first replica for queries (paper Section 5.1); len must be
	// Replication. Empty means uniform.
	ReadWeights []float64
	// Shrink holds the default shrink factors lambda_1..lambda_D in [0, 1]
	// (paper Section 5.3). Empty means 1 at every depth (exact search).
	Shrink []float64
	// RootPublishInterval bounds how often a peer gossips the state of the
	// depth-1 vectors it is responsible for.
	RootPublishInterval time.Duration
	// Logger receives operational logs; nil means slog.Default().
	Logger *slog.Logger
	// Trace, when non-nil, receives one record per protocol step (message
	// applied, forwarded, failed over, answered) for diagnostics and
	// experiments; the events and their attributes are specified in
	// docs/TRACING.md. Nil disables tracing at no cost.
	Trace *slog.Logger
	// StatePath is the file in which the Node keeps the state it holds for
	// the network (hosted tagging vectors with their children and entries,
	// dedup records, the root view and H_p) so that a Node started later on
	// the same file resumes with it. It is created if it does not exist,
	// and only one Node at a time can use it. Empty keeps the state in
	// memory only.
	StatePath string
}

// Query is a semantic search request.
type Query struct {
	// Embedding is e_q; it must have Config.Dimension components.
	Embedding hierarchy.Vector
	// Threshold is theta_q in [-1, 1]; nil means cos(beta0).
	Threshold *float64
	// Limit caps the number of returned matches; 0 means all.
	Limit int
	// Shrink overrides Config.Shrink for this query; nil means the default.
	Shrink []float64
}

// Match is one search result.
type Match struct {
	CID        string
	Similarity float64
	Origins    []network.PeerID
}

// SearchResult is the answer to a Query.
type SearchResult struct {
	// Matches holds distinct CIDs, highest similarity first.
	Matches []Match
	// Complete is true when every explored branch answered before the
	// context was done and none failed.
	Complete bool
	// FailedBranches counts subtrees whose replica sets were unreachable.
	FailedBranches int
}

// Parameters are the values a Node runs with, as reported by Status.
type Parameters struct {
	Model       string
	Dimension   int
	Alpha       []float64 // alpha_1..alpha_D
	Beta0       float64
	Replication int
	Shrink      []float64 // effective default lambda_1..lambda_D
}

// Status describes a running Node.
type Status struct {
	PeerID         network.PeerID
	ConnectedPeers int
	Parameters     Parameters
	// RootVectors is |T_1| in the local view.
	RootVectors int
	// HostedNodes counts tagging vectors this peer holds state for.
	HostedNodes int
	// HostedEntries counts leaf entries this peer holds.
	HostedEntries int
}
