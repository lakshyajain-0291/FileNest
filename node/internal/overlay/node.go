package overlay

import (
	"context"
	"errors"

	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
	"github.com/lakshyajain-0291/FileNest/node/internal/network"
)

// CONTRACT STUB: the method set and signatures below are frozen; workstream
// W2 (docs/PLAN.md) replaces the bodies and the Node fields.

var errNotImplemented = errors.New("overlay: not implemented")

// Node is a FileNest peer's protocol engine. It is safe for concurrent use.
type Node struct{}

// New validates cfg and returns a Node that will communicate over net. The
// Node does not touch the network until Start.
func New(net network.Network, cfg Config) (*Node, error) {
	return nil, errNotImplemented
}

// Start registers the protocol handlers, subscribes to root gossip and
// merges the depth-1 view of connected peers into the genesis view.
func (n *Node) Start(ctx context.Context) error { return errNotImplemented }

// Close stops background work and unregisters the handlers. It does not
// close the network.
func (n *Node) Close() error { return errNotImplemented }

// Deduplicate implements pre-indexing deduplication (paper Section 5.2):
// if cid is already indexed anywhere, the local peer is registered as an
// additional origin and the result is true.
func (n *Node) Deduplicate(ctx context.Context, cid string) (bool, error) {
	return false, errNotImplemented
}

// Index inserts (cid, embedding) with the local peer as origin and returns
// the key of the leaf that stored it, once the leaf has confirmed.
func (n *Node) Index(ctx context.Context, cid string, embedding hierarchy.Vector) (hierarchy.Key, error) {
	return hierarchy.Key{}, errNotImplemented
}

// Search resolves q. It returns when every explored branch has answered or
// ctx is done; in the latter case it returns the matches received so far
// with Complete false and a nil error.
func (n *Node) Search(ctx context.Context, q Query) (SearchResult, error) {
	return SearchResult{}, errNotImplemented
}

// Status reports the Node's identity, parameters and hosted state.
func (n *Node) Status() Status { return Status{} }
