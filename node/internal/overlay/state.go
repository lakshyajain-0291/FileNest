package overlay

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"math"

	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
)

// Persistence. The state a peer holds for the network is what the network
// entrusted to it: the tagging vectors it is a replica of, with their
// children and entries, and the dedup records whose key it is responsible
// for. Beside that it holds its root view T_1 and H_p. A peer that loses
// any of it in a restart leaves its replica sets one copy short and, once
// every peer has restarted, the network without an index. So the Node's
// maps are only the working copy that operations read: every change is
// also written to a stateStore, under the lock that orders the change and
// before the operation that made it is acknowledged, and Start rebuilds the
// maps from it.

// stateStore keeps a Node's state across restarts.
type stateStore interface {
	// load returns everything stored.
	load() (savedState, error)
	// saveNode stores the state of rs's node and its children and entries,
	// each replacing the stored value of the same key, in one atomic write.
	saveNode(rs replicaState) error
	// saveRoot stores the root view's state of depth-1 vector key.
	saveRoot(key hierarchy.Key, c hierarchy.Centroid) error
	// saveSeen stores the H_p entry of cid.
	saveSeen(cid string, s seenCID) error
	// saveRecord stores the dedup record of cid.
	saveRecord(cid string, r dedupRecord) error
	// close releases the store; later writes fail.
	close() error
}

// savedState is the content of a stateStore.
type savedState struct {
	nodes   []replicaState
	roots   []hierarchy.Candidate
	seen    map[string]seenCID
	records map[string]dedupRecord
}

// volatileState is the stateStore of a Node without Config.StatePath. It
// keeps nothing, so the Node's state lives in its memory only, as tests
// and simulations of many peers in one process want.
type volatileState struct{}

func (volatileState) load() (savedState, error)                        { return savedState{}, nil }
func (volatileState) saveNode(replicaState) error                      { return nil }
func (volatileState) saveRoot(hierarchy.Key, hierarchy.Centroid) error { return nil }
func (volatileState) saveSeen(string, seenCID) error                   { return nil }
func (volatileState) saveRecord(string, dedupRecord) error             { return nil }
func (volatileState) close() error                                     { return nil }

// openState returns the stateStore cfg selects: the state file at
// cfg.StatePath, or volatileState without one.
func openState(cfg Config, c codec) (stateStore, error) {
	if cfg.StatePath == "" {
		return volatileState{}, nil
	}
	return openStateFile(cfg.StatePath, c, networkID(cfg), cfg.Logger)
}

// networkID identifies the network a state file belongs to: a digest of the
// network-wide parameters, which all peers of a network share and two
// networks never do, since a new network has new genesis roots. State of
// another network must not be loaded: its roots would be gossiped into
// this network's root view, pointing to nodes no peer of it hosts.
func networkID(cfg Config) [sha256.Size]byte {
	b := binary.AppendUvarint(nil, uint64(len(cfg.Model)))
	b = append(b, cfg.Model...)
	b = binary.AppendUvarint(b, uint64(cfg.Dimension))
	b = binary.AppendUvarint(b, uint64(cfg.Replication))
	alphas := cfg.Schedule.Alphas()
	b = binary.AppendUvarint(b, uint64(len(alphas)))
	for _, a := range append(alphas, cfg.Schedule.Beta0()) {
		b = binary.LittleEndian.AppendUint64(b, math.Float64bits(a))
	}
	b = binary.AppendUvarint(b, uint64(len(cfg.Roots)))
	for _, r := range cfg.Roots {
		b = binary.AppendUvarint(b, r.Count)
		for _, x := range r.Vector {
			b = binary.LittleEndian.AppendUint32(b, math.Float32bits(x))
		}
	}
	return sha256.Sum256(b)
}

// restore rebuilds the Node's state from its stateStore and returns the
// nodes it hosts. A hosted depth-1 node's own state is merged into the root
// view and gossiped at the next publication, because it may be newer than
// anything other peers learned: writes are gossiped only once per
// RootPublishInterval, and the peer may have stopped in between.
func (n *Node) restore() ([]ref, error) {
	saved, err := n.state.load()
	if err != nil {
		return nil, err
	}
	n.roots.restore(saved.roots)
	n.seen.restore(saved.seen)
	n.records.restore(saved.records)
	refs := make([]ref, len(saved.nodes))
	for i, rs := range saved.nodes {
		n.store.restore(rs)
		refs[i] = rs.ref
		if rs.ref.depth == 1 {
			n.roots.merge(rs.ref.key, rs.state)
			n.dirty.mark(rs.ref.key)
		}
	}
	if len(refs) > 0 || len(saved.seen) > 0 || len(saved.records) > 0 {
		nodes, entries := n.store.counts()
		n.log.Info("overlay: restored state", "nodes", nodes, "entries", entries, "roots", n.roots.size(),
			"seen", len(saved.seen), "dedup_records", len(saved.records))
	}
	return refs, nil
}

// catchUp pulls each restored node from its other replicas, one at a time,
// and merges what they hold: the writes this peer missed while it was down.
// Until a node's pull ends the peer serves the state it had.
func (n *Node) catchUp(ctx context.Context, refs []ref) {
	for _, r := range refs {
		if ctx.Err() != nil {
			return
		}
		n.pull(ctx, r)
	}
}
