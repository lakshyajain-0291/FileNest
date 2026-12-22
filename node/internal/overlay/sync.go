package overlay

import (
	"context"

	"google.golang.org/protobuf/proto"

	wirev1 "github.com/lakshyajain-0291/FileNest/node/gen/filenest/api/wire/v1"
	"github.com/lakshyajain-0291/FileNest/node/internal/network"
)

// replicate sends a change this peer applied to node r to the other members
// of its replica set, resending to a replica that does not acknowledge
// (replicaSet.sendRetry). It runs after the write was acknowledged, so
// propagation never blocks the operation that caused it (paper Section
// 5.1); a replica that still misses a delta catches up with the next one,
// which carries the node's full state.
func (n *Node) replicate(ctx context.Context, r ref, delta *wirev1.SyncRequest) {
	var sent func(network.PeerID, []byte, error)
	if n.trace != nil {
		sent = func(to network.PeerID, _ []byte, err error) {
			n.trace.Info("sync.send", "node", r.key.String(), "depth", r.depth, "to", string(to), "ok", err == nil)
		}
	}
	payload, err := proto.Marshal(delta)
	if err == nil {
		err = n.replicas.each(ctx, r.key[:], n.net.Self(), ProtoSync, payload, sent)
	}
	if err != nil {
		n.log.Debug("overlay: sync", "node", r.key, "err", err)
	}
}

// handleSync serves ProtoSync: it merges the node's state and the changed
// child by newer and unions entry origins. If this peer holds no state for
// the node it first pulls the node from the other replicas, since one delta
// carries a single child or entry; it creates the node from the delta only
// if no replica holds it.
func (n *Node) handleSync(ctx context.Context, from network.PeerID, payload []byte) ([]byte, error) {
	var req wirev1.SyncRequest
	if err := unmarshal(payload, &req); err != nil {
		return nil, err
	}
	delta, err := n.codec.syncRequest(&req)
	if err != nil {
		return nil, err
	}
	// Every child or entry comes from an assignment, and each assignment
	// adds one to the count (which may start from a genesis prior), so a
	// node with count 1 has at most one child or entry, the one the delta
	// carries: the delta is the whole node and there is nothing to pull.
	// This spares a pull per replica for every node created.
	// A replica that holds the node but is more than one assignment behind
	// the delta missed an earlier delta, whose child or entry this one does
	// not carry, so it pulls too.
	if delta.state.Count > 1 {
		if h := n.store.get(delta.ref.key); h == nil || behind(h, delta.state.Count-1) {
			n.pull(ctx, delta.ref)
		}
	}
	if err := n.store.merge(delta); err != nil {
		return nil, err
	}
	if n.trace != nil {
		n.trace.Info("sync.apply", "node", delta.ref.key.String(), "depth", delta.ref.depth, "from", string(from))
	}
	return nil, nil
}
