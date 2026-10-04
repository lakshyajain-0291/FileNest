package overlay

import (
	"context"

	"google.golang.org/protobuf/proto"

	wirev1 "github.com/lakshyajain-0291/FileNest/node/gen/filenest/api/wire/v1"
	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
	"github.com/lakshyajain-0291/FileNest/node/internal/network"
)

// replicate sends a change this peer applied to node key to the other
// members of its replica set, one attempt each. It runs after the write was
// acknowledged, so propagation never blocks the operation that caused it
// (paper Section 5.1); a replica that misses a delta catches up with the
// next one, which carries the node's full state.
func (n *Node) replicate(ctx context.Context, key hierarchy.Key, delta *wirev1.SyncRequest) {
	payload, err := proto.Marshal(delta)
	if err == nil {
		err = n.replicas.each(ctx, key[:], n.net.Self(), ProtoSync, payload)
	}
	if err != nil {
		n.log.Debug("overlay: sync", "node", key, "err", err)
	}
}

// handleSync serves ProtoSync: it merges the node's state and the changed
// child by newer, unions entry origins, and creates the node if this peer
// holds no state for it.
func (n *Node) handleSync(_ context.Context, _ network.PeerID, payload []byte) ([]byte, error) {
	var req wirev1.SyncRequest
	if err := unmarshal(payload, &req); err != nil {
		return nil, err
	}
	r, state, err := n.codec.state(req.GetNode())
	if err != nil {
		return nil, err
	}

	var (
		child      ref
		childState hierarchy.Centroid
		cid        string
		e          entry
	)
	switch change := req.GetChange().(type) {
	case *wirev1.SyncRequest_Child:
		if child, childState, err = n.codec.state(change.Child); err != nil {
			return nil, err
		}
		if child.depth != r.depth+1 {
			return nil, invalidf("child at depth %d below a node at depth %d", child.depth, r.depth)
		}
	case *wirev1.SyncRequest_Entry:
		if r.depth != n.codec.depth {
			return nil, invalidf("entry at depth %d, want %d", r.depth, n.codec.depth)
		}
		if cid, e, err = n.codec.entry(change.Entry); err != nil {
			return nil, err
		}
	}

	h, created := n.store.getOrCreate(r, state)
	if h.ref.depth != r.depth {
		return nil, invalidf("node %s is at depth %d, not %d", r.key, h.ref.depth, r.depth)
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if !created && newer(state, h.state) {
		h.state = state
	}
	switch {
	case cid != "":
		h.mergeEntry(cid, e)
	case child.depth != 0:
		h.mergeChild(child.key, childState)
	}
	return nil, nil
}
