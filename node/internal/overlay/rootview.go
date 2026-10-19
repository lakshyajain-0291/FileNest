package overlay

import (
	"context"
	"sync"
	"time"

	"google.golang.org/protobuf/proto"

	wirev1 "github.com/lakshyajain-0291/FileNest/node/gen/filenest/api/wire/v1"
	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
	"github.com/lakshyajain-0291/FileNest/node/internal/network"
)

// rootSnapshotPeers is how many connected peers Start asks for their root
// view; merging several tolerates one peer that is unreachable or behind.
const rootSnapshotPeers = 3

// rootView is this peer's copy of T_1, the state of every depth-1 tagging
// vector it knows, keyed by k(t,1). It starts from genesis and merges
// snapshots and gossip by newer, so updates may arrive in any order. Merged
// states are written through to state: after the whole network restarted,
// a root created by indexing would otherwise be known only to its replicas,
// and a search started elsewhere would leave it out and still be complete.
type rootView struct {
	state stateStore
	// saving serialises merges with their writes, so that the file gets a
	// root's states in the order they were merged while readers, which
	// take only mu, never wait for a write.
	saving sync.Mutex

	mu    sync.RWMutex
	roots map[hierarchy.Key]hierarchy.Centroid
	// prior holds the genesis count of each genesis root (fixed).
	prior map[hierarchy.Key]uint64
}

func newRootView(genesis []hierarchy.Centroid, state stateStore) *rootView {
	v := &rootView{
		state: state,
		roots: make(map[hierarchy.Key]hierarchy.Centroid, len(genesis)),
		prior: make(map[hierarchy.Key]uint64, len(genesis)),
	}
	for _, c := range genesis {
		key := hierarchy.DeriveKey(c.Vector, 1)
		v.roots[key] = c
		v.prior[key] = c.Count
	}
	return v
}

// indexedUnder reports whether content has been indexed under depth-1 vector
// key as far as this view knows: it is not a genesis root (indexing created
// it), or its count grew past the genesis count. Only an untouched genesis
// root is legitimately an empty subtree.
func (v *rootView) indexedUnder(key hierarchy.Key) bool {
	v.mu.RLock()
	defer v.mu.RUnlock()
	prior, genesis := v.prior[key]
	return !genesis || v.roots[key].Count > prior
}

// merge stores c for key if it is unknown or newer, and reports whether it
// did. The view is refreshed from peers when a Node starts, so a failed
// write, which the state file logs, costs only freshness after a restart
// and does not fail the merge.
func (v *rootView) merge(key hierarchy.Key, c hierarchy.Centroid) bool {
	v.saving.Lock()
	defer v.saving.Unlock()
	v.mu.Lock()
	accepted := v.put(key, c)
	v.mu.Unlock()
	if accepted {
		_ = v.state.saveRoot(key, c)
	}
	return accepted
}

// restore merges states loaded from the stateStore, without writing them
// back.
func (v *rootView) restore(roots []hierarchy.Candidate) {
	v.mu.Lock()
	defer v.mu.Unlock()
	for _, r := range roots {
		v.put(r.Key, r.Centroid)
	}
}

// put stores c for key if it is unknown or newer, and reports whether it
// did. The caller holds v.mu.
func (v *rootView) put(key hierarchy.Key, c hierarchy.Centroid) bool {
	if stored, ok := v.roots[key]; ok && !newer(c, stored) {
		return false
	}
	v.roots[key] = c
	return true
}

func (v *rootView) candidates() []hierarchy.Candidate {
	v.mu.RLock()
	defer v.mu.RUnlock()
	out := make([]hierarchy.Candidate, 0, len(v.roots))
	for k, c := range v.roots {
		out = append(out, hierarchy.Candidate{Key: k, Centroid: c})
	}
	return out
}

func (v *rootView) size() int {
	v.mu.RLock()
	defer v.mu.RUnlock()
	return len(v.roots)
}

// dirtyRoots collects the depth-1 nodes this peer applied writes to since
// the last publication, so a burst of writes to a root costs one gossip
// message per RootPublishInterval rather than one per write.
type dirtyRoots struct {
	mu   sync.Mutex
	keys map[hierarchy.Key]struct{}
}

func (d *dirtyRoots) mark(key hierarchy.Key) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.keys == nil {
		d.keys = make(map[hierarchy.Key]struct{})
	}
	d.keys[key] = struct{}{}
}

func (d *dirtyRoots) take() []hierarchy.Key {
	d.mu.Lock()
	defer d.mu.Unlock()
	out := make([]hierarchy.Key, 0, len(d.keys))
	for k := range d.keys {
		out = append(out, k)
	}
	clear(d.keys)
	return out
}

// publishRoot applies a depth-1 state to the local view and gossips it.
func (n *Node) publishRoot(ctx context.Context, key hierarchy.Key, c hierarchy.Centroid) {
	n.roots.merge(key, c)
	msg, err := proto.Marshal(&wirev1.RootUpdate{Root: wireState(ref{key: key, depth: 1}, c)})
	if err == nil {
		err = n.net.Publish(ctx, TopicRoots, msg)
	}
	if err != nil {
		n.log.Warn("overlay: publish root update", "root", key, "err", err)
		return
	}
	if n.trace != nil {
		n.trace.Info("root.publish", "root", key.String(), "count", c.Count)
	}
}

// runRootPublisher gossips the dirty depth-1 nodes every interval until ctx
// is done.
func (n *Node) runRootPublisher(ctx context.Context) {
	tick := time.NewTicker(n.cfg.RootPublishInterval)
	defer tick.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
			for _, key := range n.dirty.take() {
				h := n.store.get(key)
				h.mu.Lock()
				c := h.state
				h.mu.Unlock()
				n.publishRoot(ctx, key, c)
			}
		}
	}
}

// onRootUpdate merges gossip into the view; malformed updates are dropped.
func (n *Node) onRootUpdate(from network.PeerID, data []byte) {
	var msg wirev1.RootUpdate
	if err := unmarshal(data, &msg); err != nil {
		n.log.Debug("overlay: drop root update", "from", from, "err", err)
		return
	}
	if err := n.mergeRoot(from, msg.GetRoot()); err != nil {
		n.log.Debug("overlay: drop root update", "from", from, "err", err)
	}
}

// mergeRoot merges a depth-1 state received from peer from, by gossip or in
// a snapshot, into the view.
func (n *Node) mergeRoot(from network.PeerID, w *wirev1.NodeState) error {
	r, c, err := n.codec.state(w)
	if err != nil {
		return err
	}
	if r.depth != 1 {
		return invalidf("root at depth %d", r.depth)
	}
	accepted := n.roots.merge(r.key, c)
	if n.trace != nil {
		n.trace.Info("root.merge", "root", r.key.String(), "from", string(from), "accepted", accepted)
	}
	return nil
}

// handleRootView serves ProtoRootView: the local view.
func (n *Node) handleRootView(_ context.Context, _ network.PeerID, payload []byte) ([]byte, error) {
	if err := unmarshal(payload, &wirev1.RootViewRequest{}); err != nil {
		return nil, err
	}
	cands := n.roots.candidates()
	view := &wirev1.RootView{Roots: make([]*wirev1.NodeState, len(cands))}
	for i, c := range cands {
		view.Roots[i] = wireState(ref{key: c.Key, depth: 1}, c.Centroid)
	}
	return proto.Marshal(view)
}

// fetchRootViews merges the views of up to rootSnapshotPeers connected
// peers into the local one. Failures only cost freshness: gossip and
// genesis still apply, so they are logged rather than returned.
func (n *Node) fetchRootViews(ctx context.Context) {
	req, err := proto.Marshal(&wirev1.RootViewRequest{})
	if err != nil {
		n.log.Warn("overlay: encode root view request", "err", err)
		return
	}
	peers := n.net.Peers()
	var wg sync.WaitGroup
	for _, p := range peers[:min(len(peers), rootSnapshotPeers)] {
		wg.Go(func() {
			if err := n.fetchRootView(ctx, p, req); err != nil {
				n.log.Warn("overlay: fetch root view", "peer", p, "err", err)
			}
		})
	}
	wg.Wait()
}

func (n *Node) fetchRootView(ctx context.Context, p network.PeerID, req []byte) error {
	resp, err := n.replicas.send(ctx, p, ProtoRootView, req)
	if err != nil {
		return err
	}
	var view wirev1.RootView
	if err := unmarshal(resp, &view); err != nil {
		return err
	}
	for _, w := range view.GetRoots() {
		if err := n.mergeRoot(p, w); err != nil {
			return err
		}
	}
	return nil
}
