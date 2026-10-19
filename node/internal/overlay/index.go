package overlay

import (
	"context"
	"fmt"
	"slices"
	"sync"
	"time"

	"google.golang.org/protobuf/proto"

	wirev1 "github.com/lakshyajain-0291/FileNest/node/gen/filenest/api/wire/v1"
	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
	"github.com/lakshyajain-0291/FileNest/node/internal/network"
)

// index implements Index (paper Sections 4.5 and 5.1): the creation rule at
// depth 1 against the local root view, INDEX to the chosen root's replica
// set, then the wait for the leaf's notice.
func (n *Node) index(ctx context.Context, cid string, e hierarchy.Vector) (hierarchy.Key, error) {
	if err := validCID(cid); err != nil {
		return hierarchy.Key{}, err
	}
	if err := hierarchy.Validate(e, n.cfg.Dimension); err != nil {
		return hierarchy.Key{}, invalidf("%v", err)
	}
	if !n.life.running() {
		return hierarchy.Key{}, errNotRunning
	}

	st := decide(n.cfg.Schedule, 1, e, n.roots.candidates())
	root := ref{key: st.key, depth: 1}
	payload, err := proto.Marshal(&wirev1.IndexRequest{
		Cid:       cid,
		Embedding: e,
		Origin:    string(n.net.Self()),
		Target:    wireState(root, st.before),
		Create:    st.create,
	})
	if err != nil {
		return hierarchy.Key{}, err
	}
	var start time.Time
	if n.trace != nil {
		start = time.Now()
		n.trace.InfoContext(ctx, "index.begin", "cid", cid, "root", st.key.String(), "create", st.create)
	}
	if st.create {
		// Gossip the new root at once rather than at the next publication,
		// so other origins assign nearby content to it instead of creating
		// near-duplicates.
		n.publishRoot(ctx, st.key, st.before)
	}

	notice, stop := n.notices.wait(cid)
	defer stop()
	if _, err := n.replicas.write(ctx, st.key[:], ProtoIndex, payload); err != nil {
		n.traceIndexFail(ctx, cid, root, err)
		return hierarchy.Key{}, fmt.Errorf("overlay: index %s: %w", cid, err)
	}
	var leaf hierarchy.Key
	select {
	case leaf = <-notice:
	case <-ctx.Done():
		// The origin cannot tell which step below the root stalled, so the
		// record names the root it sent the INDEX to.
		n.traceIndexFail(ctx, cid, root, ctx.Err())
		return hierarchy.Key{}, ctx.Err()
	}
	if n.trace != nil {
		n.trace.InfoContext(ctx, "index.done", "cid", cid, "leaf", leaf.String(), "ms", millis(time.Since(start)))
	}

	n.seen.put(cid, seenCID{leaf: leaf, isOrigin: true})
	n.publishDedupRecord(ctx, cid, leaf)
	return leaf, nil
}

// step is the outcome of the creation rule at one depth: the tagging vector
// an embedding enters, its state before and after the assignment, and
// whether the assignment creates it (before is then the new state).
type step struct {
	key           hierarchy.Key
	before, after hierarchy.Centroid
	create        bool
}

// decide applies the creation rule at depth d over cands (the root view at
// d = 1, a children table below). Keys are fixed at creation, so a vector
// created from an identical embedding keeps its key after drifting beyond
// alpha_d; creating would then duplicate that key, so the embedding joins
// the existing vector instead.
func decide(s hierarchy.Schedule, d int, e hierarchy.Vector, cands []hierarchy.Candidate) step {
	dec := s.Decide(d, e, cands)
	if !dec.Assign {
		key := hierarchy.DeriveKey(e, d)
		dec.Index = slices.IndexFunc(cands, func(c hierarchy.Candidate) bool { return c.Key == key })
		if dec.Index < 0 {
			c := hierarchy.NewCentroid(e)
			return step{key: key, before: c, after: c, create: true}
		}
	}
	c := cands[dec.Index]
	return step{key: c.Key, before: c.Centroid, after: c.Centroid.Absorb(e)}
}

// handleIndex serves ProtoIndex. The write is applied under the node's lock
// before the acknowledgment; replication and the next hop follow
// asynchronously so that no lock is held across a network call. An
// assignment to a node this peer holds no state for first pulls the node
// from the other replicas, and adopts the sender's state for it only if
// none holds it (a genesis root's first write).
func (n *Node) handleIndex(ctx context.Context, from network.PeerID, payload []byte) ([]byte, error) {
	var req wirev1.IndexRequest
	if err := unmarshal(payload, &req); err != nil {
		return nil, err
	}
	in, err := n.codec.indexRequest(&req)
	if err != nil {
		return nil, err
	}
	if !in.create && n.store.get(in.target.key) == nil {
		n.pull(ctx, in.target)
	}
	delta, next, adopted, err := n.applyIndex(in)
	if err != nil {
		return nil, err
	}
	if n.trace != nil {
		node := in.target.key.String()
		n.trace.Info("index.apply", "cid", in.cid, "node", node, "depth", in.target.depth,
			"create", in.create, "adopted", adopted, "from", string(from))
		if next == nil {
			n.trace.Info("index.stored", "cid", in.cid, "node", node, "origin", string(in.origin))
		}
	}
	if in.target.depth == 1 {
		n.dirty.mark(in.target.key)
	}
	ok := n.life.spawn(func(ctx context.Context) { n.replicate(ctx, in.target, delta) }) &&
		n.life.spawn(func(ctx context.Context) { n.advance(ctx, in, next) })
	if !ok {
		return nil, errNotRunning
	}
	return nil, nil
}

// applyIndex applies an INDEX to the target node: create it (on create) or
// adopt the sender's state for it (if unknown), absorb the embedding, and
// then either store the entry (leaf) or apply the creation rule over the
// children; the change is written through before the lock is released. It
// returns the SYNC delta, at a routing node the step that the next hop must
// take, and whether the node's state was adopted.
func (n *Node) applyIndex(in indexInput) (delta *wirev1.SyncRequest, next *step, adopted bool, err error) {
	init := in.state
	if in.create {
		init = hierarchy.NewCentroid(in.embedding)
	}
	h, created := n.store.getOrCreate(in.target, init)
	if h.ref.depth != in.target.depth {
		return nil, nil, false, invalidf("node %s is at depth %d, not %d", in.target.key, h.ref.depth, in.target.depth)
	}
	adopted = created && !in.create

	h.mu.Lock()
	defer h.mu.Unlock()
	// A create for a node that already exists (a retried or concurrent
	// creation from an identical embedding) is an assignment to it.
	if !(in.create && created) {
		h.state = h.state.Absorb(in.embedding)
	}
	delta = &wirev1.SyncRequest{Node: wireState(h.ref, h.state)}
	save := replicaState{ref: h.ref, state: h.state}

	if h.ref.depth == n.codec.depth {
		e, _ := h.mergeEntry(in.cid, entry{embedding: in.embedding, origins: []network.PeerID{in.origin}})
		delta.Change = &wirev1.SyncRequest_Entry{Entry: wireEntry(in.cid, e)}
		save.entries = []keyedEntry{{cid: in.cid, entry: e}}
	} else {
		d := h.ref.depth + 1
		st := decide(n.cfg.Schedule, d, in.embedding, h.children)
		h.putChild(st.key, st.after)
		delta.Change = &wirev1.SyncRequest_Child{Child: wireState(ref{key: st.key, depth: d}, st.after)}
		save.children = []hierarchy.Candidate{{Key: st.key, Centroid: st.after}}
		next = &st
	}
	if err := n.state.saveNode(save); err != nil {
		return nil, nil, false, err
	}
	return delta, next, adopted, nil
}

// advance continues an applied INDEX: to the chosen child's replica set,
// carrying the child's state before this assignment so that a replica
// without state can adopt it, or, at a leaf (next == nil), to the origin.
func (n *Node) advance(ctx context.Context, in indexInput, next *step) {
	if next == nil {
		n.notifyOrigin(ctx, in)
		return
	}
	child := ref{key: next.key, depth: in.target.depth + 1}
	payload, err := proto.Marshal(&wirev1.IndexRequest{
		Cid:       in.cid,
		Embedding: in.embedding,
		Origin:    string(in.origin),
		Target:    wireState(child, next.before),
		Create:    next.create,
	})
	var d delivery
	if err == nil {
		d, err = n.replicas.write(ctx, next.key[:], ProtoIndex, payload)
	}
	if err != nil {
		n.log.Warn("overlay: forward index", "cid", in.cid, "child", next.key, "err", err)
		n.traceIndexFail(ctx, in.cid, child, err)
		return
	}
	if n.trace != nil {
		n.trace.Info("index.forward", "cid", in.cid, "node", next.key.String(), "depth", child.depth,
			"create", next.create, "to", string(d.to), "attempts", d.attempts)
	}
}

// traceIndexFail records that no replica of node r acknowledged the INDEX
// of cid, or that the origin stopped waiting for the leaf's notice. At
// the origin, ctx carries the operation (internal/oplog) the record
// belongs to.
func (n *Node) traceIndexFail(ctx context.Context, cid string, r ref, err error) {
	if n.trace != nil {
		n.trace.InfoContext(ctx, "index.fail", "cid", cid, "node", r.key.String(), "depth", r.depth, "err", err)
	}
}

func (n *Node) notifyOrigin(ctx context.Context, in indexInput) {
	payload, err := proto.Marshal(&wirev1.IndexedNotice{Cid: in.cid, Leaf: wireRef(in.target)})
	if err == nil {
		_, err = n.replicas.send(ctx, in.origin, ProtoIndexed, payload)
	}
	if err != nil {
		n.log.Warn("overlay: notify origin", "cid", in.cid, "origin", in.origin, "err", err)
	}
}

// handleIndexed serves ProtoIndexed: it completes the Index calls waiting
// for the CID. Notices nobody waits for are acknowledged and dropped.
func (n *Node) handleIndexed(_ context.Context, _ network.PeerID, payload []byte) ([]byte, error) {
	var msg wirev1.IndexedNotice
	if err := unmarshal(payload, &msg); err != nil {
		return nil, err
	}
	if err := validCID(msg.GetCid()); err != nil {
		return nil, err
	}
	leaf, err := n.codec.leaf(msg.GetLeaf())
	if err != nil {
		return nil, err
	}
	n.notices.deliver(msg.GetCid(), leaf)
	return nil, nil
}

// noticeBoard hands IndexedNotices to the Index calls waiting for them,
// keyed by CID; one notice completes every call waiting for its CID.
type noticeBoard struct {
	mu      sync.Mutex
	waiting map[string]map[chan hierarchy.Key]struct{}
}

func newNoticeBoard() *noticeBoard {
	return &noticeBoard{waiting: make(map[string]map[chan hierarchy.Key]struct{})}
}

// wait registers interest in cid. It must precede the INDEX, whose notice
// may arrive before the INDEX is acknowledged; stop ends the registration.
func (b *noticeBoard) wait(cid string) (notice <-chan hierarchy.Key, stop func()) {
	ch := make(chan hierarchy.Key, 1)
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.waiting[cid] == nil {
		b.waiting[cid] = make(map[chan hierarchy.Key]struct{})
	}
	b.waiting[cid][ch] = struct{}{}
	return ch, func() {
		b.mu.Lock()
		defer b.mu.Unlock()
		delete(b.waiting[cid], ch)
		if len(b.waiting[cid]) == 0 {
			delete(b.waiting, cid)
		}
	}
}

func (b *noticeBoard) deliver(cid string, leaf hierarchy.Key) {
	b.mu.Lock()
	defer b.mu.Unlock()
	for ch := range b.waiting[cid] {
		ch <- leaf // buffered, and each channel is removed after one notice
	}
	delete(b.waiting, cid)
}
