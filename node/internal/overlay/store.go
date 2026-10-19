package overlay

import (
	"slices"
	"sync"

	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
	"github.com/lakshyajain-0291/FileNest/node/internal/network"
)

// newer is the last-writer-wins-by-count rule shared by SYNC and root
// gossip: a state replaces the stored one if it has absorbed more
// assignments, and on equal counts if its covering radius is larger. Only
// the replica that applies writes advances a count, so a higher count is a
// later state, and merging is idempotent and order-tolerant.
func newer(incoming, stored hierarchy.Centroid) bool {
	return incoming.Count > stored.Count ||
		(incoming.Count == stored.Count && incoming.Radius > stored.Radius)
}

// union returns a followed by the peers of b it lacks, and whether any were
// added. It never modifies a, so a may be shared with concurrent readers.
func union(a, b []network.PeerID) ([]network.PeerID, bool) {
	out := slices.Clip(a) // the first append copies
	for _, p := range b {
		if !slices.Contains(out, p) {
			out = append(out, p)
		}
	}
	return out, len(out) != len(a)
}

// entry is one indexed content object stored at a leaf.
type entry struct {
	embedding hierarchy.Vector
	origins   []network.PeerID // first indexer first
}

// keyedEntry is an entry with its CID.
type keyedEntry struct {
	cid string
	entry
}

// replicaState is state of one node as another replica holds it: a SYNC
// delta carries the node and the one child or entry that changed, a
// snapshot the node and all of them. Children come only with routing nodes
// and entries only with leaves; the decoders guarantee it.
type replicaState struct {
	ref      ref
	state    hierarchy.Centroid
	children []hierarchy.Candidate
	entries  []keyedEntry
}

// hostedNode is the state this peer holds for a tagging vector whose replica
// set it belongs to: the vector's own state and either its children table
// (depth < D) or its leaf entries (depth D). mu is the per-node lock that
// serialises writes, because the centroid update is not commutative. Slices
// reachable from a hostedNode are never modified in place, so values copied
// out under mu stay valid after it is released.
type hostedNode struct {
	ref ref

	mu       sync.Mutex
	state    hierarchy.Centroid
	children []hierarchy.Candidate // routing nodes only
	childAt  map[hierarchy.Key]int // index into children
	entries  map[string]entry      // leaves only
}

// putChild stores the state of child key. The caller holds h.mu.
func (h *hostedNode) putChild(key hierarchy.Key, c hierarchy.Centroid) {
	if i, ok := h.childAt[key]; ok {
		h.children[i].Centroid = c
		return
	}
	h.childAt[key] = len(h.children)
	h.children = append(h.children, hierarchy.Candidate{Key: key, Centroid: c})
}

// mergeChild merges a replicated child state by newer and reports whether
// it was stored. The caller holds h.mu.
func (h *hostedNode) mergeChild(key hierarchy.Key, c hierarchy.Centroid) bool {
	if i, ok := h.childAt[key]; ok && !newer(c, h.children[i].Centroid) {
		return false
	}
	h.putChild(key, c)
	return true
}

// mergeEntry inserts e, or unions its origins into the stored entry of the
// same CID, keeping the stored embedding. It returns the stored entry and
// whether it changed. The caller holds h.mu.
func (h *hostedNode) mergeEntry(cid string, e entry) (entry, bool) {
	stored, ok := h.entries[cid]
	if !ok {
		h.entries[cid] = e
		return e, true
	}
	origins, changed := union(stored.origins, e.origins)
	stored.origins = origins
	h.entries[cid] = stored
	return stored, changed
}

// explore returns the children that pass the pruning test. The caller holds
// h.mu.
func (h *hostedNode) explore(q hierarchy.Vector, beta, lambda float64) []hierarchy.Candidate {
	var out []hierarchy.Candidate
	for _, c := range h.children {
		if hierarchy.Explore(q, beta, lambda, c.Centroid) {
			out = append(out, c)
		}
	}
	return out
}

// snapshot returns everything h holds, for a peer pulling the node. The
// caller holds h.mu.
func (h *hostedNode) snapshot() replicaState {
	rs := replicaState{ref: h.ref, state: h.state, children: slices.Clone(h.children)}
	for cid, e := range h.entries {
		rs.entries = append(rs.entries, keyedEntry{cid: cid, entry: e})
	}
	return rs
}

// matches applies the leaf test to every entry. The caller holds h.mu.
func (h *hostedNode) matches(q hierarchy.Vector, beta float64) []Match {
	var out []Match
	for cid, e := range h.entries {
		if sim, ok := hierarchy.Matches(q, e.embedding, beta); ok {
			out = append(out, Match{CID: cid, Similarity: sim, Origins: e.origins})
		}
	}
	return out
}

// store holds the nodes this peer hosts, keyed by k(t,d). Changes are
// written through to state under the changed node's lock, so the order of
// writes to a node is the order of its changes.
type store struct {
	depth int // D
	state stateStore

	mu    sync.RWMutex
	nodes map[hierarchy.Key]*hostedNode
}

func newStore(depth int, state stateStore) *store {
	return &store{depth: depth, state: state, nodes: make(map[hierarchy.Key]*hostedNode)}
}

// get returns the node with key, or nil if this peer holds no state for it.
func (s *store) get(key hierarchy.Key) *hostedNode {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.nodes[key]
}

// getOrCreate returns the node r, creating it with state if this peer holds
// none; created reports whether it did. A node is published fully
// initialised, so no reader ever observes it without state.
func (s *store) getOrCreate(r ref, state hierarchy.Centroid) (h *hostedNode, created bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if h := s.nodes[r.key]; h != nil {
		return h, false
	}
	h = &hostedNode{ref: r, state: state}
	if r.depth == s.depth {
		h.entries = make(map[string]entry)
	} else {
		h.childAt = make(map[hierarchy.Key]int)
	}
	s.nodes[r.key] = h
	return h, true
}

// merge applies replicated state, creating the node from it if this peer
// holds none: the node's centroid and each child by newer, each entry by
// union of origins. Merging is idempotent and order-tolerant, so deltas and
// snapshots may arrive in any order and more than once. What changed is
// written through; a merge that changed nothing writes nothing.
func (s *store) merge(rs replicaState) error {
	h, created := s.getOrCreate(rs.ref, rs.state)
	if h.ref.depth != rs.ref.depth {
		return invalidf("node %s is at depth %d, not %d", rs.ref.key, h.ref.depth, rs.ref.depth)
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	changed := created
	if !created && newer(rs.state, h.state) {
		h.state = rs.state
		changed = true
	}
	save := replicaState{ref: h.ref}
	for _, c := range rs.children {
		if h.mergeChild(c.Key, c.Centroid) {
			save.children = append(save.children, c)
		}
	}
	for _, e := range rs.entries {
		if stored, added := h.mergeEntry(e.cid, e.entry); added {
			save.entries = append(save.entries, keyedEntry{cid: e.cid, entry: stored})
		}
	}
	if !changed && len(save.children) == 0 && len(save.entries) == 0 {
		return nil
	}
	save.state = h.state
	return s.state.saveNode(save)
}

// restore adds a node loaded from the stateStore, without writing it back.
func (s *store) restore(rs replicaState) {
	h, _ := s.getOrCreate(rs.ref, rs.state)
	h.mu.Lock()
	defer h.mu.Unlock()
	for _, c := range rs.children {
		h.putChild(c.Key, c.Centroid)
	}
	for _, e := range rs.entries {
		h.entries[e.cid] = e.entry
	}
}

// counts returns the number of hosted nodes and of leaf entries.
func (s *store) counts() (nodes, entries int) {
	s.mu.RLock()
	all := make([]*hostedNode, 0, len(s.nodes))
	for _, h := range s.nodes {
		all = append(all, h)
	}
	s.mu.RUnlock()
	for _, h := range all {
		h.mu.Lock()
		entries += len(h.entries)
		h.mu.Unlock()
	}
	return len(all), entries
}
