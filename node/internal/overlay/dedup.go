package overlay

import (
	"context"
	"crypto/sha256"
	"fmt"
	"maps"
	"sync"

	"google.golang.org/protobuf/proto"

	wirev1 "github.com/lakshyajain-0291/FileNest/node/gen/filenest/api/wire/v1"
	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
	"github.com/lakshyajain-0291/FileNest/node/internal/network"
)

// dedupKey returns SHA-256(utf8(cid) || "dedup"), the key whose replica set
// stores the CID's dedup record. The suffix keeps the namespace disjoint
// from tagging-vector keys (paper Section 5.2).
func dedupKey(cid string) []byte {
	k := sha256.Sum256([]byte(cid + "dedup"))
	return k[:]
}

// dedupResult is how Deduplicate resolved a CID; the values are those of
// the result attribute of the dedup.check trace event.
type dedupResult string

const (
	dedupLocalHit     dedupResult = "local-hit"     // found in H_p
	dedupRemoteHit    dedupResult = "remote-hit"    // dedup record found
	dedupMiss         dedupResult = "miss"          // no dedup record
	dedupLookupFailed dedupResult = "lookup-failed" // no usable answer
)

// deduplicate implements Deduplicate: H_p first, then the dedup record.
func (n *Node) deduplicate(ctx context.Context, cid string) (bool, error) {
	if err := validCID(cid); err != nil {
		return false, err
	}
	if !n.life.running() {
		return false, errNotRunning
	}
	s, ok := n.seen.get(cid)
	if ok {
		n.traceDedupCheck(ctx, cid, dedupLocalHit)
	} else {
		rec, result, err := n.lookupDedup(ctx, cid)
		n.traceDedupCheck(ctx, cid, result)
		if result != dedupRemoteHit {
			return false, err
		}
		s = seenCID{leaf: rec.leaf, isOrigin: rec.firstOrigin == n.net.Self()}
		n.seen.put(cid, s)
	}
	if err := n.registerOrigin(ctx, cid, s); err != nil {
		return false, err
	}
	return true, nil
}

func (n *Node) traceDedupCheck(ctx context.Context, cid string, result dedupResult) {
	if n.trace != nil {
		n.trace.InfoContext(ctx, "dedup.check", "cid", cid, "result", string(result))
	}
}

// lookupDedup asks the dedup key's replica set, in read order, for the
// record of cid. A replica without the record does not end the lookup: it
// may have joined the set when a member left, so the lookup goes on until
// a replica has the record, and is a miss only if every replica that
// answered had none. The replicas that lacked a found record are then
// given it. Deduplication only gates indexing, and indexing a CID twice is
// safe (the leaf unions origins, the client merges by CID), so a replica
// set that cannot be reached is a failed lookup without an error, which
// Deduplicate treats as "not found"; only the caller's own cancellation
// and malformed answers are returned as errors.
func (n *Node) lookupDedup(ctx context.Context, cid string) (dedupRecord, dedupResult, error) {
	payload, err := proto.Marshal(&wirev1.DedupGetRequest{Cid: cid})
	if err != nil {
		return dedupRecord{}, dedupLookupFailed, err
	}
	var (
		rec       dedupRecord
		found     bool
		malformed error
		lacking   []network.PeerID // replicas that answered without the record
	)
	key := dedupKey(cid)
	peers, err := n.replicas.readOrder(ctx, key)
	if err == nil {
		_, err = n.replicas.until(ctx, key, peers, ProtoDedupGet, payload, func(to network.PeerID, resp []byte) bool {
			rec, found, malformed = n.decodeDedupGet(resp, cid)
			if !found && malformed == nil {
				lacking = append(lacking, to)
			}
			return found || malformed != nil
		})
	}
	switch {
	case malformed != nil:
		return dedupRecord{}, dedupLookupFailed, malformed
	case found:
		n.repairDedup(cid, rec, lacking)
		return rec, dedupRemoteHit, nil
	case ctx.Err() != nil:
		return dedupRecord{}, dedupLookupFailed, ctx.Err()
	case len(lacking) > 0:
		return dedupRecord{}, dedupMiss, nil
	}
	n.log.Warn("overlay: dedup lookup failed, treating CID as new", "cid", cid, "err", err)
	return dedupRecord{}, dedupLookupFailed, nil
}

// decodeDedupGet decodes a DedupGetResponse to a lookup for cid.
func (n *Node) decodeDedupGet(resp []byte, cid string) (dedupRecord, bool, error) {
	var msg wirev1.DedupGetResponse
	if err := unmarshal(resp, &msg); err != nil {
		return dedupRecord{}, false, err
	}
	if msg.GetRecord() == nil {
		return dedupRecord{}, false, nil
	}
	got, rec, err := n.codec.dedupRecord(msg.GetRecord())
	if err != nil {
		return dedupRecord{}, false, err
	}
	if got != cid {
		return dedupRecord{}, false, fmt.Errorf("overlay: dedup lookup for %q returned %q", cid, got)
	}
	return rec, true, nil
}

// repairDedup stores a found record at the replicas that answered without
// it, in the background and best effort (one attempt each), so that a
// replica that took a departed member's place learns the record from the
// first lookup that finds it elsewhere.
func (n *Node) repairDedup(cid string, rec dedupRecord, lacking []network.PeerID) {
	if len(lacking) == 0 {
		return
	}
	payload, err := proto.Marshal(&wirev1.DedupPutRequest{Record: n.codec.wireDedupRecord(cid, rec)})
	if err != nil {
		n.log.Warn("overlay: encode dedup record", "cid", cid, "err", err)
		return
	}
	n.life.spawn(func(ctx context.Context) {
		for _, to := range lacking {
			if _, err := n.replicas.send(ctx, to, ProtoDedupPut, payload); err != nil {
				n.log.Debug("overlay: repair dedup record", "cid", cid, "to", to, "err", err)
			}
		}
	})
}

// registerOrigin adds the local peer to the origins of cid at its leaf, in
// write order, unless it is one already.
func (n *Node) registerOrigin(ctx context.Context, cid string, s seenCID) error {
	if s.isOrigin {
		return nil
	}
	payload, err := proto.Marshal(&wirev1.AddOriginRequest{
		Leaf:   wireRef(ref{key: s.leaf, depth: n.codec.depth}),
		Cid:    cid,
		Origin: string(n.net.Self()),
	})
	if err != nil {
		return err
	}
	if _, err := n.replicas.write(ctx, s.leaf[:], ProtoOrigin, payload); err != nil {
		return fmt.Errorf("overlay: register origin of %s: %w", cid, err)
	}
	n.seen.put(cid, seenCID{leaf: s.leaf, isOrigin: true})
	return nil
}

// publishDedupRecord stores the record of a CID this peer indexed at every
// member of the dedup key's replica set, best effort.
func (n *Node) publishDedupRecord(ctx context.Context, cid string, leaf hierarchy.Key) {
	rec := dedupRecord{leaf: leaf, firstOrigin: n.net.Self()}
	payload, err := proto.Marshal(&wirev1.DedupPutRequest{Record: n.codec.wireDedupRecord(cid, rec)})
	if err == nil {
		err = n.replicas.each(ctx, dedupKey(cid), "", ProtoDedupPut, payload, nil)
	}
	if err != nil {
		n.log.Warn("overlay: publish dedup record", "cid", cid, "err", err)
	}
}

// handleDedupGet serves ProtoDedupGet.
func (n *Node) handleDedupGet(_ context.Context, _ network.PeerID, payload []byte) ([]byte, error) {
	var req wirev1.DedupGetRequest
	if err := unmarshal(payload, &req); err != nil {
		return nil, err
	}
	if err := validCID(req.GetCid()); err != nil {
		return nil, err
	}
	var resp wirev1.DedupGetResponse
	if rec, ok := n.records.get(req.GetCid()); ok {
		resp.Record = n.codec.wireDedupRecord(req.GetCid(), rec)
	}
	return proto.Marshal(&resp)
}

// handleDedupPut serves ProtoDedupPut; the first record stored for a CID
// wins.
func (n *Node) handleDedupPut(_ context.Context, _ network.PeerID, payload []byte) ([]byte, error) {
	var req wirev1.DedupPutRequest
	if err := unmarshal(payload, &req); err != nil {
		return nil, err
	}
	cid, rec, err := n.codec.dedupRecord(req.GetRecord())
	if err != nil {
		return nil, err
	}
	return nil, n.records.putFirst(cid, rec)
}

// handleOrigin serves ProtoOrigin. A leaf this peer holds no state for is
// first pulled from the other replicas; a leaf or CID unknown even then is
// an error, so that the sender tries the next replica. A change is
// replicated by SYNC.
func (n *Node) handleOrigin(ctx context.Context, _ network.PeerID, payload []byte) ([]byte, error) {
	var req wirev1.AddOriginRequest
	if err := unmarshal(payload, &req); err != nil {
		return nil, err
	}
	leaf, err := n.codec.leaf(req.GetLeaf())
	if err != nil {
		return nil, err
	}
	if err := validCID(req.GetCid()); err != nil {
		return nil, err
	}
	origin, err := peerID(req.GetOrigin())
	if err != nil {
		return nil, err
	}

	h := n.store.get(leaf)
	if h == nil {
		n.pull(ctx, ref{key: leaf, depth: n.codec.depth})
		h = n.store.get(leaf)
	}
	if h == nil || h.ref.depth != n.codec.depth {
		return nil, fmt.Errorf("overlay: leaf %s not hosted", leaf)
	}
	h.mu.Lock()
	if _, ok := h.entries[req.GetCid()]; !ok {
		h.mu.Unlock()
		return nil, fmt.Errorf("overlay: CID %s not stored at leaf %s", req.GetCid(), leaf)
	}
	e, changed := h.mergeEntry(req.GetCid(), entry{origins: []network.PeerID{origin}})
	delta := &wirev1.SyncRequest{
		Node:   wireState(h.ref, h.state),
		Change: &wirev1.SyncRequest_Entry{Entry: wireEntry(req.GetCid(), e)},
	}
	if changed {
		err = n.state.saveNode(replicaState{ref: h.ref, state: h.state, entries: []keyedEntry{{cid: req.GetCid(), entry: e}}})
	}
	h.mu.Unlock()

	if err != nil {
		return nil, err
	}
	if !changed {
		return nil, nil // the origin was known: nothing added or traced
	}
	if n.trace != nil {
		n.trace.Info("dedup.origin", "cid", req.GetCid(), "leaf", leaf.String(), "origin", string(origin))
	}
	if !n.life.spawn(func(ctx context.Context) { n.replicate(ctx, h.ref, delta) }) {
		return nil, errNotRunning
	}
	return nil, nil
}

// seenCID is the H_p entry of a CID: the leaf that holds it and whether the
// local peer is registered among its origins.
type seenCID struct {
	leaf     hierarchy.Key
	isOrigin bool
}

// seenCIDs is the local table H_p (paper Section 5.2). Entries are written
// through to state under mu, in the order they are put.
type seenCIDs struct {
	state stateStore

	mu   sync.Mutex
	cids map[string]seenCID
}

func newSeenCIDs(state stateStore) *seenCIDs {
	return &seenCIDs{state: state, cids: make(map[string]seenCID)}
}

func (s *seenCIDs) get(cid string) (seenCID, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	c, ok := s.cids[cid]
	return c, ok
}

// put records c for cid. H_p only spares dedup lookups, so a failed write,
// which the state file logs, costs one lookup after a restart and does not
// fail the operation that learned c.
func (s *seenCIDs) put(cid string, c seenCID) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.cids[cid] = c
	_ = s.state.saveSeen(cid, c)
}

// restore adds entries loaded from the stateStore, without writing them
// back.
func (s *seenCIDs) restore(cids map[string]seenCID) {
	s.mu.Lock()
	defer s.mu.Unlock()
	maps.Copy(s.cids, cids)
}

// dedupStore holds the dedup records whose key this peer is in the replica
// set of. Records are immutable: the first one stored for a CID wins.
type dedupStore struct {
	state stateStore

	mu      sync.Mutex
	records map[string]dedupRecord
}

func newDedupStore(state stateStore) *dedupStore {
	return &dedupStore{state: state, records: make(map[string]dedupRecord)}
}

func (s *dedupStore) get(cid string) (dedupRecord, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	r, ok := s.records[cid]
	return r, ok
}

// putFirst stores r for cid unless a record is stored already. The record
// is written through first and kept only if the write succeeds, so the
// peer never acknowledges a record it would forget in a restart.
func (s *dedupStore) putFirst(cid string, r dedupRecord) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.records[cid]; ok {
		return nil
	}
	if err := s.state.saveRecord(cid, r); err != nil {
		return err
	}
	s.records[cid] = r
	return nil
}

// restore adds records loaded from the stateStore, without writing them
// back.
func (s *dedupStore) restore(records map[string]dedupRecord) {
	s.mu.Lock()
	defer s.mu.Unlock()
	maps.Copy(s.records, records)
}
