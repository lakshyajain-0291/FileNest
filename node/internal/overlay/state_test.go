package overlay

import (
	"cmp"
	"context"
	"fmt"
	"maps"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	bolt "go.etcd.io/bbolt"

	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
	"github.com/lakshyajain-0291/FileNest/node/internal/network"
	"github.com/lakshyajain-0291/FileNest/node/internal/network/memnet"
)

// openTestStateFile opens a state file of the test network at path.
func openTestStateFile(t *testing.T, path string, cfg Config) *stateFile {
	t.Helper()
	f, err := openStateFile(path, codec{dim: testDim, depth: testDepth}, networkID(cfg), cfg.Logger)
	if err != nil {
		t.Fatalf("openStateFile: %v", err)
	}
	return f
}

// sortState orders a loaded state's slices, which a stateStore returns in
// no particular order.
func sortState(s savedState) savedState {
	slices.SortFunc(s.nodes, func(a, b replicaState) int { return strings.Compare(a.ref.key.String(), b.ref.key.String()) })
	for _, rs := range s.nodes {
		slices.SortFunc(rs.children, func(a, b hierarchy.Candidate) int { return strings.Compare(a.Key.String(), b.Key.String()) })
		slices.SortFunc(rs.entries, func(a, b keyedEntry) int { return cmp.Compare(a.cid, b.cid) })
	}
	slices.SortFunc(s.roots, func(a, b hierarchy.Candidate) int { return strings.Compare(a.Key.String(), b.Key.String()) })
	return s
}

func TestStateFileRoundTrip(t *testing.T) {
	corp := newCorpus(31, 2, 2, 1)
	cfg := testConfig(corp.roots, 1)
	path := filepath.Join(t.TempDir(), "state.db")
	f := openTestStateFile(t, path, cfg)

	vec := func() hierarchy.Vector { return randomUnit(corp.r, testDim) }
	centroid := func(count uint64) hierarchy.Centroid {
		return hierarchy.Centroid{Vector: vec(), Count: count, Radius: 0.25}
	}
	routing := ref{key: hierarchy.DeriveKey(vec(), 1), depth: 1}
	childA, childB := hierarchy.DeriveKey(vec(), 2), hierarchy.DeriveKey(vec(), 2)
	leaf := ref{key: hierarchy.DeriveKey(vec(), testDepth), depth: testDepth}
	e1 := entry{embedding: vec(), origins: []network.PeerID{"p1"}}
	e2 := entry{embedding: vec(), origins: []network.PeerID{"p2"}}
	e1b := entry{embedding: e1.embedding, origins: []network.PeerID{"p1", "p3"}}

	// Each save replaces the values it names and keeps the others.
	saves := []replicaState{
		{ref: routing, state: centroid(1), children: []hierarchy.Candidate{{Key: childA, Centroid: centroid(1)}}},
		{ref: routing, state: centroid(2), children: []hierarchy.Candidate{{Key: childB, Centroid: centroid(1)}}},
		{ref: leaf, state: centroid(2), entries: []keyedEntry{{cid: "cid-1", entry: e1}, {cid: "cid-2", entry: e2}}},
		{ref: leaf, state: centroid(3), entries: []keyedEntry{{cid: "cid-1", entry: e1b}}},
	}
	for _, rs := range saves {
		if err := f.saveNode(rs); err != nil {
			t.Fatalf("saveNode: %v", err)
		}
	}
	root := hierarchy.Candidate{Key: routing.key, Centroid: centroid(7)}
	seen := map[string]seenCID{"cid-1": {leaf: leaf.key, isOrigin: true}, "cid-9": {leaf: leaf.key}}
	records := map[string]dedupRecord{"cid-1": {leaf: leaf.key, firstOrigin: "p1"}}
	if err := f.saveRoot(root.Key, root.Centroid); err != nil {
		t.Fatalf("saveRoot: %v", err)
	}
	for cid, s := range seen {
		if err := f.saveSeen(cid, s); err != nil {
			t.Fatalf("saveSeen: %v", err)
		}
	}
	for cid, r := range records {
		if err := f.saveRecord(cid, r); err != nil {
			t.Fatalf("saveRecord: %v", err)
		}
	}
	if err := f.close(); err != nil {
		t.Fatalf("close: %v", err)
	}
	if err := f.saveRoot(root.Key, root.Centroid); err == nil {
		t.Error("saveRoot after close succeeded")
	}

	f = openTestStateFile(t, path, cfg)
	defer f.close()
	got, err := f.load()
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	want := sortState(savedState{
		nodes: []replicaState{
			{ref: routing, state: saves[1].state, children: append(saves[0].children, saves[1].children...)},
			{ref: leaf, state: saves[3].state, entries: []keyedEntry{saves[3].entries[0], saves[2].entries[1]}},
		},
		roots:   []hierarchy.Candidate{root},
		seen:    seen,
		records: records,
	})
	if got = sortState(got); !reflect.DeepEqual(got, want) {
		t.Errorf("loaded state differs from the saved one\n got %+v\nwant %+v", got, want)
	}
}

func TestStateFileRefusesAnotherNetwork(t *testing.T) {
	corp := newCorpus(32, 2, 2, 1)
	cfg := testConfig(corp.roots, 1)
	cfg.StatePath = filepath.Join(t.TempDir(), "state.db")
	peer := memnet.NewHub().Join()
	t.Cleanup(func() { _ = peer.Close() })

	n, err := New(peer, cfg)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if err := n.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	other := cfg
	other.Roots = slices.Clone(cfg.Roots)
	other.Roots[0].Count++
	if _, err := New(peer, other); err == nil || !strings.Contains(err.Error(), "another network") {
		t.Errorf("New on another network's state file: error = %v, want one naming another network", err)
	}
	n, err = New(peer, cfg)
	if err != nil {
		t.Fatalf("New on the network's own state file: %v", err)
	}
	if _, err := New(peer, cfg); err == nil || !strings.Contains(err.Error(), "in use") {
		t.Errorf("New on a state file in use: error = %v, want one saying it is in use", err)
	}
	if err := n.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
}

func TestStateFileRefusesDamage(t *testing.T) {
	corp := newCorpus(33, 2, 2, 1)
	cfg := testConfig(corp.roots, 1)
	f := openTestStateFile(t, filepath.Join(t.TempDir(), "state.db"), cfg)
	defer f.close()
	// A child record of a node that is not stored.
	orphan := slices.Concat(make([]byte, hierarchy.KeySize), make([]byte, hierarchy.KeySize))
	err := f.db.Update(func(tx *bolt.Tx) error { return tx.Bucket(bucketChildren).Put(orphan, []byte{}) })
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.load(); err == nil {
		t.Error("load accepted a child record of no stored node")
	}
}

// newPersistentCluster is newCluster with a state file per peer; configs[i]
// is node i's configuration, to restart it with.
func newPersistentCluster(t *testing.T, size int, cfg Config) (*cluster, []Config) {
	t.Helper()
	dir := t.TempDir()
	configs := make([]Config, size)
	c := newClusterWith(t, size, cfg, func(i int, local *Config) {
		local.StatePath = filepath.Join(dir, fmt.Sprintf("peer%d.db", i))
		configs[i] = *local
	})
	return c, configs
}

// snapshotOf summarises what a Node holds: each hosted node's fingerprint
// and its root view.
type nodeSnapshot struct {
	hosted map[hierarchy.Key]fingerprint
	roots  map[hierarchy.Key]hierarchy.Centroid
}

func snapshotOf(n *Node) nodeSnapshot {
	n.store.mu.RLock()
	nodes := maps.Clone(n.store.nodes)
	n.store.mu.RUnlock()
	s := nodeSnapshot{hosted: make(map[hierarchy.Key]fingerprint, len(nodes)), roots: make(map[hierarchy.Key]hierarchy.Centroid)}
	for k, h := range nodes {
		s.hosted[k] = fingerprintOf(h)
	}
	for _, c := range n.roots.candidates() {
		s.roots[c.Key] = c.Centroid
	}
	return s
}

// busiest returns the running peer hosting the most nodes.
func (c *cluster) busiest() int {
	best := c.running()[0]
	for _, i := range c.running() {
		if c.nodes[i].Status().HostedNodes > c.nodes[best].Status().HostedNodes {
			best = i
		}
	}
	return best
}

// checkDeduplicate deduplicates it at peer from, which must find it, and
// reports whether that took a dedup lookup (no H_p entry).
func (c *cluster) checkDeduplicate(t *testing.T, from int, it item) (lookedUp bool) {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), patience)
	defer cancel()
	before := c.counts.get(ProtoDedupGet)
	if dup, err := c.nodes[from].Deduplicate(ctx, it.cid); err != nil || !dup {
		t.Errorf("Deduplicate(%s) at peer %d = %v, %v; want true", it.cid, from, dup, err)
	}
	return c.counts.get(ProtoDedupGet) > before
}

// TestRestartResumesState restarts the peer hosting the most nodes on its
// state file. It must come back with exactly the state it had, answer
// every search exactly, and deduplicate the CIDs it indexed from H_p.
func TestRestartResumesState(t *testing.T) {
	const peers, replication = 10, 3
	corp := newCorpus(34, peers, 4, 5)
	c, configs := newPersistentCluster(t, peers, testConfig(corp.roots, replication))
	c.indexAll(t, corp.add(200, allPeers(peers)))
	c.waitSettled(t)

	b := c.busiest()
	before := snapshotOf(c.nodes[b])
	c.restart(t, b, configs[b])
	if after := snapshotOf(c.nodes[b]); !reflect.DeepEqual(after, before) {
		t.Fatalf("restarted node holds %d nodes and %d roots, before %d and %d, or their states differ",
			len(after.hosted), len(after.roots), len(before.hosted), len(before.roots))
	}
	exactSearches(t, c, corp, corp.probes(48, allPeers(peers)))

	own := slices.DeleteFunc(slices.Clone(corp.items), func(it item) bool { return it.origin != b })
	if len(own) == 0 {
		t.Fatal("the restarted peer indexed nothing; the test exercises nothing")
	}
	for _, it := range own[:min(len(own), 5)] {
		if c.checkDeduplicate(t, b, it) {
			t.Errorf("Deduplicate(%s) at the restarted origin looked the CID up: H_p was not restored", it.cid)
		}
	}
}

// TestWholeNetworkRestart stops every peer and starts them again, one at a
// time, on their state files. Each must come back with the state it had,
// its root view included before any other peer runs (with the roots that
// indexing created, which no genesis lists), so that searches stay exact
// and complete, H_p answers for each origin and the restored dedup records
// answer for every other peer.
func TestWholeNetworkRestart(t *testing.T) {
	const peers, replication = 8, 3
	corp := newCorpus(35, peers, 4, 5)
	c, configs := newPersistentCluster(t, peers, testConfig(corp.roots, replication))
	items := corp.add(150, allPeers(peers))
	// Content far from every root creates depth-1 vectors.
	for i := range 6 {
		far := item{cid: fmt.Sprintf("far-%d", i), vec: randomUnit(corp.r, testDim), origin: i % peers}
		corp.items = append(corp.items, far)
		items = append(items, far)
	}
	c.indexAll(t, items)
	c.waitSettled(t)
	if roots := c.nodes[0].Status().RootVectors; roots <= len(corp.roots) {
		t.Fatalf("%d roots after indexing, as many as genesis: the test exercises no created root", roots)
	}

	before := make([]nodeSnapshot, peers)
	for i, n := range c.nodes {
		before[i] = snapshotOf(n)
	}
	for i := range peers {
		c.stop(i)
	}
	for i := range peers {
		c.restart(t, i, configs[i])
		if got := snapshotOf(c.nodes[i]); !reflect.DeepEqual(got, before[i]) {
			t.Errorf("peer %d restarted with %d nodes and %d roots, before %d and %d, or their states differ",
				i, len(got.hosted), len(got.roots), len(before[i].hosted), len(before[i].roots))
		}
	}
	c.waitSettled(t)
	exactSearches(t, c, corp, corp.probes(48, allPeers(peers)))

	for _, it := range corp.items[:10] {
		if c.checkDeduplicate(t, it.origin, it) {
			t.Errorf("Deduplicate(%s) at its origin looked the CID up: H_p was not restored", it.cid)
		}
		if other := (it.origin + 1) % peers; !c.checkDeduplicate(t, other, it) {
			t.Errorf("Deduplicate(%s) at peer %d found the CID without a dedup lookup", it.cid, other)
		}
	}
}

// TestRestartCatchesUp stops the peer hosting the most nodes while content
// is indexed into nodes it hosts, then restarts it on its state file. It
// must pull the writes it missed into every node it restored, without being
// asked about them, and searches must stay exact.
func TestRestartCatchesUp(t *testing.T) {
	const peers, replication = 8, 3
	corp := newCorpus(36, peers, 4, 5)
	c, configs := newPersistentCluster(t, peers, testConfig(corp.roots, replication))
	c.indexAll(t, corp.add(150, allPeers(peers)))
	c.waitSettled(t)

	b := c.busiest()
	before := snapshotOf(c.nodes[b])
	c.stop(b)
	others := slices.DeleteFunc(allPeers(peers), func(i int) bool { return i == b })
	c.indexAll(t, corp.add(80, others))
	c.restart(t, b, configs[b])

	// Holders agree only once the restarted peer merged every write it
	// missed into the nodes it holds.
	waitFor(t, "the restarted peer to catch up", func() bool { return c.agree(t, false) })
	missed := 0
	after := snapshotOf(c.nodes[b])
	for k, f := range before.hosted {
		if after.hosted[k] != f {
			missed++
		}
	}
	if missed == 0 {
		t.Fatal("no node the restarted peer hosts changed while it was down; the test exercises nothing")
	}
	t.Logf("restarted peer caught up on %d of the %d nodes it hosted", missed, len(before.hosted))
	exactSearches(t, c, corp, corp.probes(48, others))
}
