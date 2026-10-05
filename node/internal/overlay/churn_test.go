package overlay

import (
	"context"
	"math"
	"slices"
	"testing"

	"github.com/lakshyajain-0291/FileNest/node/internal/network"
	"github.com/lakshyajain-0291/FileNest/node/internal/network/memnet"
)

// exactSearches runs probes and reports every one whose result is not the
// complete brute-force answer, with the number of such searches.
func exactSearches(t *testing.T, c *cluster, corp *corpus, probes []probe) {
	t.Helper()
	inexact := 0
	for i, p := range probes {
		res := c.search(t, p.from, Query{Embedding: p.vec, Threshold: &p.theta})
		if problems := c.inexactness(res, corp.bruteForce(p.vec, math.Acos(p.theta)), corp.items); len(problems) > 0 {
			inexact++
			t.Logf("probe %d from peer %d: %d problems, first: %s", i, p.from, len(problems), problems[0])
		}
	}
	if inexact > 0 {
		t.Errorf("%d of %d searches are not the complete brute-force answer", inexact, len(probes))
	}
}

// TestReplicaSetShift checks lazy re-replication: two peers leave for good,
// so the locator ranks the next-closest peer into every replica set they
// were in. That peer never received the nodes' writes; reads drawn to it
// (pi is uniform) must pull the node from the other members rather than
// answer with an empty subtree, so every search stays exact and complete,
// and so does indexing afterwards.
func TestReplicaSetShift(t *testing.T) {
	const peers, replication = 16, 3
	corp := newCorpus(21, peers, 4, 5)
	c := newCluster(t, peers, testConfig(corp.roots, replication))
	c.indexAll(t, corp.add(400, allPeers(peers)))
	c.waitSettled(t)

	// With k_r = 3, two departures leave every replica set a member.
	for _, i := range []int{3, 11} {
		c.leave(i)
	}
	survivors := c.running()
	exactSearches(t, c, corp, corp.probes(48, survivors))

	c.indexAll(t, corp.add(40, survivors))
	waitFor(t, "holders and root views to converge", func() bool { return c.agree(t, false) })
	exactSearches(t, c, corp, corp.probes(24, survivors))
}

// restart replaces node i with a fresh Node on the same peer, configured by
// cfg: the peer keeps its identity, and so its place in every replica set,
// but comes back with no state.
func (c *cluster) restart(t *testing.T, i int, cfg Config) {
	t.Helper()
	c.stop(i)
	n, err := New(countingNet{Peer: c.peers[i], counts: c.counts}, cfg)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if err := n.Start(t.Context()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	t.Cleanup(func() { _ = n.Close() })
	c.nodes[i] = n
	delete(c.stopped, i)
}

// TestRestartPullsState restarts the peer hosting the most nodes with empty
// state. Its replica sets are unchanged, so reads keep reaching it; it must
// pull each node it is asked about from the other replicas, so searches
// stay exact and complete, before and after further indexing.
func TestRestartPullsState(t *testing.T) {
	const peers, replication = 10, 3
	corp := newCorpus(23, peers, 4, 5)
	c := newCluster(t, peers, testConfig(corp.roots, replication))
	c.indexAll(t, corp.add(300, allPeers(peers)))
	c.waitSettled(t)

	busiest := 0
	for i, n := range c.nodes {
		if n.Status().HostedNodes > c.nodes[busiest].Status().HostedNodes {
			busiest = i
		}
	}
	hosted := c.nodes[busiest].Status().HostedNodes
	var log traceLog
	cfg := c.cfg
	cfg.Trace = log.logger()
	c.restart(t, busiest, cfg)
	if got := c.nodes[busiest].Status().HostedNodes; got != 0 {
		t.Fatalf("restarted node hosts %d nodes, want 0", got)
	}
	others := slices.DeleteFunc(allPeers(peers), func(i int) bool { return i == busiest })

	exactSearches(t, c, corp, corp.probes(48, others))
	c.indexAll(t, corp.add(30, others))
	waitFor(t, "holders and root views to converge", func() bool { return c.agree(t, false) })
	exactSearches(t, c, corp, corp.probes(24, others))

	recs := log.records(t)
	checkRecords(t, recs, c.peers[busiest].Self())
	pulled := filter(recs, "node.pull", func(r record) bool { return r.flag("found") && r.num("from") > 0 })
	if len(pulled) == 0 {
		t.Errorf("the restarted node pulled no node from its replicas (it hosted %d before)", hosted)
	}
	t.Logf("restarted node hosted %d nodes; %d pulls found state, %d nodes held now",
		hosted, len(pulled), c.nodes[busiest].Status().HostedNodes)
}

// TestDeduplicateAfterShift checks that a dedup record survives the
// departure of its key's primary: the peer that takes the vacant place in
// the replica set has no record and is asked first (pi puts all weight on
// the last position, where a newcomer ranks), yet the lookup goes on to
// the replicas that have it, and the newcomer learns the record.
func TestDeduplicateAfterShift(t *testing.T) {
	const peers, a, b = 8, 0, 1
	corp := newCorpus(22, peers, 4, 2)
	cfg := testConfig(corp.roots, 3)
	cfg.ReadWeights = []float64{0, 0, 1}
	c := newCluster(t, peers, cfg)

	replicasOf := func(cid string) []network.PeerID {
		set, err := c.peers[a].ClosestPeers(t.Context(), dedupKey(cid), cfg.Replication)
		if err != nil {
			t.Fatalf("ClosestPeers: %v", err)
		}
		return set
	}
	index := func(p network.PeerID) int {
		return slices.IndexFunc(c.peers, func(q *memnet.Peer) bool { return q.Self() == p })
	}
	// An item whose dedup primary is neither A nor B.
	var it item
	for it.cid == "" || index(replicasOf(it.cid)[0]) == a || index(replicasOf(it.cid)[0]) == b {
		it = corp.add(1, []int{a})[0]
	}
	ctx, cancel := context.WithTimeout(t.Context(), patience)
	defer cancel()
	if _, err := c.nodes[a].Index(ctx, it.cid, it.vec); err != nil {
		t.Fatalf("Index: %v", err)
	}

	before := replicasOf(it.cid)
	c.leave(index(before[0]))
	after := replicasOf(it.cid)
	newcomer := index(after[len(after)-1])
	if slices.Contains(before, after[len(after)-1]) {
		t.Fatalf("replica set %v after the departure has no newcomer (before %v)", after, before)
	}

	dup, err := c.nodes[b].Deduplicate(ctx, it.cid)
	if err != nil || !dup {
		t.Fatalf("Deduplicate after the shift = %v, %v; want true", dup, err)
	}
	waitFor(t, "the newcomer to learn the dedup record", func() bool {
		_, ok := c.nodes[newcomer].records.get(it.cid)
		return ok
	})
}

// TestLostSubtreeIsReported checks that data lost with all of its replicas
// is reported, not silently omitted: with k_r = 1, every search that misses
// a match because its only replica left must say it is incomplete.
func TestLostSubtreeIsReported(t *testing.T) {
	const peers, replication = 12, 1
	corp := newCorpus(23, peers, 4, 5)
	c := newCluster(t, peers, testConfig(corp.roots, replication))
	c.indexAll(t, corp.add(300, allPeers(peers)))
	c.waitSettled(t)
	for _, i := range []int{2, 7} {
		c.leave(i)
	}

	silent, incomplete := 0, 0
	for _, p := range corp.probes(48, c.running()) {
		want := corp.bruteForce(p.vec, math.Acos(p.theta))
		res := c.search(t, p.from, Query{Embedding: p.vec, Threshold: &p.theta})
		missed := len(res.Matches) < len(want)
		switch {
		case missed && res.Complete:
			silent++
		case !res.Complete:
			incomplete++
		}
	}
	if silent > 0 {
		t.Errorf("%d searches missed matches lost with their only replica yet reported complete", silent)
	}
	if incomplete == 0 {
		t.Errorf("no search reported a lost subtree; the test exercises nothing")
	}
}
