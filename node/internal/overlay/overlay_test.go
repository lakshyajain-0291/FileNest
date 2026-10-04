package overlay

import (
	"context"
	"math"
	"slices"
	"testing"

	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
	"github.com/lakshyajain-0291/FileNest/node/internal/network"
)

func allPeers(n int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = i
	}
	return out
}

// runProbes checks every probe against brute force and returns how many had
// a non-empty answer and how many QUERY messages they sent in total.
func runProbes(t *testing.T, c *cluster, corp *corpus, probes []probe, nodes int) (nonEmpty, messages int) {
	t.Helper()
	for i, p := range probes {
		beta := math.Acos(p.theta)
		before := c.counts.get(ProtoQuery)
		res := c.search(t, p.from, Query{Embedding: p.vec, Threshold: &p.theta})
		sent := c.counts.get(ProtoQuery) - before
		want := corp.bruteForce(p.vec, beta)
		c.checkExact(t, res, want, corp.items)
		if t.Failed() {
			t.Fatalf("probe %d (theta %.3f from peer %d) is not exact", i, p.theta, p.from)
		}
		if sent >= nodes {
			t.Errorf("probe %d sent %d QUERY messages for %d nodes: nothing was pruned", i, sent, nodes)
		}
		if len(want) > 0 {
			nonEmpty++
		}
		messages += sent
	}
	return nonEmpty, messages
}

// TestSearchIsExact checks Lemma 1 end to end: with lambda = 1 every query
// returns exactly the brute-force answer, while pruning skips most of the
// hierarchy.
func TestSearchIsExact(t *testing.T) {
	const peers = 16
	corp := newCorpus(1, peers, 4, 5)
	c := newCluster(t, peers, testConfig(corp.roots, 1))
	c.indexAll(t, corp.add(400, allPeers(peers)))
	c.waitSettled(t)

	nodes := len(c.hosted())
	probes := corp.probes(48, allPeers(peers))
	// Random directions lie far from every cluster: their exact answer is
	// empty and must still be reported complete.
	theta := math.Cos(10 * deg)
	for i := range 4 {
		probes = append(probes, probe{vec: randomUnit(corp.r, testDim), theta: theta, from: i})
	}
	nonEmpty, messages := runProbes(t, c, corp, probes, nodes)
	if nonEmpty < len(probes)*3/4 || nonEmpty == len(probes) {
		t.Errorf("%d of %d probes have matches; want most but not all", nonEmpty, len(probes))
	}
	if avg := float64(messages) / float64(len(probes)); avg > float64(nodes)/4 {
		t.Errorf("%.1f QUERY messages per probe for %d nodes: pruning is ineffective", avg, nodes)
	}
	t.Logf("%d nodes; %d/%d probes non-empty; %.1f QUERY messages per probe",
		nodes, nonEmpty, len(probes), float64(messages)/float64(len(probes)))
}

// TestFailover checks replicated responsibility: with k_r = 3, after three
// peers stop, queries stay exact and complete and indexing still succeeds.
//
// The stopped peers stay in the hub, so the locator still lists them and
// requests to them fail: this is the departure the paper's timeout and
// retry address (a DHT whose routing tables still hold a departed peer).
// A departure that changes the replica set itself needs re-replication,
// which ARCHITECTURE.md lists as not yet covered.
func TestFailover(t *testing.T) {
	const peers, replication = 16, 3
	corp := newCorpus(2, peers, 4, 5)
	c := newCluster(t, peers, testConfig(corp.roots, replication))
	c.indexAll(t, corp.add(400, allPeers(peers)))
	c.waitSettled(t)

	const client = 0
	victims := pickVictims(t, c, client, 3)
	for _, v := range victims {
		c.stop(v)
	}
	survivors := c.running()
	nodes := len(c.hosted())

	runProbes(t, c, corp, corp.probes(24, []int{client}), nodes*replication)
	if c.counts.failures(ProtoQuery) == 0 {
		t.Error("no QUERY attempt reached a stopped peer; failover was not exercised")
	}

	c.indexAll(t, corp.add(40, survivors))
	if c.counts.failures(ProtoIndex) == 0 {
		t.Error("no INDEX attempt reached a stopped peer; failover was not exercised")
	}
	c.waitSettled(t)
	runProbes(t, c, corp, corp.probes(24, survivors), nodes*replication)
}

// pickVictims chooses n peers other than spare whose departure leaves every
// replica set with a live member (at most k_r - 1 departures per set).
func pickVictims(t *testing.T, c *cluster, spare, n int) []int {
	t.Helper()
	var sets [][]network.PeerID
	for key := range c.hosted() {
		set, err := c.peers[0].ClosestPeers(t.Context(), key[:], c.cfg.Replication)
		if err != nil {
			t.Fatalf("ClosestPeers: %v", err)
		}
		sets = append(sets, set)
	}
	var victims []int
	var gone []network.PeerID
	for i, p := range c.peers {
		if i == spare || len(victims) == n {
			continue
		}
		candidate := append(slices.Clone(gone), p.Self())
		survives := true
		for _, set := range sets {
			if !slices.ContainsFunc(set, func(q network.PeerID) bool { return !slices.Contains(candidate, q) }) {
				survives = false
				break
			}
		}
		if survives {
			victims, gone = append(victims, i), candidate
		}
	}
	if len(victims) != n {
		t.Fatalf("found only %d victims", len(victims))
	}
	return victims
}

// TestShrink checks the shrink factors of paper Section 5.3: lambda = 1 is
// the brute-force answer, and smaller factors (0 everywhere, as well as
// shrinking single depths) return subsets of it with no more messages.
func TestShrink(t *testing.T) {
	const peers = 8
	corp := newCorpus(3, peers, 4, 5)
	c := newCluster(t, peers, testConfig(corp.roots, 1))
	c.indexAll(t, corp.add(200, allPeers(peers)))
	c.waitSettled(t)

	// Pruning with lambda_1 = 0 skips every root here (queries are ~45 deg
	// from their root), so shrinking deeper depths alone shows partial loss.
	shrinks := [][]float64{{0, 0, 0}, {1, 1, 0}, {1, 0, 1}}
	exactMessages := 0
	messages, found := make([]int, len(shrinks)), make([]int, len(shrinks))
	measure := func(p probe, shrink []float64) (SearchResult, int) {
		before := c.counts.get(ProtoQuery)
		res := c.search(t, p.from, Query{Embedding: p.vec, Threshold: &p.theta, Shrink: shrink})
		return res, c.counts.get(ProtoQuery) - before
	}
	for _, p := range corp.probes(30, allPeers(peers)) {
		exact, sent := measure(p, []float64{1, 1, 1})
		exactMessages += sent
		c.checkExact(t, exact, corp.bruteForce(p.vec, math.Acos(p.theta)), corp.items)
		inExact := make(map[string]bool)
		for _, m := range exact.Matches {
			inExact[m.CID] = true
		}
		for i, shrink := range shrinks {
			res, sent := measure(p, shrink)
			messages[i] += sent
			found[i] += len(res.Matches)
			if !res.Complete {
				t.Errorf("lambda %v: result incomplete", shrink)
			}
			for _, m := range res.Matches {
				if !inExact[m.CID] {
					t.Errorf("lambda %v returned %s, which lambda = 1 did not", shrink, m.CID)
				}
			}
		}
	}
	partial := false
	for i, shrink := range shrinks {
		if messages[i] > exactMessages {
			t.Errorf("lambda %v sent %d QUERY messages, lambda = 1 sent %d", shrink, messages[i], exactMessages)
		}
		partial = partial || found[i] > 0
		t.Logf("lambda %v: %d QUERY messages (lambda = 1: %d), %d matches", shrink, messages[i], exactMessages, found[i])
	}
	if !partial {
		t.Error("every shrunk search was empty; the subset checks are vacuous")
	}
}

// TestDeduplicate checks pre-indexing deduplication (paper Section 5.2).
func TestDeduplicate(t *testing.T) {
	const a, b, client = 0, 1, 2
	corp := newCorpus(4, 5, 4, 2)
	c := newCluster(t, 5, testConfig(corp.roots, 2))
	ctx := t.Context()

	e := corp.add(1, []int{a})[0]
	leaf, err := c.nodes[a].Index(ctx, e.cid, e.vec)
	if err != nil {
		t.Fatalf("Index: %v", err)
	}
	if leaf == (hierarchy.Key{}) {
		t.Fatal("Index returned no leaf")
	}

	for _, at := range []int{b, a, b} { // B via the dedup record, A and B again via H_p
		dup, err := c.nodes[at].Deduplicate(ctx, e.cid)
		if err != nil || !dup {
			t.Fatalf("Deduplicate(%s) at peer %d = %v, %v; want true", e.cid, at, dup, err)
		}
	}
	if got := c.counts.get(ProtoOrigin); got != 1 {
		t.Errorf("%d ORIGIN requests, want 1 (only B's first call registers)", got)
	}
	if dup, err := c.nodes[b].Deduplicate(ctx, "cid-unknown"); err != nil || dup {
		t.Errorf("Deduplicate(unknown) = %v, %v; want false", dup, err)
	}

	want := []network.PeerID{c.peers[a].Self(), c.peers[b].Self()}
	theta := math.Cos(1 * deg)
	waitFor(t, "origins {A, B} at every replica of the leaf", func() bool {
		res := c.search(t, client, Query{Embedding: e.vec, Threshold: &theta})
		return res.Complete && len(res.Matches) == 1 && res.Matches[0].CID == e.cid &&
			slices.Equal(res.Matches[0].Origins, want) && c.settled(t)
	})
}

// TestRootCreation checks that an embedding far from every root creates a
// depth-1 vector that reaches every peer's root view and can be searched.
func TestRootCreation(t *testing.T) {
	const peers = 6
	corp := newCorpus(5, peers, 4, 2)
	c := newCluster(t, peers, testConfig(corp.roots, 2))

	var far hierarchy.Vector
	for far == nil || slices.ContainsFunc(corp.roots, func(r hierarchy.Vector) bool {
		return hierarchy.Angle(far, r) <= testAlpha1
	}) {
		far = randomUnit(corp.r, testDim)
	}
	if _, err := c.nodes[1].Index(t.Context(), "cid-far", far); err != nil {
		t.Fatalf("Index: %v", err)
	}
	key := hierarchy.DeriveKey(far, 1)
	waitFor(t, "the new root in every root view", func() bool {
		for _, n := range c.nodes {
			if _, ok := n.roots.get(key); !ok {
				return false
			}
		}
		return true
	})
	for _, n := range c.nodes {
		if got := n.Status().RootVectors; got != len(corp.roots)+1 {
			t.Errorf("peer %s has %d root vectors, want %d", n.net.Self(), got, len(corp.roots)+1)
		}
	}

	theta := math.Cos(1 * deg)
	ctx, cancel := context.WithTimeout(t.Context(), patience)
	defer cancel()
	res, err := c.nodes[peers-1].Search(ctx, Query{Embedding: far, Threshold: &theta})
	if err != nil || !res.Complete || len(res.Matches) != 1 || res.Matches[0].CID != "cid-far" {
		t.Errorf("Search = %+v, %v; want the new content", res, err)
	}
}
