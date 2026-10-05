package overlay

import (
	"context"
	"fmt"
	"log/slog"
	"math"
	"math/rand/v2"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
	"github.com/lakshyajain-0291/FileNest/node/internal/network"
	"github.com/lakshyajain-0291/FileNest/node/internal/network/memnet"
)

const (
	deg     = math.Pi / 180
	testDim = 32
	// The schedule: alpha_1 = 70 deg, beta0 = alpha_3 = 20 deg, D = 3.
	testAlpha1 = 70 * deg
	testBeta0  = 20 * deg
	testDepth  = 3
	// patience bounds every wait for asynchronous effects.
	patience = 20 * time.Second
)

func randomUnit(r *rand.Rand, dim int) hierarchy.Vector {
	v := make([]float64, dim)
	for i := range v {
		v[i] = r.NormFloat64()
	}
	return unit(v)
}

// randomNear perturbs center with Gaussian noise of the given scale; in 32
// dimensions a scale s moves a unit vector by about atan(s*sqrt(32)).
func randomNear(r *rand.Rand, center hierarchy.Vector, scale float64) hierarchy.Vector {
	v := make([]float64, len(center))
	for i := range v {
		v[i] = float64(center[i]) + scale*r.NormFloat64()
	}
	return unit(v)
}

func unit(v []float64) hierarchy.Vector {
	var sq float64
	for _, x := range v {
		sq += x * x
	}
	out := make(hierarchy.Vector, len(v))
	for i, x := range v {
		out[i] = float32(x / math.Sqrt(sq))
	}
	return out
}

// item is one content object of a test corpus.
type item struct {
	cid    string
	vec    hierarchy.Vector
	origin int // index of the peer that indexes it
}

// corpus is clustered synthetic content: roots ~90 deg apart, sub-clusters
// ~42 deg from their root and items ~10 deg from their sub-cluster, so the
// hierarchy has real structure at every depth.
type corpus struct {
	r     *rand.Rand
	peers int
	roots []hierarchy.Vector
	subs  []hierarchy.Vector
	items []item
}

func newCorpus(seed uint64, peers, roots, subsPerRoot int) *corpus {
	c := &corpus{r: rand.New(rand.NewPCG(seed, 1)), peers: peers}
	for range roots {
		root := randomUnit(c.r, testDim)
		c.roots = append(c.roots, root)
		for range subsPerRoot {
			c.subs = append(c.subs, randomNear(c.r, root, 0.16))
		}
	}
	return c
}

// add generates n items near random sub-clusters, indexed from random peers
// among origins.
func (c *corpus) add(n int, origins []int) []item {
	out := make([]item, n)
	for i := range out {
		sub := c.subs[c.r.IntN(len(c.subs))]
		out[i] = item{
			cid:    fmt.Sprintf("cid-%04d", len(c.items)+i),
			vec:    randomNear(c.r, sub, 0.03),
			origin: origins[c.r.IntN(len(origins))],
		}
	}
	c.items = append(c.items, out...)
	return out
}

// probe is a test query issued by peer from.
type probe struct {
	vec   hierarchy.Vector
	theta float64
	from  int
}

// probes generates n queries ~8 deg from random indexed items, with
// thresholds between cos 10 deg and cos 20 deg, issued from random peers
// among from. Most have non-empty answers; some have none.
func (c *corpus) probes(n int, from []int) []probe {
	thetas := []float64{math.Cos(10 * deg), math.Cos(15 * deg), math.Cos(20 * deg)}
	out := make([]probe, n)
	for i := range out {
		near := c.items[c.r.IntN(len(c.items))].vec
		out[i] = probe{
			vec:   randomNear(c.r, near, 0.025),
			theta: thetas[c.r.IntN(len(thetas))],
			from:  from[c.r.IntN(len(from))],
		}
	}
	return out
}

// bruteForce is M(q): every indexed CID within beta of q, with its
// similarity.
func (c *corpus) bruteForce(q hierarchy.Vector, beta float64) map[string]float64 {
	out := make(map[string]float64)
	for _, it := range c.items {
		if sim, ok := hierarchy.Matches(q, it.vec, beta); ok {
			out[it.cid] = sim
		}
	}
	return out
}

// countingNet counts the requests a peer sends, and those that fail, per
// protocol.
type countingNet struct {
	*memnet.Peer
	counts *requestCounts
}

// Request counts a request when it is sent, so that every QUERY of a search
// is counted by the time the search completes, even if its acknowledgment
// is still in flight.
func (c countingNet) Request(ctx context.Context, to network.PeerID, p network.Protocol, req []byte) ([]byte, error) {
	c.counts.add(c.counts.sent, p)
	resp, err := c.Peer.Request(ctx, to, p, req)
	if err != nil {
		c.counts.add(c.counts.failed, p)
	}
	return resp, err
}

type requestCounts struct {
	mu           sync.Mutex
	sent, failed map[network.Protocol]int
}

func newRequestCounts() *requestCounts {
	return &requestCounts{sent: make(map[network.Protocol]int), failed: make(map[network.Protocol]int)}
}

func (r *requestCounts) add(m map[network.Protocol]int, p network.Protocol) {
	r.mu.Lock()
	defer r.mu.Unlock()
	m[p]++
}

// get returns the number of requests sent on p.
func (r *requestCounts) get(p network.Protocol) int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.sent[p]
}

// failures returns the number of requests on p that failed.
func (r *requestCounts) failures(p network.Protocol) int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.failed[p]
}

// cluster is a set of started Nodes on one memnet hub.
type cluster struct {
	cfg     Config
	peers   []*memnet.Peer
	nodes   []*Node
	stopped map[int]bool // nodes closed by the test
	counts  *requestCounts
}

func testConfig(roots []hierarchy.Vector, replication int) Config {
	sched, err := hierarchy.NewSchedule(testAlpha1, testBeta0, testDepth)
	if err != nil {
		panic(err)
	}
	cfg := Config{
		Model:               "test-model",
		Dimension:           testDim,
		Schedule:            sched,
		Replication:         replication,
		AckTimeout:          2 * time.Second,
		RootPublishInterval: 10 * time.Millisecond,
		Logger:              slog.New(slog.DiscardHandler),
	}
	for _, r := range roots {
		cfg.Roots = append(cfg.Roots, hierarchy.Centroid{Vector: r, Count: 10})
	}
	return cfg
}

// newCluster joins every peer to the hub before starting any Node, so all
// replica sets are final from the first write.
func newCluster(t *testing.T, size int, cfg Config) *cluster {
	t.Helper()
	return newClusterWith(t, size, cfg, func(int, *Config) {})
}

// newClusterWith is newCluster with configure applied to node i's copy of
// cfg, for the peer-local parameters.
func newClusterWith(t *testing.T, size int, cfg Config, configure func(i int, cfg *Config)) *cluster {
	t.Helper()
	hub := memnet.NewHub()
	c := &cluster{cfg: cfg, stopped: make(map[int]bool), counts: newRequestCounts()}
	for range size {
		p := hub.Join()
		c.peers = append(c.peers, p)
		t.Cleanup(func() { _ = p.Close() })
	}
	for i, p := range c.peers {
		local := cfg
		configure(i, &local)
		n, err := New(countingNet{Peer: p, counts: c.counts}, local)
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		if err := n.Start(t.Context()); err != nil {
			t.Fatalf("Start: %v", err)
		}
		c.nodes = append(c.nodes, n)
		t.Cleanup(func() { _ = n.Close() })
	}
	return c
}

func (c *cluster) running() []int {
	var out []int
	for i := range c.nodes {
		if !c.stopped[i] {
			out = append(out, i)
		}
	}
	return out
}

// stop closes node i but leaves its peer in the hub, so locators still
// list it and requests to it fail: a departure the DHT has not noticed.
func (c *cluster) stop(i int) {
	_ = c.nodes[i].Close()
	c.stopped[i] = true
}

// leave closes node i and its peer, which leaves the hub: locators stop
// listing it and the next-closest peer joins every replica set it was in.
func (c *cluster) leave(i int) {
	c.stop(i)
	_ = c.peers[i].Close()
}

// indexAll indexes items concurrently, each from its origin.
func (c *cluster) indexAll(t *testing.T, items []item) {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), patience)
	defer cancel()
	var wg sync.WaitGroup
	sem := make(chan struct{}, 8)
	for _, it := range items {
		wg.Go(func() {
			sem <- struct{}{}
			defer func() { <-sem }()
			if _, err := c.nodes[it.origin].Index(ctx, it.cid, it.vec); err != nil {
				t.Errorf("Index(%s) at peer %d: %v", it.cid, it.origin, err)
			}
		})
	}
	wg.Wait()
	if t.Failed() {
		t.FailNow()
	}
}

// fingerprint summarises a hosted node's state for replica comparison.
type fingerprint struct {
	count             uint64
	radius            float64
	children, entries int
	childCounts       uint64
	origins           int
}

func fingerprintOf(h *hostedNode) fingerprint {
	h.mu.Lock()
	defer h.mu.Unlock()
	f := fingerprint{count: h.state.Count, radius: h.state.Radius, children: len(h.children), entries: len(h.entries)}
	for _, c := range h.children {
		f.childCounts += c.Centroid.Count
	}
	for _, e := range h.entries {
		f.origins += len(e.origins)
	}
	return f
}

// hosted returns, per key, the running nodes' copies of each hosted node.
func (c *cluster) hosted() map[hierarchy.Key][]*hostedNode {
	out := make(map[hierarchy.Key][]*hostedNode)
	for _, i := range c.running() {
		s := c.nodes[i].store
		s.mu.RLock()
		for k, h := range s.nodes {
			out[k] = append(out[k], h)
		}
		s.mu.RUnlock()
	}
	return out
}

// settled reports whether every running member of each node's replica set
// holds the same state for it, and every running peer's root view holds
// that state for every hosted root.
func (c *cluster) settled(t *testing.T) bool { return c.agree(t, true) }

// agree reports whether the running peers that hold each node hold the same
// state for it, and every running peer's root view holds that state for
// every hosted root. With everyReplica, every running member of the node's
// replica set must hold it too; after peers left, the members that took
// their places hold a node only once they pulled it.
func (c *cluster) agree(t *testing.T, everyReplica bool) bool {
	ask := c.peers[c.running()[0]]
	for key, copies := range c.hosted() {
		replicas, err := ask.ClosestPeers(t.Context(), key[:], c.cfg.Replication)
		if err != nil {
			t.Fatalf("ClosestPeers: %v", err)
		}
		live := 0
		for i, p := range c.peers {
			if slices.Contains(replicas, p.Self()) && !c.stopped[i] {
				live++
			}
		}
		if everyReplica && len(copies) != live {
			return false
		}
		want := fingerprintOf(copies[0])
		for _, h := range copies[1:] {
			if fingerprintOf(h) != want {
				return false
			}
		}
		if copies[0].ref.depth != 1 {
			continue
		}
		for _, i := range c.running() {
			got, ok := c.nodes[i].roots.get(key)
			if !ok || got.Count != want.count || got.Radius != want.radius {
				return false
			}
		}
	}
	return true
}

func (c *cluster) waitSettled(t *testing.T) {
	t.Helper()
	waitFor(t, "replicas and root views to converge", func() bool { return c.settled(t) })
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(patience)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

// search runs one query with a deadline.
func (c *cluster) search(t *testing.T, from int, q Query) SearchResult {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), patience)
	defer cancel()
	res, err := c.nodes[from].Search(ctx, q)
	if err != nil {
		t.Fatalf("Search: %v", err)
	}
	return res
}

// checkExact asserts that res is complete and equals want, with each CID's
// origins being exactly the peer that indexed it.
func (c *cluster) checkExact(t *testing.T, res SearchResult, want map[string]float64, items []item) {
	t.Helper()
	for _, problem := range c.inexactness(res, want, items) {
		t.Error(problem)
	}
}

// inexactness lists how res differs from a complete result equal to want,
// with each CID's origins being exactly the peer that indexed it; it is
// empty when res is exact.
func (c *cluster) inexactness(res SearchResult, want map[string]float64, items []item) []string {
	var problems []string
	if !res.Complete || res.FailedBranches != 0 {
		problems = append(problems, fmt.Sprintf("result incomplete: complete=%v failed=%d", res.Complete, res.FailedBranches))
	}
	origin := make(map[string]network.PeerID, len(items))
	for _, it := range items {
		origin[it.cid] = c.peers[it.origin].Self()
	}
	got := make(map[string]float64, len(res.Matches))
	for i, m := range res.Matches {
		got[m.CID] = m.Similarity
		if !slices.Equal(m.Origins, []network.PeerID{origin[m.CID]}) {
			problems = append(problems, fmt.Sprintf("%s: origins %v, want [%s]", m.CID, m.Origins, origin[m.CID]))
		}
		if i > 0 && m.Similarity > res.Matches[i-1].Similarity {
			problems = append(problems, fmt.Sprintf("matches not ranked: %v before %v", res.Matches[i-1].Similarity, m.Similarity))
		}
	}
	for cid, sim := range want {
		if g, ok := got[cid]; !ok {
			problems = append(problems, fmt.Sprintf("missing match %s (similarity %.4f)", cid, sim))
		} else if g != sim {
			problems = append(problems, fmt.Sprintf("%s: similarity %v, want %v", cid, g, sim))
		}
	}
	for cid := range got {
		if _, ok := want[cid]; !ok {
			problems = append(problems, fmt.Sprintf("unexpected match %s", cid))
		}
	}
	return problems
}

// get returns the local view's state of a depth-1 vector; tests use it to
// observe convergence.
func (v *rootView) get(key hierarchy.Key) (hierarchy.Centroid, bool) {
	v.mu.RLock()
	defer v.mu.RUnlock()
	c, ok := v.roots[key]
	return c, ok
}
