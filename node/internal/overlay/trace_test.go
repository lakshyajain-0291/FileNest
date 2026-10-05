package overlay

import (
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"maps"
	"math"
	"math/big"
	"regexp"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
	"github.com/lakshyajain-0291/FileNest/node/internal/network"
	"github.com/lakshyajain-0291/FileNest/node/internal/network/memnet"
)

// Attribute forms of docs/TRACING.md.
var (
	isKey    = isString(`^[0-9a-f]{64}$`) // tagging-vector (or dedup) key
	isQuery  = isString(`^[0-9a-f]{32}$`)
	isText   = isString(`.`) // CIDs, peers and error messages
	isAnyStr = isString(``)  // a peer ID or empty
	isProto  = isString(`^/filenest/[a-z-]+/1$`)
	isResult = isString(`^(local-hit|remote-hit|miss|lookup-failed)$`)
)

func isString(pattern string) func(any) bool {
	re := regexp.MustCompile(pattern)
	return func(v any) bool {
		s, ok := v.(string)
		return ok && re.MatchString(s)
	}
}

// isParent accepts the parent of a query.forward: a key, or empty at the
// client.
func isParent(v any) bool {
	return v == "" || isKey(v)
}

func isBool(v any) bool {
	_, ok := v.(bool)
	return ok
}

func isCount(v any) bool {
	f, ok := v.(float64)
	return ok && f >= 0 && f == math.Trunc(f)
}

func isMillis(v any) bool {
	f, ok := v.(float64)
	return ok && f >= 0
}

func isRadius(v any) bool {
	f, ok := v.(float64)
	return ok && f >= 0 && f <= math.Pi
}

func isCredit(v any) bool {
	s, ok := v.(string)
	if !ok {
		return false
	}
	_, err := parseCredit(s)
	return err == nil
}

// traceEvents mirrors the event tables of docs/TRACING.md: every event and
// the form of each of its attributes. The failed replica of
// replica.failover is "to" rather than the document's "peer", which every
// record already carries as the local peer ID.
var traceEvents = map[string]map[string]func(any) bool{
	"index.begin":   {"cid": isText, "root": isKey, "create": isBool},
	"index.apply":   {"cid": isText, "node": isKey, "depth": isCount, "create": isBool, "adopted": isBool, "from": isText},
	"index.forward": {"cid": isText, "node": isKey, "depth": isCount, "create": isBool, "to": isText, "attempts": isCount},
	"index.stored":  {"cid": isText, "node": isKey, "origin": isText},
	"index.done":    {"cid": isText, "leaf": isKey, "ms": isMillis},
	"index.fail":    {"cid": isText, "node": isKey, "depth": isCount, "err": isText},

	"query.begin":   {"query": isQuery, "explored": isCount, "total": isCount, "radius": isRadius},
	"query.eval":    {"query": isQuery, "node": isKey, "depth": isCount, "client": isText, "hosted": isBool, "explored": isCount, "total": isCount, "matches": isCount},
	"query.forward": {"query": isQuery, "parent": isParent, "node": isKey, "depth": isCount, "to": isAnyStr, "attempts": isCount, "ok": isBool},
	"query.result":  {"query": isQuery, "node": isKey, "from": isText, "matches": isCount, "credit": isCredit, "failed": isCount, "duplicate": isBool},
	"query.done":    {"query": isQuery, "complete": isBool, "failed": isCount, "results": isCount, "ms": isMillis},

	"replica.failover": {"proto": isProto, "key": isKey, "to": isText, "attempt": isCount, "err": isText},
	"sync.send":        {"node": isKey, "depth": isCount, "to": isText, "ok": isBool},
	"sync.apply":       {"node": isKey, "depth": isCount, "from": isText},
	"node.pull":        {"node": isKey, "depth": isCount, "found": isBool, "from": isCount, "children": isCount, "entries": isCount, "ms": isMillis},

	"root.publish": {"root": isKey, "count": isCount},
	"root.merge":   {"root": isKey, "from": isText, "accepted": isBool},
	"dedup.check":  {"cid": isText, "result": isResult},
	"dedup.origin": {"cid": isText, "leaf": isKey, "origin": isText},
}

// record is one parsed trace record.
type record map[string]any

func (r record) str(k string) string {
	s, _ := r[k].(string)
	return s
}

func (r record) num(k string) int {
	f, _ := r[k].(float64)
	return int(f)
}

func (r record) flag(k string) bool {
	b, _ := r[k].(bool)
	return b
}

// traceLog is one node's trace: its JSON handler appends records while the
// test reads them.
type traceLog struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (l *traceLog) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.buf.Write(p)
}

func (l *traceLog) logger() *slog.Logger {
	return slog.New(slog.NewJSONHandler(l, nil))
}

// records parses the records written so far, in emission order.
func (l *traceLog) records(t *testing.T) []record {
	t.Helper()
	l.mu.Lock()
	data := slices.Clone(l.buf.Bytes())
	l.mu.Unlock()
	var out []record
	for line := range bytes.Lines(data) {
		var r record
		if err := json.Unmarshal(line, &r); err != nil {
			t.Fatalf("trace record %q: %v", line, err)
		}
		out = append(out, r)
	}
	return out
}

// checkRecords asserts that every record is an event of docs/TRACING.md
// with exactly its attributes, well formed, besides time, level, msg and
// peer, the ID of the node that emitted it.
func checkRecords(t *testing.T, recs []record, peer network.PeerID) {
	t.Helper()
	for _, r := range recs {
		msg := r.str("msg")
		attrs, ok := traceEvents[msg]
		if !ok {
			t.Errorf("unknown event: %v", r)
			continue
		}
		if r.str("peer") != string(peer) || r.str("level") != "INFO" || r.str("time") == "" {
			t.Errorf("%s: peer %q, level %q, time %q; want peer %s at INFO", msg, r["peer"], r["level"], r["time"], peer)
		}
		for k, v := range r {
			switch k {
			case "time", "level", "msg", "peer":
				continue
			}
			if valid, ok := attrs[k]; !ok {
				t.Errorf("%s: unlisted attribute %s", msg, k)
			} else if !valid(v) {
				t.Errorf("%s: malformed %s = %#v", msg, k, v)
			}
		}
		for k := range attrs {
			if _, ok := r[k]; !ok {
				t.Errorf("%s: missing attribute %s in %v", msg, k, r)
			}
		}
	}
}

// filter returns the records of event msg that satisfy keep (nil keeps all).
func filter(recs []record, msg string, keep func(record) bool) []record {
	var out []record
	for _, r := range recs {
		if r.str("msg") == msg && (keep == nil || keep(r)) {
			out = append(out, r)
		}
	}
	return out
}

// tracedCluster is a cluster whose node i traces to logs[i].
type tracedCluster struct {
	*cluster
	logs []*traceLog
}

// newTracedCluster starts a cluster with tracing on and, once the nodes are
// closed, checks every record they emitted against traceEvents.
func newTracedCluster(t *testing.T, size int, cfg Config) *tracedCluster {
	t.Helper()
	c := &tracedCluster{logs: make([]*traceLog, size)}
	for i := range c.logs {
		c.logs[i] = &traceLog{}
	}
	t.Cleanup(func() { // registered first, so it runs after the nodes closed
		for i, l := range c.logs {
			checkRecords(t, l.records(t), c.peers[i].Self())
		}
	})
	c.cluster = newClusterWith(t, size, cfg, func(i int, cfg *Config) { cfg.Trace = c.logs[i].logger() })
	return c
}

func (c *tracedCluster) peer(i int) string { return string(c.peers[i].Self()) }

// records returns every node's records, node by node.
func (c *tracedCluster) records(t *testing.T) []record {
	t.Helper()
	var out []record
	for _, l := range c.logs {
		out = append(out, l.records(t)...)
	}
	return out
}

// replicaSet returns R(key) as peer-ID strings.
func (c *tracedCluster) replicaSet(t *testing.T, key string) []string {
	t.Helper()
	k, err := hex.DecodeString(key)
	if err != nil {
		t.Fatalf("key %q: %v", key, err)
	}
	set, err := c.peers[0].ClosestPeers(t.Context(), k, c.cfg.Replication)
	if err != nil {
		t.Fatalf("ClosestPeers: %v", err)
	}
	return peerStrings(set)
}

// eventually waits until check passes and fails with its last error if it
// does not within patience. Trace records follow acknowledgments, so some
// are emitted after the operation that caused them has returned.
func eventually(t *testing.T, check func() error) {
	t.Helper()
	deadline := time.Now().Add(patience)
	for {
		err := check()
		if err == nil {
			return
		}
		if time.Now().After(deadline) {
			t.Fatal(err)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

// indexTrace checks the trace of one insertion and returns its index.apply
// records ordered by depth: one index.begin at the origin naming the root,
// one index.apply per depth, each received from the peer that applied the
// depth above (the origin for the root), one index.forward per routing
// step naming the node applied next and the replica that applied it, then
// index.stored at the leaf and index.done at the origin.
func (c *tracedCluster) indexTrace(recs []record, it item, leaf hierarchy.Key) ([]record, error) {
	ofCID := func(r record) bool { return r.str("cid") == it.cid }
	begins, applies, forwards := filter(recs, "index.begin", ofCID), filter(recs, "index.apply", ofCID), filter(recs, "index.forward", ofCID)
	stored, done, fails := filter(recs, "index.stored", ofCID), filter(recs, "index.done", ofCID), filter(recs, "index.fail", ofCID)
	if len(begins) != 1 || len(applies) != testDepth || len(forwards) != testDepth-1 ||
		len(stored) != 1 || len(done) != 1 || len(fails) != 0 {
		return nil, fmt.Errorf("%s: %d begin, %d apply, %d forward, %d stored, %d done, %d fail; want 1, %d, %d, 1, 1, 0",
			it.cid, len(begins), len(applies), len(forwards), len(stored), len(done), len(fails), testDepth, testDepth-1)
	}
	byDepth := func(a, b record) int { return a.num("depth") - b.num("depth") }
	slices.SortFunc(applies, byDepth)
	slices.SortFunc(forwards, byDepth)

	origin := c.peer(it.origin)
	if begins[0].str("peer") != origin || done[0].str("peer") != origin || done[0].str("leaf") != leaf.String() {
		return nil, fmt.Errorf("%s: begin %v, done %v; want both at origin %s, leaf %s", it.cid, begins[0], done[0], origin, leaf)
	}
	from, node, create := origin, begins[0].str("root"), begins[0].flag("create")
	for d, a := range applies {
		if a.num("depth") != d+1 || a.str("node") != node || a.str("from") != from || a.flag("create") != create {
			return nil, fmt.Errorf("%s: apply %v; want depth %d, node %s, from %s, create %v", it.cid, a, d+1, node, from, create)
		}
		if d == testDepth-1 {
			break
		}
		f := forwards[d]
		if f.num("depth") != d+2 || f.str("peer") != a.str("peer") || f.str("to") != applies[d+1].str("peer") || f.num("attempts") != 1 {
			return nil, fmt.Errorf("%s: forward %v after apply %v; want depth %d from %s to %s in 1 attempt",
				it.cid, f, a, d+2, a.str("peer"), applies[d+1].str("peer"))
		}
		from, node, create = a.str("peer"), f.str("node"), f.flag("create")
	}
	leafApply, s := applies[testDepth-1], stored[0]
	if leafApply.str("node") != leaf.String() || s.str("peer") != leafApply.str("peer") ||
		s.str("node") != leaf.String() || s.str("origin") != origin {
		return nil, fmt.Errorf("%s: stored %v after apply %v; want leaf %s from origin %s", it.cid, s, leafApply, leaf, origin)
	}
	return applies, nil
}

// syncTrace checks that the peer that applied each of applies sent SYNC to
// the other members of the node's replica set, each of which applied it.
func (c *tracedCluster) syncTrace(t *testing.T, recs []record, applies []record) error {
	t.Helper()
	for _, a := range applies {
		node, applier, depth := a.str("node"), a.str("peer"), a.num("depth")
		var want []string
		for _, p := range c.replicaSet(t, node) {
			if p != applier {
				want = append(want, p)
			}
		}
		var to, from []string
		for _, s := range filter(recs, "sync.send", func(r record) bool { return r.str("node") == node }) {
			if s.str("peer") != applier || s.num("depth") != depth || !s.flag("ok") {
				return fmt.Errorf("sync.send %v; want from %s at depth %d, ok", s, applier, depth)
			}
			to = append(to, s.str("to"))
		}
		for _, s := range filter(recs, "sync.apply", func(r record) bool { return r.str("node") == node }) {
			if s.str("from") != applier || s.num("depth") != depth {
				return fmt.Errorf("sync.apply %v; want from %s at depth %d", s, applier, depth)
			}
			from = append(from, s.str("peer"))
		}
		slices.Sort(want)
		slices.Sort(to)
		slices.Sort(from)
		if !slices.Equal(to, want) || !slices.Equal(from, want) {
			return fmt.Errorf("node %s applied at %s: SYNC sent to %v, applied at %v; want %v", node, applier, to, from, want)
		}
	}
	return nil
}

// TestTraceIndex follows two insertions through the trace of a k_r = 3
// network: the first under a genesis root, whose state the root's replica
// adopts, and one far from every root, which creates a node at every depth.
func TestTraceIndex(t *testing.T) {
	const peers, replication = 8, 3
	corp := newCorpus(11, peers, 4, 2)
	c := newTracedCluster(t, peers, testConfig(corp.roots, replication))

	var far hierarchy.Vector
	for far == nil || slices.ContainsFunc(corp.roots, func(r hierarchy.Vector) bool {
		return hierarchy.Angle(far, r) <= testAlpha1
	}) {
		far = randomUnit(corp.r, testDim)
	}
	cases := []struct {
		it      item
		create  []bool // per depth
		adopted []bool
	}{
		{corp.add(1, []int{0})[0], []bool{false, true, true}, []bool{true, false, false}},
		{item{cid: "cid-far", vec: far, origin: 1}, []bool{true, true, true}, []bool{false, false, false}},
	}
	for _, tc := range cases {
		ctx, cancel := context.WithTimeout(t.Context(), patience)
		leaf, err := c.nodes[tc.it.origin].Index(ctx, tc.it.cid, tc.it.vec)
		cancel()
		if err != nil {
			t.Fatalf("Index(%s): %v", tc.it.cid, err)
		}
		var applies []record
		eventually(t, func() error {
			recs := c.records(t)
			var err error
			if applies, err = c.indexTrace(recs, tc.it, leaf); err != nil {
				return err
			}
			return c.syncTrace(t, recs, applies)
		})
		for d, a := range applies {
			if a.flag("create") != tc.create[d] || a.flag("adopted") != tc.adopted[d] {
				t.Errorf("%s at depth %d: create %v, adopted %v; want %v, %v",
					tc.it.cid, d+1, a.flag("create"), a.flag("adopted"), tc.create[d], tc.adopted[d])
			}
		}
	}

	// The origin gossips a root it creates at once, before any write to it.
	root := hierarchy.DeriveKey(far, 1).String()
	created := filter(c.records(t), "root.publish", func(r record) bool {
		return r.str("peer") == c.peer(1) && r.str("root") == root && r.num("count") == 1
	})
	if len(created) == 0 {
		t.Errorf("origin did not trace the gossip of root %s", root)
	}
}

// TestTraceRoots checks the depth-1 view's events: the snapshots merged at
// start, and the publication of a root after a write, merged by every
// other peer.
func TestTraceRoots(t *testing.T) {
	const peers = 6
	corp := newCorpus(12, peers, 4, 2)
	c := newTracedCluster(t, peers, testConfig(corp.roots, 2))

	// The last node started merged the views of rootSnapshotPeers running
	// peers, all genesis: nothing new.
	last := c.peer(peers - 1)
	froms := make(map[string]bool)
	snapshot := filter(c.records(t), "root.merge", func(r record) bool { return r.str("peer") == last })
	for _, r := range snapshot {
		froms[r.str("from")] = true
		if r.flag("accepted") || r.str("from") == last {
			t.Errorf("snapshot merge %v; want a rejected root from another peer", r)
		}
	}
	if len(snapshot) != rootSnapshotPeers*len(corp.roots) || len(froms) != rootSnapshotPeers {
		t.Errorf("%d snapshot merges from %d peers; want %d from %d",
			len(snapshot), len(froms), rootSnapshotPeers*len(corp.roots), rootSnapshotPeers)
	}

	it := corp.add(1, []int{0})[0]
	if _, err := c.nodes[0].Index(t.Context(), it.cid, it.vec); err != nil {
		t.Fatalf("Index: %v", err)
	}
	eventually(t, func() error {
		recs := c.records(t)
		applies := filter(recs, "index.apply", func(r record) bool { return r.str("cid") == it.cid && r.num("depth") == 1 })
		if len(applies) != 1 {
			return fmt.Errorf("%d depth-1 applies, want 1", len(applies))
		}
		root, publisher := applies[0].str("node"), applies[0].str("peer")
		ofRoot := func(r record) bool { return r.str("root") == root }
		// Genesis roots have count 10; the write is the eleventh.
		pubs := filter(recs, "root.publish", ofRoot)
		if len(pubs) != 1 || pubs[0].str("peer") != publisher || pubs[0].num("count") != 11 {
			return fmt.Errorf("root.publish %v; want one by %s with count 11", pubs, publisher)
		}
		for i := range c.nodes {
			if p := c.peer(i); p != publisher {
				merged := filter(recs, "root.merge", func(r record) bool {
					return ofRoot(r) && r.str("peer") == p && r.flag("accepted")
				})
				if len(merged) != 1 || merged[0].str("from") != publisher {
					return fmt.Errorf("peer %s accepted %v; want the update of %s once", p, merged, publisher)
				}
			}
		}
		return nil
	})
}

// searchTrace checks the trace of the search with the given ID, issued by
// client with result res: one query.begin and query.done at the client,
// every acknowledged QUERY evaluated once by the replica that acknowledged
// it, as many forwards from every evaluation as children it explored, a
// RESULT from every evaluation that forwarded nothing, and their credit
// summing to 1 when the search is complete.
func (c *tracedCluster) searchTrace(recs []record, id, client string, res SearchResult) error {
	ofQuery := func(r record) bool { return r.str("query") == id }
	begins, dones := filter(recs, "query.begin", ofQuery), filter(recs, "query.done", ofQuery)
	evals, forwards, results := filter(recs, "query.eval", ofQuery), filter(recs, "query.forward", ofQuery), filter(recs, "query.result", ofQuery)
	if len(begins) != 1 || len(dones) != 1 || begins[0].str("peer") != client || dones[0].str("peer") != client {
		return fmt.Errorf("query %s: begin %v, done %v; want one each at %s", id, begins, dones, client)
	}
	if d := dones[0]; d.flag("complete") != res.Complete || d.num("failed") != res.FailedBranches || d.num("results") != len(res.Matches) {
		return fmt.Errorf("query %s: done %v; want %d results, complete %v, failed %d",
			id, d, len(res.Matches), res.Complete, res.FailedBranches)
	}

	type hop struct {
		peer, node string
		depth      int
	}
	evaluated := make(map[hop]bool)
	for _, e := range evals {
		evaluated[hop{e.str("peer"), e.str("node"), e.num("depth")}] = true
	}
	pending := make(map[hop]int)
	for _, f := range forwards {
		if d := f.num("depth"); d == 1 {
			if f.str("parent") != "" || f.str("peer") != client {
				return fmt.Errorf("query %s: root forward %v; want it from the client with no parent", id, f)
			}
		} else if !evaluated[hop{f.str("peer"), f.str("parent"), d - 1}] {
			return fmt.Errorf("query %s: forward %v names a parent its peer did not evaluate at depth %d", id, f, d-1)
		}
		if !f.flag("ok") || f.num("attempts") != 1 {
			return fmt.Errorf("query %s: forward %v; want acknowledged at the first attempt", id, f)
		}
		pending[hop{f.str("to"), f.str("node"), f.num("depth")}]++
	}
	for _, e := range evals {
		if e.str("client") != client || !e.flag("hosted") {
			return fmt.Errorf("query %s: eval %v; want a hosted node of client %s", id, e, client)
		}
		pending[hop{e.str("peer"), e.str("node"), e.num("depth")}]--
	}
	for h, k := range pending {
		if k != 0 {
			return fmt.Errorf("query %s: %+v forwarded %d more times than evaluated", id, h, k)
		}
	}

	// Explored children, by evaluating peer and depth (the client at 0),
	// minus the forwards they caused.
	type level struct {
		peer  string
		depth int
	}
	unsent := map[level]int{{client, 0}: begins[0].num("explored")}
	leaves, leafMatches := 0, 0
	for _, e := range evals {
		unsent[level{e.str("peer"), e.num("depth")}] += e.num("explored")
		if e.num("explored") == 0 {
			leaves++
		}
		leafMatches += e.num("matches")
	}
	for _, f := range forwards {
		unsent[level{f.str("peer"), f.num("depth") - 1}]--
	}
	for l, k := range unsent {
		if k != 0 {
			return fmt.Errorf("query %s: %+v explored %d more children than it forwarded to", id, l, k)
		}
	}

	credit, matches := new(big.Rat), 0
	for _, r := range results {
		share, err := parseCredit(r.str("credit"))
		if err != nil || r.str("peer") != client || r.num("failed") != 0 {
			return fmt.Errorf("query %s: result %v; want a valid credit at %s, no failure", id, r, client)
		}
		credit.Add(credit, share)
		matches += r.num("matches")
	}
	if len(results) != leaves || matches != leafMatches || matches != len(res.Matches) {
		return fmt.Errorf("query %s: %d results with %d matches; want %d (evaluations that forwarded nothing) with %d",
			id, len(results), matches, leaves, len(res.Matches))
	}
	if begins[0].num("explored") > 0 && res.Complete && credit.Cmp(big.NewRat(1, 1)) != 0 {
		return fmt.Errorf("query %s: complete, but the RESULTs returned credit %s", id, credit.RatString())
	}
	return nil
}

// TestTraceSearch reconstructs searches of a settled network from the
// trace.
func TestTraceSearch(t *testing.T) {
	const peers = 10
	corp := newCorpus(13, peers, 4, 4)
	c := newTracedCluster(t, peers, testConfig(corp.roots, 2))
	c.indexAll(t, corp.add(150, allPeers(peers)))
	c.waitSettled(t)

	probes := corp.probes(12, allPeers(peers))
	// A random direction typically explores no root at all.
	probes = append(probes, probe{vec: randomUnit(corp.r, testDim), theta: math.Cos(10 * deg), from: 0})
	seen := make(map[string]bool)
	for _, p := range probes {
		res := c.search(t, p.from, Query{Embedding: p.vec, Threshold: &p.theta})
		if !res.Complete {
			t.Fatalf("search incomplete: %+v", res)
		}
		client := c.peer(p.from)
		var id string
		for _, b := range filter(c.records(t), "query.begin", func(r record) bool { return r.str("peer") == client }) {
			if q := b.str("query"); !seen[q] {
				id, seen[q] = q, true
			}
		}
		eventually(t, func() error { return c.searchTrace(c.records(t), id, client, res) })
	}
}

// TestTraceFailover stops the primary replica of a root: the origin's INDEX
// fails over from it to the next replica, which applies the write and
// fails to SYNC it back.
func TestTraceFailover(t *testing.T) {
	const peers, replication = 8, 3
	corp := newCorpus(14, peers, 4, 2)
	c := newTracedCluster(t, peers, testConfig(corp.roots, replication))

	root := hierarchy.DeriveKey(corp.roots[0], 1).String()
	set := c.replicaSet(t, root)
	primary := slices.IndexFunc(c.peers, func(p *memnet.Peer) bool { return string(p.Self()) == set[0] })
	origin := (primary + 1) % peers
	c.stop(primary)

	// A root's own vector is assigned to it.
	ctx, cancel := context.WithTimeout(t.Context(), patience)
	defer cancel()
	if _, err := c.nodes[origin].Index(ctx, "cid-failover", corp.roots[0]); err != nil {
		t.Fatalf("Index: %v", err)
	}
	eventually(t, func() error {
		recs := c.records(t)
		failovers := filter(recs, "replica.failover", func(r record) bool {
			return r.str("peer") == c.peer(origin) && r.str("key") == root
		})
		if len(failovers) != 1 {
			return fmt.Errorf("%d failovers at the origin for root %s, want 1", len(failovers), root)
		}
		if f := failovers[0]; f.str("proto") != string(ProtoIndex) || f.str("to") != set[0] || f.num("attempt") != 1 {
			return fmt.Errorf("failover %v; want INDEX to %s at attempt 1", f, set[0])
		}
		applies := filter(recs, "index.apply", func(r record) bool { return r.str("node") == root })
		if len(applies) != 1 || applies[0].str("peer") != set[1] || !applies[0].flag("adopted") {
			return fmt.Errorf("root applies %v; want one at %s, adopting genesis state", applies, set[1])
		}
		ok := make(map[string]bool)
		for _, s := range filter(recs, "sync.send", func(r record) bool { return r.str("node") == root }) {
			ok[s.str("to")] = s.flag("ok")
		}
		if want := map[string]bool{set[0]: false, set[2]: true}; !maps.Equal(ok, want) {
			return fmt.Errorf("SYNC of the root: %v; want %v", ok, want)
		}
		return nil
	})
}

// TestTraceReplicaAttempts checks replica.failover on single deliveries:
// every failed attempt followed by another is traced, the last one is not,
// and the delivery reports the acknowledging replica and the attempts made.
func TestTraceReplicaAttempts(t *testing.T) {
	hub := memnet.NewHub()
	sender, refusing1, refusing2, healthy := hub.Join(), hub.Join(), hub.Join(), hub.Join()
	for _, p := range []*memnet.Peer{sender, refusing1, refusing2, healthy} {
		t.Cleanup(func() { _ = p.Close() })
	}
	for _, p := range []*memnet.Peer{refusing1, refusing2} {
		p.Handle(ProtoIndex, func(context.Context, network.PeerID, []byte) ([]byte, error) {
			return nil, errors.New("not hosted")
		})
	}
	healthy.Handle(ProtoIndex, func(context.Context, network.PeerID, []byte) ([]byte, error) {
		return []byte("ack"), nil
	})
	var out traceLog
	rs := replicaSet{net: sender, timeout: patience, trace: newTrace(out.logger(), sender.Self())}
	key := dedupKey("cid")
	refusing := []network.PeerID{refusing1.Self(), refusing2.Self()}

	d, err := rs.first(t.Context(), key, append(slices.Clone(refusing), healthy.Self()), ProtoIndex, nil)
	if err != nil || d.to != healthy.Self() || d.attempts != 3 || string(d.resp) != "ack" {
		t.Errorf("first = %+v, %v; want ack from %s at attempt 3", d, err, healthy.Self())
	}
	d, err = rs.first(t.Context(), key, refusing, ProtoIndex, nil)
	if err == nil || d.to != "" || d.attempts != 2 {
		t.Errorf("first = %+v, %v; want failure after 2 attempts", d, err)
	}

	recs := out.records(t)
	checkRecords(t, recs, sender.Self())
	var got []string
	for _, r := range recs {
		if r.str("proto") != string(ProtoIndex) || r.str("key") != hex.EncodeToString(key) {
			t.Errorf("failover %v; want INDEX for key %x", r, key)
		}
		got = append(got, fmt.Sprintf("%s#%d", r.str("to"), r.num("attempt")))
	}
	want := []string{
		fmt.Sprintf("%s#1", refusing1.Self()), fmt.Sprintf("%s#2", refusing2.Self()), // before the ack
		fmt.Sprintf("%s#1", refusing1.Self()), // not the last attempt
	}
	if !slices.Equal(got, want) {
		t.Errorf("failovers %v, want %v", got, want)
	}
}

// TestTraceDeduplicate checks dedup.check for each way Deduplicate resolves
// a CID, and dedup.origin at the leaf that registers a second origin.
func TestTraceDeduplicate(t *testing.T) {
	const peers, a, b = 6, 0, 1
	corp := newCorpus(15, peers, 4, 2)
	c := newTracedCluster(t, peers, testConfig(corp.roots, 2))
	ctx := t.Context()
	e := corp.add(1, []int{a})[0]
	leaf, err := c.nodes[a].Index(ctx, e.cid, e.vec)
	if err != nil {
		t.Fatalf("Index: %v", err)
	}

	check := func(at int, cid string, want dedupResult) {
		t.Helper()
		before := len(filter(c.logs[at].records(t), "dedup.check", nil))
		if _, err := c.nodes[at].Deduplicate(ctx, cid); err != nil {
			t.Fatalf("Deduplicate(%s) at peer %d: %v", cid, at, err)
		}
		checks := filter(c.logs[at].records(t), "dedup.check", nil)
		if len(checks) != before+1 {
			t.Fatalf("Deduplicate(%s) at peer %d traced %d checks, want 1", cid, at, len(checks)-before)
		}
		if r := checks[before]; r.str("cid") != cid || r.str("result") != string(want) {
			t.Errorf("Deduplicate(%s) at peer %d: %v; want result %s", cid, at, r, want)
		}
	}
	check(b, e.cid, dedupRemoteHit) // registers B at the leaf
	check(a, e.cid, dedupLocalHit)  // A indexed it
	check(b, e.cid, dedupLocalHit)  // B learned it
	check(b, "cid-unknown", dedupMiss)

	origins := filter(c.records(t), "dedup.origin", nil)
	if len(origins) != 1 {
		t.Fatalf("%d dedup.origin records, want 1", len(origins))
	}
	if r := origins[0]; r.str("cid") != e.cid || r.str("leaf") != leaf.String() || r.str("origin") != c.peer(b) ||
		!slices.Contains(c.replicaSet(t, leaf.String()), r.str("peer")) {
		t.Errorf("dedup.origin %v; want origin %s added to %s at a replica of leaf %s", r, c.peer(b), e.cid, leaf)
	}

	// With the dedup key's replica set gone, the lookup fails.
	lost := "cid-lost"
	set := c.replicaSet(t, hex.EncodeToString(dedupKey(lost)))
	asker := slices.IndexFunc(c.peers, func(p *memnet.Peer) bool { return !slices.Contains(set, string(p.Self())) })
	for i, p := range c.peers {
		if slices.Contains(set, string(p.Self())) {
			c.stop(i)
		}
	}
	check(asker, lost, dedupLookupFailed)
}

// TestTraceDisabled checks that a node without Config.Trace traces nothing,
// not even to the default logger, through every operation.
func TestTraceDisabled(t *testing.T) {
	var out traceLog
	prev := slog.Default()
	slog.SetDefault(out.logger())
	t.Cleanup(func() { slog.SetDefault(prev) })

	const peers = 4
	corp := newCorpus(16, peers, 4, 2)
	c := newCluster(t, peers, testConfig(corp.roots, 2))
	items := corp.add(20, allPeers(peers))
	c.indexAll(t, items)
	for _, p := range corp.probes(4, allPeers(peers)) {
		c.search(t, p.from, Query{Embedding: p.vec, Threshold: &p.theta})
	}
	if _, err := c.nodes[1].Deduplicate(t.Context(), items[0].cid); err != nil {
		t.Fatalf("Deduplicate: %v", err)
	}
	c.waitSettled(t)

	for i, n := range c.nodes {
		if n.trace != nil || n.replicas.trace != nil {
			t.Errorf("node %d has a trace logger", i)
		}
	}
	if recs := out.records(t); len(recs) != 0 {
		t.Errorf("%d records reached the default logger, first %v", len(recs), recs[0])
	}
}
