package overlay

import (
	"context"
	"crypto/rand"
	"math/big"
	"sync"
	"time"

	"google.golang.org/protobuf/proto"

	wirev1 "github.com/lakshyajain-0291/FileNest/node/gen/filenest/api/wire/v1"
	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
	"github.com/lakshyajain-0291/FileNest/node/internal/network"
)

// search implements Search (paper Sections 4.7 and 5.3): the pruning test
// over the local root view, QUERY to every passing root, then collection of
// the RESULTs until the credit handed out has come back.
func (n *Node) search(ctx context.Context, q Query) (res SearchResult, err error) {
	beta, shrink, err := n.searchParameters(q)
	if err != nil {
		return SearchResult{}, err
	}
	if !n.life.running() {
		return SearchResult{}, errNotRunning
	}

	b := branch{
		client:    n.net.Self(),
		embedding: q.Embedding,
		beta:      beta,
		shrink:    shrink,
		credit:    big.NewRat(1, 1),
	}
	// Drawn before the pruning test so that a search exploring no root is
	// traced under an ID too.
	rand.Read(b.id[:]) // never fails (crypto/rand)
	roots := n.roots.candidates()
	var active []hierarchy.Candidate
	for _, c := range roots {
		if hierarchy.Explore(q.Embedding, beta, shrink[0], c.Centroid) {
			active = append(active, c)
		}
	}
	if n.trace != nil {
		start := time.Now()
		n.trace.InfoContext(ctx, "query.begin", "query", b.id.String(), "explored", len(active), "total", len(roots), "radius", beta)
		defer func() {
			n.trace.InfoContext(ctx, "query.done", "query", b.id.String(), "complete", res.Complete, "failed", res.FailedBranches,
				"results", len(res.Matches), "ms", millis(time.Since(start)))
		}()
	}
	if len(active) == 0 {
		return SearchResult{Complete: true}, nil
	}

	col := newCollector()
	n.queries.add(b.id, col)
	defer n.queries.remove(b.id)

	if share, failed := n.forward(ctx, b, 1, active); failed > 0 {
		// The client's own accounting of unreachable roots; no node has the
		// zero key, a SHA-256 digest.
		if _, err := col.deliver(hierarchy.Key{}, times(share, failed), nil, failed); err != nil {
			n.log.Debug("overlay: account unreachable roots", "err", err)
		}
	}
	select {
	case <-col.done():
	case <-ctx.Done():
	}
	return col.result(q.Limit), nil
}

// searchParameters validates q and resolves its defaults: the match radius
// beta_q (beta0 without a threshold) and lambda_1..lambda_D.
func (n *Node) searchParameters(q Query) (beta float64, shrink []float64, err error) {
	if err := hierarchy.Validate(q.Embedding, n.cfg.Dimension); err != nil {
		return 0, nil, invalidf("%v", err)
	}
	if q.Limit < 0 {
		return 0, nil, invalidf("limit %d, want >= 0", q.Limit)
	}
	beta = n.cfg.Schedule.Beta0()
	if q.Threshold != nil {
		if beta, err = hierarchy.MatchRadius(*q.Threshold); err != nil {
			return 0, nil, invalidf("%v", err)
		}
	}
	shrink = n.cfg.Shrink
	if len(q.Shrink) > 0 {
		if shrink, err = shrinkFactors(q.Shrink, n.codec.depth); err != nil {
			return 0, nil, err
		}
	}
	return beta, shrink, nil
}

// forward sends b to the replica sets of the active vectors at depth d, in
// read order and concurrently, each with an equal share of b's credit. It
// returns the share and the number of vectors no replica acknowledged.
func (n *Node) forward(ctx context.Context, b branch, d int, active []hierarchy.Candidate) (share *big.Rat, failed int) {
	share = split(b.credit, len(active))
	b.credit = share
	// b still names the node being evaluated (none at the client, d = 1);
	// traces record it so a query's fan-out tree can be rebuilt exactly.
	parent := ""
	if d > 1 {
		parent = b.target.key.String()
	}
	var (
		wg   sync.WaitGroup
		mu   sync.Mutex
		lost int
	)
	for _, c := range active {
		b.target = ref{key: c.Key, depth: d}
		b.expect = c.Centroid.Count
		payload, err := proto.Marshal(b.wire())
		wg.Go(func() {
			var del delivery
			if err == nil {
				del, err = n.replicas.read(ctx, c.Key[:], ProtoQuery, payload)
			}
			if n.trace != nil {
				n.trace.Info("query.forward", "query", b.id.String(), "parent", parent, "node", c.Key.String(),
					"depth", d, "to", string(del.to), "attempts", del.attempts, "ok", err == nil)
			}
			if err != nil {
				n.log.Debug("overlay: forward query", "node", c.Key, "err", err)
				mu.Lock()
				lost++
				mu.Unlock()
			}
		})
	}
	wg.Wait()
	return share, lost
}

// split returns credit/k, the share of each of k forwarded branches.
func split(credit *big.Rat, k int) *big.Rat {
	return new(big.Rat).Quo(credit, big.NewRat(int64(k), 1))
}

// times returns share*k, the credit of k branches of one split.
func times(share *big.Rat, k int) *big.Rat {
	return new(big.Rat).Mul(share, big.NewRat(int64(k), 1))
}

// handleQuery serves ProtoQuery: it acknowledges and evaluates the branch
// asynchronously, because the answer travels to the client in RESULTs.
func (n *Node) handleQuery(_ context.Context, _ network.PeerID, payload []byte) ([]byte, error) {
	var req wirev1.QueryRequest
	if err := unmarshal(payload, &req); err != nil {
		return nil, err
	}
	b, err := n.codec.queryRequest(&req)
	if err != nil {
		return nil, err
	}
	if !n.life.spawn(func(ctx context.Context) { n.evaluate(ctx, b) }) {
		return nil, errNotRunning
	}
	return nil, nil
}

// evaluate processes one branch at this peer. A node it holds no state for
// is first pulled from the other replicas; if none holds it either, it is
// an empty subtree (a genesis root nothing was indexed under). A leaf
// answers with its matches, and a routing node forwards to the children
// that pass the pruning test with lambda_{d+1}. Whatever credit is not
// forwarded goes back to the client, so only leaves and dead ends reply.
func (n *Node) evaluate(ctx context.Context, b branch) {
	h := n.store.get(b.target.key)
	if h == nil {
		n.pull(ctx, b.target)
		h = n.store.get(b.target.key)
	}
	if h == nil || h.ref.depth != b.target.depth {
		// No replica holds the node. Only a genesis root nothing was ever
		// indexed under is a legitimately empty subtree. Any other node
		// exists because content was routed into it (its parent lists it,
		// or the root view shows its count grew), so its state was lost
		// with its replicas: the branch failed, and the search must not
		// report itself complete.
		n.traceEval(b, false, 0, 0, 0)
		lost := 0
		if b.target.depth > 1 || n.roots.indexedUnder(b.target.key) {
			lost = 1
		}
		n.reply(ctx, b, nil, b.credit, lost)
		return
	}
	// A replica that holds the node but fewer assignments than its parent
	// recorded missed a SYNC, so its children or entries may lack the ones
	// that arrived since: answering from it would be a silent miss. Pull
	// the newer state from the other replicas; if none has it, the branch
	// failed and the search must not report itself complete.
	if behind(h, b.expect) {
		n.pull(ctx, b.target)
		if h = n.store.get(b.target.key); h == nil || behind(h, b.expect) {
			n.traceEval(b, false, 0, 0, 0)
			n.reply(ctx, b, nil, b.credit, 1)
			return
		}
	}
	d := h.ref.depth
	h.mu.Lock()
	if d == n.codec.depth {
		matches := h.matches(b.embedding, b.beta)
		h.mu.Unlock()
		n.traceEval(b, true, 0, 0, len(matches))
		n.reply(ctx, b, matches, b.credit, 0)
		return
	}
	active := h.explore(b.embedding, b.beta, b.shrink[d]) // lambda_{d+1}
	children := len(h.children)
	h.mu.Unlock()
	n.traceEval(b, true, len(active), children, 0)

	if len(active) == 0 {
		n.reply(ctx, b, nil, b.credit, 0)
		return
	}
	if share, failed := n.forward(ctx, b, d+1, active); failed > 0 {
		n.reply(ctx, b, nil, times(share, failed), failed)
	}
}

// traceEval records how this peer evaluated branch b: whether it hosts the
// target node, how many of its children (total) passed the pruning test
// (explored), and at a leaf how many entries matched.
func (n *Node) traceEval(b branch, hosted bool, explored, total, matches int) {
	if n.trace != nil {
		n.trace.Info("query.eval", "query", b.id.String(), "node", b.target.key.String(), "depth", b.target.depth,
			"client", string(b.client), "hosted", hosted, "explored", explored, "total", total, "matches", matches)
	}
}

// reply returns credit, matches and failed branches to the client of b in
// one attempt; if it is lost the client's search ends incomplete at its
// deadline.
// behind reports whether h holds fewer assignments than expect, the count
// the query's sender recorded for it; expect 0 means unknown.
func behind(h *hostedNode, expect uint64) bool {
	if expect == 0 {
		return false
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.state.Count < expect
}

func (n *Node) reply(ctx context.Context, b branch, matches []Match, credit *big.Rat, failed int) {
	payload, err := proto.Marshal(&wirev1.QueryResult{
		QueryId:        b.id[:],
		Matches:        wireMatches(matches),
		Credit:         credit.RatString(),
		FailedBranches: uint32(failed),
		Node:           b.target.key[:],
	})
	if err == nil {
		_, err = n.replicas.send(ctx, b.client, ProtoResult, payload)
	}
	if err != nil {
		n.log.Warn("overlay: return query result", "client", b.client, "err", err)
	}
}

// handleResult serves ProtoResult: it hands the result to the collector of
// its search. Results of unknown or finished searches are acknowledged and
// dropped; malformed or excess credit is rejected.
func (n *Node) handleResult(_ context.Context, from network.PeerID, payload []byte) ([]byte, error) {
	var msg wirev1.QueryResult
	if err := unmarshal(payload, &msg); err != nil {
		return nil, err
	}
	in, err := n.codec.queryResult(&msg)
	if err != nil {
		return nil, err
	}
	// Traced before delivery, which may end the search, so that a RESULT
	// precedes the query.done it causes; a RESULT arriving after its search
	// returned is traced too.
	col := n.queries.get(in.id)
	duplicate, err := false, error(nil)
	if col != nil {
		duplicate, err = col.deliver(in.node, in.credit, in.matches, in.failed)
	}
	if n.trace != nil {
		n.trace.Info("query.result", "query", in.id.String(), "node", in.node.String(), "from", string(from),
			"matches", len(in.matches), "credit", in.credit.RatString(), "failed", in.failed, "duplicate", duplicate)
	}
	return nil, err
}

// queryRegistry maps the IDs of in-flight searches to their collectors.
type queryRegistry struct {
	mu     sync.Mutex
	active map[queryID]*collector
}

func newQueryRegistry() *queryRegistry {
	return &queryRegistry{active: make(map[queryID]*collector)}
}

func (r *queryRegistry) add(id queryID, c *collector) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.active[id] = c
}

func (r *queryRegistry) remove(id queryID) {
	r.mu.Lock()
	defer r.mu.Unlock()
	delete(r.active, id)
}

func (r *queryRegistry) get(id queryID) *collector {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.active[id]
}
