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

// Lazy re-replication. A node's replica set is whatever the locator ranks
// closest to its key now, so when a member leaves, the next-closest peer
// joins the set without ever having received the node's writes, and a
// member that restarts without a state file comes back empty (one with a
// state file pulls its nodes once it has started: catchUp). Such a peer
// must not act on the node from nothing: answering a QUERY with an empty
// subtree would be a silent miss, and building the node from one SYNC
// delta or from an INDEX target would leave its children or entries
// incomplete. So before it acts on a node it holds no state for, a peer
// pulls the node from the other members of the replica set.

// pullGroup shares concurrent pulls: one pull per key is in flight, and
// every caller acting on that node meanwhile waits for it.
type pullGroup struct {
	mu       sync.Mutex
	inflight map[hierarchy.Key]chan struct{}
}

func newPullGroup() *pullGroup {
	return &pullGroup{inflight: make(map[hierarchy.Key]chan struct{})}
}

// join returns the channel closed when the pull of key ends; lead reports
// that the caller started that pull and must call finish.
func (g *pullGroup) join(key hierarchy.Key) (done <-chan struct{}, lead bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if ch, ok := g.inflight[key]; ok {
		return ch, false
	}
	ch := make(chan struct{})
	g.inflight[key] = ch
	return ch, true
}

func (g *pullGroup) finish(key hierarchy.Key) {
	g.mu.Lock()
	defer g.mu.Unlock()
	close(g.inflight[key])
	delete(g.inflight, key)
}

// pull fetches node r from the other members of its replica set and merges
// whatever they hold into the store. It returns once the pull, possibly one
// a concurrent caller started, has ended or ctx is done; the caller then
// looks the node up again, and still finds nothing if no replica held it.
// The pull runs in the background so that it is merged even when the caller
// stops waiting.
func (n *Node) pull(ctx context.Context, r ref) {
	done, lead := n.pulls.join(r.key)
	if lead && !n.life.spawn(func(ctx context.Context) {
		defer n.pulls.finish(r.key)
		n.fetchNode(ctx, r)
	}) {
		n.pulls.finish(r.key)
	}
	select {
	case <-done:
	case <-ctx.Done():
	}
}

// pullMargin widens the set of peers a pull asks beyond the replica set:
// a peer that joins (or restarts into) a replica set pushes its last member
// out of it, and that former member still holds the node.
const pullMargin = 2

// fetchNode asks the peers closest to r other than itself (the replica set
// and pullMargin more), concurrently, for their state of r and merges each
// snapshot received. Finding the peers is bounded only by ctx, because a
// replica-set lookup can be slow on a cold cache; the requests are bounded
// by half of tau, because a peer pulls while serving an INDEX or SYNC whose
// sender waits tau for the acknowledgment, so the pull must leave time to
// apply the request and answer.
func (n *Node) fetchNode(ctx context.Context, r ref) {
	start := time.Now()
	payload, err := proto.Marshal(&wirev1.NodeGetRequest{Ref: wireRef(r)})
	if err != nil {
		n.log.Warn("overlay: encode node request", "node", r.key, "err", err)
		return
	}
	peers, err := n.net.ClosestPeers(ctx, r.key[:], n.cfg.Replication+pullMargin)
	var (
		mu   sync.Mutex
		wg   sync.WaitGroup
		from int
	)
	rctx, cancel := context.WithTimeout(ctx, n.cfg.AckTimeout/2)
	defer cancel()
	for _, to := range peers {
		if to == n.net.Self() {
			continue
		}
		wg.Go(func() {
			resp, err := n.net.Request(rctx, to, ProtoNode, payload)
			if err != nil {
				return
			}
			rs, found, err := n.codec.nodeGetResponse(resp, r)
			if err == nil && found {
				err = n.store.merge(rs)
				if err == nil {
					mu.Lock()
					from++
					mu.Unlock()
				}
			}
			if err != nil {
				n.log.Debug("overlay: pull node", "node", r.key, "from", to, "err", err)
			}
		})
	}
	wg.Wait()
	if err != nil {
		n.log.Debug("overlay: pull node", "node", r.key, "err", err)
	}
	if n.trace != nil {
		var children, entries int
		if h := n.store.get(r.key); h != nil {
			h.mu.Lock()
			children, entries = len(h.children), len(h.entries)
			h.mu.Unlock()
		}
		n.trace.Info("node.pull", "node", r.key.String(), "depth", r.depth, "found", from > 0, "from", from,
			"children", children, "entries", entries, "ms", millis(time.Since(start)))
	}
}

// handleNode serves ProtoNode: everything this peer holds for the node, or
// an unset snapshot. It never pulls itself, so pulls cannot chain or wait
// on each other.
func (n *Node) handleNode(_ context.Context, _ network.PeerID, payload []byte) ([]byte, error) {
	var req wirev1.NodeGetRequest
	if err := unmarshal(payload, &req); err != nil {
		return nil, err
	}
	r, err := n.codec.ref(req.GetRef())
	if err != nil {
		return nil, err
	}
	var resp wirev1.NodeGetResponse
	if h := n.store.get(r.key); h != nil && h.ref.depth == r.depth {
		h.mu.Lock()
		rs := h.snapshot()
		h.mu.Unlock()
		resp.Snapshot = wireSnapshot(rs)
	}
	return proto.Marshal(&resp)
}
