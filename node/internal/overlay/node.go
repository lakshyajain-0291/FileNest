package overlay

import (
	"context"
	"errors"
	"log/slog"
	"math/rand/v2"
	"slices"
	"sync"

	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
	"github.com/lakshyajain-0291/FileNest/node/internal/network"
)

// errNotRunning is returned by operations on a Node that has not been
// started or has been closed: without its handlers it could not receive the
// replies those operations wait for.
var errNotRunning = errors.New("overlay: node is not running")

// Node is a FileNest peer's protocol engine. It is safe for concurrent use.
type Node struct {
	net      network.Network
	cfg      Config
	log      *slog.Logger
	trace    *slog.Logger // nil when tracing is disabled
	codec    codec
	replicas replicaSet

	state   stateStore  // where the state below survives restarts
	store   *store      // hosted tagging vectors
	pulls   *pullGroup  // lazy re-replication in flight
	roots   *rootView   // T_1
	dirty   *dirtyRoots // depth-1 nodes to gossip
	notices *noticeBoard
	queries *queryRegistry
	seen    *seenCIDs   // H_p
	records *dedupStore // dedup records this peer is responsible for

	life lifecycle
}

// New validates cfg and returns a Node that will communicate over net. It
// opens the state file (Config.StatePath), which Start loads and Close
// closes; the Node does not touch the network until Start.
func New(net network.Network, cfg Config) (*Node, error) {
	if net == nil {
		return nil, invalidf("nil network")
	}
	cfg, err := prepare(cfg)
	if err != nil {
		return nil, err
	}
	depth := cfg.Schedule.MaxDepth()
	c := codec{dim: cfg.Dimension, depth: depth}
	state, err := openState(cfg, c)
	if err != nil {
		return nil, err
	}
	trace := newTrace(cfg.Trace, net.Self())
	return &Node{
		net:   net,
		cfg:   cfg,
		log:   cfg.Logger,
		trace: trace,
		codec: c,
		replicas: replicaSet{
			net:     net,
			size:    cfg.Replication,
			weights: cfg.ReadWeights,
			timeout: cfg.AckTimeout,
			draw:    rand.Float64,
			trace:   trace,
		},
		state:   state,
		store:   newStore(depth, state),
		pulls:   newPullGroup(),
		roots:   newRootView(cfg.Roots, state),
		dirty:   &dirtyRoots{},
		notices: newNoticeBoard(),
		queries: newQueryRegistry(),
		seen:    newSeenCIDs(state),
		records: newDedupStore(state),
	}, nil
}

// handlers maps every overlay protocol to its handler.
func (n *Node) handlers() map[network.Protocol]network.Handler {
	return map[network.Protocol]network.Handler{
		ProtoIndex:    n.handleIndex,
		ProtoIndexed:  n.handleIndexed,
		ProtoQuery:    n.handleQuery,
		ProtoResult:   n.handleResult,
		ProtoSync:     n.handleSync,
		ProtoOrigin:   n.handleOrigin,
		ProtoDedupGet: n.handleDedupGet,
		ProtoDedupPut: n.handleDedupPut,
		ProtoRootView: n.handleRootView,
		ProtoNode:     n.handleNode,
	}
}

// Start restores the state saved by an earlier Node on the same state
// file, registers the protocol handlers, subscribes to root gossip and
// merges the depth-1 view of connected peers into its own. Restored nodes
// are then pulled from their other replicas in the background, to catch up
// with the writes missed while no Node ran.
func (n *Node) Start(ctx context.Context) error {
	var restored []ref
	err := n.life.start(func() (func(), error) {
		var err error
		if restored, err = n.restore(); err != nil {
			return nil, err
		}
		for p, h := range n.handlers() {
			n.net.Handle(p, h)
		}
		cancel, err := n.net.Subscribe(TopicRoots, n.onRootUpdate)
		if err != nil {
			n.unregister()
			return nil, err
		}
		return cancel, nil
	})
	if err != nil {
		return err
	}
	n.life.spawn(n.runRootPublisher)
	if len(restored) > 0 {
		n.life.spawn(func(ctx context.Context) { n.catchUp(ctx, restored) })
	}
	n.fetchRootViews(ctx)
	return nil
}

func (n *Node) unregister() {
	for p := range n.handlers() {
		n.net.Handle(p, nil)
	}
}

// Close stops background work, unregisters the handlers and closes the
// state file. It does not close the network.
func (n *Node) Close() error {
	n.life.stop(n.unregister)
	return n.state.close()
}

// Deduplicate implements pre-indexing deduplication (paper Section 5.2):
// if cid is already indexed anywhere, the local peer is registered as an
// additional origin and the result is true.
func (n *Node) Deduplicate(ctx context.Context, cid string) (bool, error) {
	return n.deduplicate(ctx, cid)
}

// Index inserts (cid, embedding) with the local peer as origin and returns
// the key of the leaf that stored it, once the leaf has confirmed.
func (n *Node) Index(ctx context.Context, cid string, embedding hierarchy.Vector) (hierarchy.Key, error) {
	return n.index(ctx, cid, embedding)
}

// Search resolves q. It returns when every explored branch has answered or
// ctx is done; in the latter case it returns the matches received so far
// with Complete false and a nil error.
func (n *Node) Search(ctx context.Context, q Query) (SearchResult, error) {
	return n.search(ctx, q)
}

// Status reports the Node's identity, parameters and hosted state.
func (n *Node) Status() Status {
	nodes, entries := n.store.counts()
	return Status{
		PeerID:         n.net.Self(),
		ConnectedPeers: len(n.net.Peers()),
		Parameters: Parameters{
			Model:       n.cfg.Model,
			Dimension:   n.cfg.Dimension,
			Alpha:       n.cfg.Schedule.Alphas(),
			Beta0:       n.cfg.Schedule.Beta0(),
			Replication: n.cfg.Replication,
			Shrink:      slices.Clone(n.cfg.Shrink),
		},
		RootVectors:   n.roots.size(),
		HostedNodes:   nodes,
		HostedEntries: entries,
	}
}

// lifecycle tracks whether a Node runs and owns its background goroutines,
// so that Close can stop and wait for every one of them.
type lifecycle struct {
	mu          sync.Mutex
	phase       phase
	ctx         context.Context // cancelled by stop
	cancel      context.CancelFunc
	unsubscribe func()
	wg          sync.WaitGroup
}

// phase is a Node's position in its life: new, running, then closed.
type phase int

const (
	phaseNew phase = iota
	phaseRunning
	phaseClosed
)

// start runs setup, which returns the gossip unsubscribe function, and
// enters the running phase. It fails if the Node was started before.
func (l *lifecycle) start(setup func() (unsubscribe func(), err error)) error {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.phase != phaseNew {
		return errors.New("overlay: node already started")
	}
	unsubscribe, err := setup()
	if err != nil {
		return err
	}
	l.ctx, l.cancel = context.WithCancel(context.Background())
	l.unsubscribe, l.phase = unsubscribe, phaseRunning
	return nil
}

func (l *lifecycle) running() bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.phase == phaseRunning
}

// spawn runs f in a goroutine with a context cancelled by stop. It reports
// false, without running f, unless the Node is running.
func (l *lifecycle) spawn(f func(ctx context.Context)) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.phase != phaseRunning {
		return false
	}
	ctx := l.ctx
	l.wg.Go(func() { f(ctx) })
	return true
}

// stop enters the closed phase; if the Node was running it calls teardown,
// ends the subscription, cancels background work and waits for it.
func (l *lifecycle) stop(teardown func()) {
	l.mu.Lock()
	was := l.phase
	l.phase = phaseClosed
	l.mu.Unlock()
	if was != phaseRunning {
		return
	}
	teardown()
	l.unsubscribe()
	l.cancel()
	l.wg.Wait()
}
