// Package memnet is an in-process implementation of network.Network.
//
// All peers of a Hub live in one process and see the same membership, so
// ClosestPeers is an exact Kademlia lookup (XOR distance between SHA-256
// digests of key and peer identifier) rather than an iterative one. memnet
// is used to test the overlay without sockets and to simulate networks of
// many logical peers on one machine. It does not model latency or loss.
package memnet

import (
	"bytes"
	"context"
	"crypto/sha256"
	"fmt"
	"slices"
	"sync"

	"github.com/lakshyajain-0291/FileNest/node/internal/network"
)

// subscriptionBuffer bounds the per-subscription delivery queue; messages
// beyond it are dropped, which the Broadcaster contract permits.
const subscriptionBuffer = 1024

// Hub is a set of in-process peers that can reach each other.
type Hub struct {
	mu    sync.RWMutex
	peers map[network.PeerID]*Peer
	seq   int
}

// NewHub returns an empty hub.
func NewHub() *Hub {
	return &Hub{peers: make(map[network.PeerID]*Peer)}
}

// Join adds a new peer with a fresh identifier to the hub.
func (h *Hub) Join() *Peer {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.seq++
	id := fmt.Sprintf("mem-%06d", h.seq)
	ctx, cancel := context.WithCancel(context.Background())
	p := &Peer{
		hub:      h,
		id:       network.PeerID(id),
		digest:   sha256.Sum256([]byte(id)),
		ctx:      ctx,
		cancel:   cancel,
		handlers: make(map[network.Protocol]network.Handler),
		subs:     make(map[string]map[*subscription]struct{}),
	}
	h.peers[p.id] = p
	return p
}

func (h *Hub) peer(id network.PeerID) *Peer {
	h.mu.RLock()
	defer h.mu.RUnlock()
	return h.peers[id]
}

func (h *Hub) live() []*Peer {
	h.mu.RLock()
	defer h.mu.RUnlock()
	out := make([]*Peer, 0, len(h.peers))
	for _, p := range h.peers {
		out = append(out, p)
	}
	return out
}

func (h *Hub) leave(id network.PeerID) {
	h.mu.Lock()
	defer h.mu.Unlock()
	delete(h.peers, id)
}

// Peer is one member of a Hub. It implements network.Network.
type Peer struct {
	hub    *Hub
	id     network.PeerID
	digest [sha256.Size]byte

	// ctx is cancelled by Close; it bounds every handler invocation.
	ctx    context.Context
	cancel context.CancelFunc

	mu       sync.RWMutex
	closed   bool
	handlers map[network.Protocol]network.Handler
	subs     map[string]map[*subscription]struct{}
}

var _ network.Network = (*Peer)(nil)

// Self implements network.Messenger.
func (p *Peer) Self() network.PeerID { return p.id }

// Handle implements network.Messenger.
func (p *Peer) Handle(proto network.Protocol, h network.Handler) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if h == nil {
		delete(p.handlers, proto)
		return
	}
	p.handlers[proto] = h
}

func (p *Peer) handler(proto network.Protocol) (network.Handler, bool) {
	p.mu.RLock()
	defer p.mu.RUnlock()
	if p.closed {
		return nil, false
	}
	return p.handlers[proto], true
}

// Request implements network.Messenger.
func (p *Peer) Request(ctx context.Context, to network.PeerID, proto network.Protocol, req []byte) ([]byte, error) {
	if p.isClosed() {
		return nil, network.ErrClosed
	}
	if len(req) > network.MaxMessageSize {
		return nil, network.ErrTooLarge
	}
	target := p.hub.peer(to)
	if target == nil {
		return nil, network.ErrUnreachable
	}
	h, alive := target.handler(proto)
	if !alive {
		return nil, network.ErrUnreachable
	}
	if h == nil {
		return nil, network.ErrNoHandler
	}

	// The handler runs until the requester gives up or the target closes.
	hctx, cancel := context.WithCancel(ctx)
	defer cancel()
	stop := context.AfterFunc(target.ctx, cancel)
	defer stop()

	type result struct {
		resp []byte
		err  error
	}
	done := make(chan result, 1)
	go func() {
		resp, err := h(hctx, p.id, bytes.Clone(req))
		done <- result{bytes.Clone(resp), err}
	}()

	select {
	case r := <-done:
		switch {
		case r.err != nil:
			return nil, &network.RemoteError{Peer: to, Message: r.err.Error()}
		case len(r.resp) > network.MaxMessageSize:
			return nil, network.ErrTooLarge
		default:
			return r.resp, nil
		}
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-target.ctx.Done():
		return nil, network.ErrUnreachable
	case <-p.ctx.Done():
		return nil, network.ErrClosed
	}
}

// ClosestPeers implements network.Locator with an exact XOR-distance sort
// over the hub's current membership.
func (p *Peer) ClosestPeers(_ context.Context, key []byte, count int) ([]network.PeerID, error) {
	if p.isClosed() {
		return nil, network.ErrClosed
	}
	target := sha256.Sum256(key)
	peers := p.hub.live()
	slices.SortFunc(peers, func(a, b *Peer) int {
		for i := range target {
			da, db := a.digest[i]^target[i], b.digest[i]^target[i]
			if da != db {
				return int(da) - int(db)
			}
		}
		return 0
	})
	n := min(max(count, 0), len(peers))
	out := make([]network.PeerID, n)
	for i := range n {
		out[i] = peers[i].id
	}
	return out, nil
}

// Peers implements network.Network: every other live hub member.
func (p *Peer) Peers() []network.PeerID {
	if p.isClosed() {
		return nil
	}
	var out []network.PeerID
	for _, q := range p.hub.live() {
		if q.id != p.id {
			out = append(out, q.id)
		}
	}
	return out
}

// Publish implements network.Broadcaster.
func (p *Peer) Publish(_ context.Context, topic string, data []byte) error {
	if p.isClosed() {
		return network.ErrClosed
	}
	if len(data) > network.MaxMessageSize {
		return network.ErrTooLarge
	}
	for _, q := range p.hub.live() {
		if q.id == p.id {
			continue
		}
		for _, s := range q.subscriptions(topic) {
			s.deliver(message{from: p.id, data: bytes.Clone(data)})
		}
	}
	return nil
}

// Subscribe implements network.Broadcaster.
func (p *Peer) Subscribe(topic string, h func(network.PeerID, []byte)) (func(), error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return nil, network.ErrClosed
	}
	s := &subscription{queue: make(chan message, subscriptionBuffer), done: make(chan struct{})}
	if p.subs[topic] == nil {
		p.subs[topic] = make(map[*subscription]struct{})
	}
	p.subs[topic][s] = struct{}{}
	go s.run(h)
	return func() {
		p.mu.Lock()
		delete(p.subs[topic], s)
		p.mu.Unlock()
		s.close()
	}, nil
}

func (p *Peer) subscriptions(topic string) []*subscription {
	p.mu.RLock()
	defer p.mu.RUnlock()
	out := make([]*subscription, 0, len(p.subs[topic]))
	for s := range p.subs[topic] {
		out = append(out, s)
	}
	return out
}

// Close implements network.Network: the peer leaves the hub.
func (p *Peer) Close() error {
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return nil
	}
	p.closed = true
	subs := p.subs
	p.subs = nil
	p.mu.Unlock()

	p.hub.leave(p.id)
	p.cancel()
	for _, set := range subs {
		for s := range set {
			s.close()
		}
	}
	return nil
}

func (p *Peer) isClosed() bool {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return p.closed
}

type message struct {
	from network.PeerID
	data []byte
}

type subscription struct {
	queue chan message
	done  chan struct{}
	once  sync.Once
}

func (s *subscription) run(h func(network.PeerID, []byte)) {
	for {
		select {
		case m := <-s.queue:
			h(m.from, m.data)
		case <-s.done:
			return
		}
	}
}

func (s *subscription) deliver(m message) {
	select {
	case <-s.done:
	case s.queue <- m:
	default: // queue full: drop, as best-effort delivery permits
	}
}

func (s *subscription) close() { s.once.Do(func() { close(s.done) }) }
