package overlay

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"sync"
	"testing"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/network"
	"github.com/lakshyajain-0291/FileNest/node/internal/network/memnet"
)

// lossyNet drops a fraction of one protocol's requests before delivery, as
// a lossy link or a sender crashing mid-send would.
type lossyNet struct {
	countingNet
	proto network.Protocol
	mu    *sync.Mutex
	rng   *rand.Rand
	rate  float64
}

var errDropped = errors.New("test: message dropped")

func (l lossyNet) Request(ctx context.Context, to network.PeerID, p network.Protocol, req []byte) ([]byte, error) {
	if p == l.proto {
		l.mu.Lock()
		drop := l.rng.Float64() < l.rate
		l.mu.Unlock()
		if drop {
			return nil, errDropped
		}
	}
	return l.countingNet.Request(ctx, to, p, req)
}

// TestLostSyncIsNotSilent: replicas that missed SYNC deltas must not answer
// from stale state as if complete. Every search is exact or says it is not.
func TestLostSyncIsNotSilent(t *testing.T) {
	const peers, replication = 12, 3
	corp := newCorpus(31, peers, 4, 5)
	cfg := testConfig(corp.roots, replication)
	hub := memnet.NewHub()
	c := &cluster{cfg: cfg, stopped: make(map[int]bool), counts: newRequestCounts()}
	for range peers {
		p := hub.Join()
		c.peers = append(c.peers, p)
		t.Cleanup(func() { _ = p.Close() })
	}
	mu := &sync.Mutex{}
	rng := rand.New(rand.NewPCG(7, 7))
	for _, p := range c.peers {
		net := lossyNet{countingNet{Peer: p, counts: c.counts}, ProtoSync, mu, rng, 0.3}
		n, err := New(net, cfg)
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		if err := n.Start(t.Context()); err != nil {
			t.Fatalf("Start: %v", err)
		}
		c.nodes = append(c.nodes, n)
		t.Cleanup(func() { _ = n.Close() })
	}
	c.indexAll(t, corp.add(300, allPeers(peers)))
	// Let deltas that were sent, not dropped, arrive. A search issued while
	// an acknowledged update is still in flight may miss it and report
	// complete; that freshness window is documented behaviour (paper §4.7)
	// and not what this test checks. Under -race it otherwise fails about
	// 1 run in 15 with 1-2 silent misses; with the wait, 0 in 20.
	time.Sleep(3 * time.Second)

	silent, incomplete, exact := 0, 0, 0
	for range 3 {
		for _, p := range corp.probes(64, c.running()) {
			want := corp.bruteForce(p.vec, math.Acos(p.theta))
			res := c.search(t, p.from, Query{Embedding: p.vec, Threshold: &p.theta})
			missed := len(res.Matches) < len(want)
			switch {
			case missed && res.Complete:
				silent++
			case !res.Complete:
				incomplete++
			default:
				exact++
			}
		}
	}
	t.Logf("exact %d, honestly incomplete %d, silent %d", exact, incomplete, silent)
	if silent > 0 {
		t.Errorf("%d searches missed matches held only by replicas that received the SYNC, yet reported complete", silent)
	}
}
