package p2p

import (
	"context"
	"slices"
	"sync"
	"time"

	"github.com/libp2p/go-libp2p/core/peer"
	"golang.org/x/sync/singleflight"
)

// The overlay asks for the replica set of a tagging vector on every hop of
// every insertion and query, and the same few thousand keys are asked for
// again and again. An iterative Kademlia lookup costs several round trips
// to other peers, so answering each request with a fresh lookup made the
// lookups, not the messages, dominate FileNest's latency (about 0.7 s per
// hop with 45 peers on two machines). lookupCache reuses a lookup's answer
// for lookupTTL, and lets concurrent askers for one key share one lookup.
//
// A reused answer can be stale, which the network.Locator contract allows:
// the overlay already fails over to the next replica when one does not
// answer. Staleness is bounded twice: by lookupTTL, and by forget, which
// drops every answer naming a peer as soon as a request to it finds it
// unreachable, so the next asker looks up again.

const (
	// lookupTTL bounds the age of a reused answer. It is short next to how
	// long peers stay in a FileNest network and long next to the time
	// between asks for a hot key.
	lookupTTL = 30 * time.Second
	// lookupTimeout bounds one shared lookup. It is independent of any one
	// asker's context, because the lookup serves every asker waiting on it.
	lookupTimeout = 30 * time.Second
)

// lookupFunc performs one network lookup of the peers closest to key.
type lookupFunc func(ctx context.Context, key string) ([]peer.ID, error)

// lookupCache memoises lookupFunc answers per key.
type lookupCache struct {
	lookup lookupFunc
	// ctx bounds shared lookups; it is the host's lifetime context.
	ctx   context.Context
	ttl   time.Duration
	now   func() time.Time
	group singleflight.Group

	mu      sync.Mutex
	answers map[string]cachedAnswer
}

type cachedAnswer struct {
	peers []peer.ID
	at    time.Time
}

func newLookupCache(ctx context.Context, lookup lookupFunc) *lookupCache {
	return &lookupCache{
		lookup:  lookup,
		ctx:     ctx,
		ttl:     lookupTTL,
		now:     time.Now,
		answers: make(map[string]cachedAnswer),
	}
}

// closest returns the peers closest to key: a fresh enough cached answer,
// or the result of a lookup shared with every concurrent asker for key.
// Failed lookups are not cached. The caller must not modify the result.
func (c *lookupCache) closest(ctx context.Context, key string) ([]peer.ID, error) {
	c.mu.Lock()
	a, ok := c.answers[key]
	c.mu.Unlock()
	if ok && c.now().Sub(a.at) < c.ttl {
		return a.peers, nil
	}

	ch := c.group.DoChan(key, func() (any, error) {
		lctx, cancel := context.WithTimeout(c.ctx, lookupTimeout)
		defer cancel()
		peers, err := c.lookup(lctx, key)
		if err != nil {
			return nil, err
		}
		c.mu.Lock()
		c.answers[key] = cachedAnswer{peers: peers, at: c.now()}
		c.mu.Unlock()
		return peers, nil
	})
	select {
	case r := <-ch:
		if r.Err != nil {
			return nil, r.Err
		}
		return r.Val.([]peer.ID), nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// forget drops every cached answer that names p, so that the next asker for
// those keys looks up again instead of being sent to a peer known to be
// unreachable.
func (c *lookupCache) forget(p peer.ID) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for key, a := range c.answers {
		if slices.Contains(a.peers, p) {
			delete(c.answers, key)
		}
	}
}
