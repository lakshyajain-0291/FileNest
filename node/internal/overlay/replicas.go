package overlay

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/network"
)

// transport is the part of network.Network that replica delivery needs.
type transport interface {
	network.Messenger
	network.Locator
}

// replicaSet delivers messages to the replica set R(t) = DHTLookup_k(key,
// k_r) of a key (paper Section 5.1). Writes try r_1, r_2, ... in order;
// reads start at r_j with j drawn from pi and continue around the set. Each
// attempt waits at most timeout (tau) for an acknowledgment, and any error
// moves on to the next replica.
type replicaSet struct {
	net     transport
	size    int            // k_r
	weights []float64      // pi over replica positions, len k_r
	timeout time.Duration  // tau
	draw    func() float64 // uniform on [0, 1)
}

// errNoReplica reports an empty replica set (the locator knows no peer).
var errNoReplica = errors.New("overlay: no replica known")

// writeOrder returns R(t), primary first.
func (r replicaSet) writeOrder(ctx context.Context, key []byte) ([]network.PeerID, error) {
	return r.net.ClosestPeers(ctx, key, r.size)
}

// readOrder returns R(t) rotated to start at r_j, j ~ pi.
func (r replicaSet) readOrder(ctx context.Context, key []byte) ([]network.PeerID, error) {
	peers, err := r.writeOrder(ctx, key)
	if err != nil {
		return nil, err
	}
	j := pick(r.weights[:min(len(peers), len(r.weights))], r.draw())
	out := make([]network.PeerID, 0, len(peers))
	return append(append(out, peers[j:]...), peers[:j]...), nil
}

// pick draws index i with probability w[i]/sum(w), given u uniform on
// [0, 1). w covers only the positions the replica set actually has (the
// locator may know fewer than k_r peers); if their weights are all zero the
// primary is chosen.
func pick(w []float64, u float64) int {
	var total float64
	for _, x := range w {
		total += x
	}
	target, last := u*total, 0
	for i, x := range w {
		if x == 0 {
			continue
		}
		if target < x {
			return i
		}
		target -= x
		last = i
	}
	return last // only reached through rounding in target
}

// write delivers payload to the first replica in write order that
// acknowledges and returns its response.
func (r replicaSet) write(ctx context.Context, key []byte, p network.Protocol, payload []byte) ([]byte, error) {
	peers, err := r.writeOrder(ctx, key)
	if err != nil {
		return nil, err
	}
	return r.first(ctx, peers, p, payload)
}

// read is write in read order.
func (r replicaSet) read(ctx context.Context, key []byte, p network.Protocol, payload []byte) ([]byte, error) {
	peers, err := r.readOrder(ctx, key)
	if err != nil {
		return nil, err
	}
	return r.first(ctx, peers, p, payload)
}

// each makes one attempt to deliver payload to every replica except skip,
// concurrently, and returns the joined errors.
func (r replicaSet) each(ctx context.Context, key []byte, skip network.PeerID, p network.Protocol, payload []byte) error {
	peers, err := r.writeOrder(ctx, key)
	if err != nil {
		return err
	}
	var (
		wg   sync.WaitGroup
		mu   sync.Mutex
		errs []error
	)
	for _, to := range peers {
		if to == skip {
			continue
		}
		wg.Go(func() {
			if _, err := r.send(ctx, to, p, payload); err != nil {
				mu.Lock()
				errs = append(errs, fmt.Errorf("%s: %w", to, err))
				mu.Unlock()
			}
		})
	}
	wg.Wait()
	return errors.Join(errs...)
}

// first tries peers in order until one acknowledges.
func (r replicaSet) first(ctx context.Context, peers []network.PeerID, p network.Protocol, payload []byte) ([]byte, error) {
	if len(peers) == 0 {
		return nil, errNoReplica
	}
	var errs []error
	for _, to := range peers {
		resp, err := r.send(ctx, to, p, payload)
		if err == nil {
			return resp, nil
		}
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		errs = append(errs, fmt.Errorf("%s: %w", to, err))
	}
	return nil, fmt.Errorf("overlay: no replica acknowledged %s: %w", p, errors.Join(errs...))
}

// send makes one attempt, bounded by tau.
func (r replicaSet) send(ctx context.Context, to network.PeerID, p network.Protocol, payload []byte) ([]byte, error) {
	ctx, cancel := context.WithTimeout(ctx, r.timeout)
	defer cancel()
	return r.net.Request(ctx, to, p, payload)
}
