package overlay

import (
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"log/slog"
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
	trace   *slog.Logger   // receives replica.failover; nil disables
}

// delivery is the outcome of delivering a message to a replica set: the
// response of the replica that acknowledged, which replica that was (empty
// if none did) and the number of attempts made, which is also reported
// when the delivery fails.
type delivery struct {
	resp     []byte
	to       network.PeerID
	attempts int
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
// acknowledges.
func (r replicaSet) write(ctx context.Context, key []byte, p network.Protocol, payload []byte) (delivery, error) {
	peers, err := r.writeOrder(ctx, key)
	if err != nil {
		return delivery{}, err
	}
	return r.first(ctx, key, peers, p, payload)
}

// read is write in read order.
func (r replicaSet) read(ctx context.Context, key []byte, p network.Protocol, payload []byte) (delivery, error) {
	peers, err := r.readOrder(ctx, key)
	if err != nil {
		return delivery{}, err
	}
	return r.first(ctx, key, peers, p, payload)
}

// each delivers payload to every replica except skip, concurrently, with up
// to eachAttempts attempts per replica (sendRetry), and returns the joined
// errors. If sent is not nil it is called, concurrently, with each
// replica's final outcome.
func (r replicaSet) each(ctx context.Context, key []byte, skip network.PeerID, p network.Protocol, payload []byte, sent func(to network.PeerID, resp []byte, err error)) error {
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
			resp, err := r.sendRetry(ctx, to, p, payload)
			if sent != nil {
				sent(to, resp, err)
			}
			if err != nil {
				mu.Lock()
				errs = append(errs, fmt.Errorf("%s: %w", to, err))
				mu.Unlock()
			}
		})
	}
	wg.Wait()
	return errors.Join(errs...)
}

// first tries peers, the replica set of key, in order until one
// acknowledges.
func (r replicaSet) first(ctx context.Context, key []byte, peers []network.PeerID, p network.Protocol, payload []byte) (delivery, error) {
	return r.until(ctx, key, peers, p, payload, func(network.PeerID, []byte) bool { return true })
}

// until tries peers, the replica set of key, in order until one answers
// with a response that settles reports as final; an answer that does not
// settle (a replica without the requested record) moves on like a failure,
// but is not one. Each failed attempt that is followed by another is
// traced as replica.failover with its 1-based attempt number.
func (r replicaSet) until(ctx context.Context, key []byte, peers []network.PeerID, p network.Protocol, payload []byte, settles func(to network.PeerID, resp []byte) bool) (delivery, error) {
	if len(peers) == 0 {
		return delivery{}, errNoReplica
	}
	var errs []error
	for i, to := range peers {
		resp, err := r.send(ctx, to, p, payload)
		if err == nil && settles(to, resp) {
			return delivery{resp: resp, to: to, attempts: i + 1}, nil
		}
		if ctx.Err() != nil {
			return delivery{attempts: i + 1}, ctx.Err()
		}
		if err == nil {
			continue
		}
		errs = append(errs, fmt.Errorf("%s: %w", to, err))
		if r.trace != nil && i+1 < len(peers) {
			r.trace.Info("replica.failover", "proto", string(p), "key", hex.EncodeToString(key),
				"to", string(to), "attempt", i+1, "err", err)
		}
	}
	return delivery{attempts: len(peers)}, fmt.Errorf("overlay: no replica acknowledged %s: %w", p, errors.Join(errs...))
}

// eachAttempts bounds the attempts each makes per replica, and
// eachBackoff is the wait before the second; it doubles after each failure,
// up to eachMaxBackoff.
// A replica that misses a SYNC delta keeps answering from older state until
// a later delta or pull reaches it, and if it missed the node's last delta
// nothing later reveals the gap: the parent's expected count (mechanism 5)
// comes from a parent copy that may itself have missed a delta. Resending
// makes such a miss need every attempt to fail. Deltas carry the node's
// full state and merge by newer, so a duplicate or reordered delta is
// harmless.
const (
	eachAttempts   = 8
	eachBackoff    = 50 * time.Millisecond
	eachMaxBackoff = time.Second
)

// sendRetry is send, retried with backoff while ctx lasts, up to the
// retryLimit of the latest failure; it returns the last attempt's outcome.
func (r replicaSet) sendRetry(ctx context.Context, to network.PeerID, p network.Protocol, payload []byte) ([]byte, error) {
	wait := eachBackoff
	for attempt := 1; ; attempt++ {
		resp, err := r.send(ctx, to, p, payload)
		if err == nil || attempt >= retryLimit(err) || ctx.Err() != nil {
			return resp, err
		}
		select {
		case <-time.After(wait):
		case <-ctx.Done():
			return nil, err
		}
		wait = min(2*wait, eachMaxBackoff)
	}
}

// retryLimit is how many attempts sendRetry makes after a failure like
// err. A peer that no longer serves the protocol, a message that is too
// large and a closed host do not improve with resending. An unreachable
// peer may be one whose stream was reset on a lossy link, or one that has
// crashed and catches up by pulling when it returns (catchUp), so it gets
// fewer attempts than a timeout or a lost message.
func retryLimit(err error) int {
	switch {
	case errors.Is(err, network.ErrNoHandler), errors.Is(err, network.ErrTooLarge), errors.Is(err, network.ErrClosed):
		return 1
	case errors.Is(err, network.ErrUnreachable):
		return eachAttempts / 2
	default:
		return eachAttempts
	}
}

// send makes one attempt, bounded by tau.
func (r replicaSet) send(ctx context.Context, to network.PeerID, p network.Protocol, payload []byte) ([]byte, error) {
	ctx, cancel := context.WithTimeout(ctx, r.timeout)
	defer cancel()
	return r.net.Request(ctx, to, p, payload)
}
