package overlay

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"testing"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/network"
	"github.com/lakshyajain-0291/FileNest/node/internal/network/memnet"
)

func TestPick(t *testing.T) {
	cases := []struct {
		weights []float64
		u       float64
		want    int
	}{
		{[]float64{1, 0, 0}, 0.99, 0},
		{[]float64{0, 1, 0}, 0, 1},
		{[]float64{0, 1, 0}, 0.99, 1},
		{[]float64{0, 0, 1}, 0.5, 2},
		{[]float64{1, 1}, 0.25, 0},
		{[]float64{1, 1}, 0.75, 1},
		{[]float64{1, 3}, 0.2, 0},
		{[]float64{1, 3}, 0.3, 1},
		{[]float64{0, 0}, 0.5, 0}, // positions with weight left out by a short set
		{[]float64{2, 0, 0}, 0.999999, 0},
		{nil, 0.5, 0},
	}
	for _, c := range cases {
		if got := pick(c.weights, c.u); got != c.want {
			t.Errorf("pick(%v, %v) = %d, want %d", c.weights, c.u, got, c.want)
		}
	}
}

func TestReadOrder(t *testing.T) {
	hub := memnet.NewHub()
	var peers []*memnet.Peer
	for range 5 {
		p := hub.Join()
		peers = append(peers, p)
		t.Cleanup(func() { _ = p.Close() })
	}
	key := []byte("some key")
	rs := replicaSet{net: peers[0], size: 3, weights: []float64{1, 1, 1}}
	write, err := rs.writeOrder(t.Context(), key)
	if err != nil || len(write) != 3 {
		t.Fatalf("writeOrder = %v, %v", write, err)
	}
	cases := []struct {
		weights []float64
		u       float64
		want    []network.PeerID
	}{
		{[]float64{1, 0, 0}, 0.7, write},
		{[]float64{1, 1, 1}, 0.5, []network.PeerID{write[1], write[2], write[0]}},
		{[]float64{0, 0, 1}, 0.1, []network.PeerID{write[2], write[0], write[1]}},
	}
	for _, c := range cases {
		rs.weights, rs.draw = c.weights, func() float64 { return c.u }
		got, err := rs.readOrder(t.Context(), key)
		if err != nil || !slices.Equal(got, c.want) {
			t.Errorf("weights %v, u %v: readOrder = %v, %v; want %v", c.weights, c.u, got, err, c.want)
		}
	}

	// With fewer live peers than k_r, positions beyond the set are excluded:
	// all weight on r_3 of a two-peer network falls back to the primary.
	small := memnet.NewHub()
	a, b := small.Join(), small.Join()
	t.Cleanup(func() { _ = a.Close(); _ = b.Close() })
	rs = replicaSet{net: a, size: 3, weights: []float64{0, 0, 1}, draw: func() float64 { return 0.5 }}
	write, _ = rs.writeOrder(t.Context(), key)
	if got, err := rs.readOrder(t.Context(), key); err != nil || !slices.Equal(got, write) {
		t.Errorf("short set: readOrder = %v, %v; want %v", got, err, write)
	}
}

// TestFailoverAfterAckTimeout checks tau: a replica that does not
// acknowledge is abandoned after the timeout, one that fails is abandoned at
// once, and the first acknowledgment wins.
func TestFailoverAfterAckTimeout(t *testing.T) {
	const proto network.Protocol = "/test/ack/1"
	const tau = 50 * time.Millisecond
	hub := memnet.NewHub()
	sender, silent, refusing, healthy := hub.Join(), hub.Join(), hub.Join(), hub.Join()
	for _, p := range []*memnet.Peer{sender, silent, refusing, healthy} {
		t.Cleanup(func() { _ = p.Close() })
	}
	silent.Handle(proto, func(ctx context.Context, _ network.PeerID, _ []byte) ([]byte, error) {
		<-ctx.Done()
		return nil, ctx.Err()
	})
	refusing.Handle(proto, func(context.Context, network.PeerID, []byte) ([]byte, error) {
		return nil, errors.New("not hosted")
	})
	healthy.Handle(proto, func(context.Context, network.PeerID, []byte) ([]byte, error) {
		return []byte("ack"), nil
	})
	rs := replicaSet{net: sender, timeout: tau}
	order := []network.PeerID{silent.Self(), refusing.Self(), healthy.Self()}

	start := time.Now()
	d, err := rs.first(t.Context(), nil, order, proto, nil)
	elapsed := time.Since(start)
	if err != nil || string(d.resp) != "ack" {
		t.Fatalf("first = %q, %v; want ack", d.resp, err)
	}
	if elapsed < tau {
		t.Errorf("answered after %v, before tau = %v elapsed on the silent replica", elapsed, tau)
	}

	_, err = rs.first(t.Context(), nil, order[:2], proto, nil)
	var remote *network.RemoteError
	if !errors.As(err, &remote) || !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("all replicas failing: error = %v, want both failures joined", err)
	}
	if _, err := rs.first(t.Context(), nil, nil, proto, nil); !errors.Is(err, errNoReplica) {
		t.Errorf("empty replica set: error = %v, want errNoReplica", err)
	}
}

func TestRetryLimit(t *testing.T) {
	for _, tc := range []struct {
		err  error
		want int
	}{
		{network.ErrNoHandler, 1},
		{network.ErrTooLarge, 1},
		{network.ErrClosed, 1},
		{fmt.Errorf("%w: stream reset", network.ErrUnreachable), eachAttempts / 2},
		{context.DeadlineExceeded, eachAttempts},
		{errors.New("dropped"), eachAttempts},
	} {
		if got := retryLimit(tc.err); got != tc.want {
			t.Errorf("retryLimit(%v) = %d, want %d", tc.err, got, tc.want)
		}
	}
}
