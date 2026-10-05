package p2p

import (
	"context"
	"errors"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/libp2p/go-libp2p/core/peer"
)

// fakeLookups counts lookups per key and answers with fixed peers.
type fakeLookups struct {
	calls   atomic.Int32
	answer  []peer.ID
	err     error
	release chan struct{} // when non-nil, lookups block until it is closed
}

func (f *fakeLookups) lookup(ctx context.Context, _ string) ([]peer.ID, error) {
	f.calls.Add(1)
	if f.release != nil {
		select {
		case <-f.release:
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	return f.answer, f.err
}

func newTestCache(t *testing.T, f *fakeLookups) (*lookupCache, *time.Time) {
	t.Helper()
	clock := time.Unix(1_000, 0)
	c := newLookupCache(context.Background(), f.lookup)
	c.now = func() time.Time { return clock }
	return c, &clock
}

func TestLookupCacheReusesAnswers(t *testing.T) {
	f := &fakeLookups{answer: []peer.ID{"a", "b"}}
	c, clock := newTestCache(t, f)
	for range 3 {
		got, err := c.closest(context.Background(), "k")
		if err != nil || !slices.Equal(got, f.answer) {
			t.Fatalf("closest = %v, %v", got, err)
		}
	}
	if n := f.calls.Load(); n != 1 {
		t.Fatalf("%d lookups for one key within the TTL, want 1", n)
	}
	if _, err := c.closest(context.Background(), "other"); err != nil || f.calls.Load() != 2 {
		t.Fatalf("another key must be looked up separately (calls %d, err %v)", f.calls.Load(), err)
	}
	*clock = clock.Add(lookupTTL)
	if _, err := c.closest(context.Background(), "k"); err != nil || f.calls.Load() != 3 {
		t.Fatalf("an answer as old as the TTL must be refreshed (calls %d, err %v)", f.calls.Load(), err)
	}
}

func TestLookupCacheSharesConcurrentLookups(t *testing.T) {
	f := &fakeLookups{answer: []peer.ID{"a"}, release: make(chan struct{})}
	c, _ := newTestCache(t, f)
	var wg sync.WaitGroup
	for range 20 {
		wg.Go(func() {
			if got, err := c.closest(context.Background(), "k"); err != nil || len(got) != 1 {
				t.Errorf("closest = %v, %v", got, err)
			}
		})
	}
	for f.calls.Load() == 0 {
		time.Sleep(time.Millisecond)
	}
	time.Sleep(20 * time.Millisecond) // let the other askers join the lookup
	close(f.release)
	wg.Wait()
	if n := f.calls.Load(); n != 1 {
		t.Fatalf("%d lookups for 20 concurrent askers, want 1", n)
	}
}

func TestLookupCacheDoesNotCacheFailures(t *testing.T) {
	f := &fakeLookups{err: errors.New("routing table empty")}
	c, _ := newTestCache(t, f)
	for range 2 {
		if _, err := c.closest(context.Background(), "k"); err == nil {
			t.Fatal("closest succeeded, want the lookup error")
		}
	}
	if n := f.calls.Load(); n != 2 {
		t.Fatalf("%d lookups after two failures, want 2 (failures are not cached)", n)
	}
}

func TestLookupCacheForgetsUnreachablePeers(t *testing.T) {
	f := &fakeLookups{answer: []peer.ID{"a", "b"}}
	c, _ := newTestCache(t, f)
	for _, k := range []string{"k1", "k2"} {
		if _, err := c.closest(context.Background(), k); err != nil {
			t.Fatal(err)
		}
	}
	c.forget("z") // names no cached answer
	c.forget("b")
	for _, k := range []string{"k1", "k2"} {
		if _, err := c.closest(context.Background(), k); err != nil {
			t.Fatal(err)
		}
	}
	if n := f.calls.Load(); n != 4 {
		t.Fatalf("%d lookups, want 4: both answers named the forgotten peer", n)
	}
}

func TestLookupCacheAskerCancellation(t *testing.T) {
	f := &fakeLookups{answer: []peer.ID{"a"}, release: make(chan struct{})}
	c, _ := newTestCache(t, f)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := c.closest(ctx, "k"); !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled for the cancelled asker", err)
	}
	// The shared lookup is not bound to that asker and still completes.
	close(f.release)
	got, err := c.closest(context.Background(), "k")
	if err != nil || len(got) != 1 {
		t.Fatalf("closest after a cancelled asker = %v, %v", got, err)
	}
	if n := f.calls.Load(); n != 1 {
		t.Fatalf("%d lookups, want the one shared lookup", n)
	}
}
