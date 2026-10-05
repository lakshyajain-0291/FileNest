package anchor

import (
	"context"
	"io"
	"log/slog"
	"sync"
	"testing"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/network"
	"github.com/lakshyajain-0291/FileNest/node/internal/network/memnet"
)

const cid = "bafkreib2ofn75ifzui6f7otvplgrstml3q22jyt6aiwbg3znn6c3jyncrq"

var quiet = slog.New(slog.NewTextHandler(io.Discard, nil))

func TestRequestReachesEveryAnchor(t *testing.T) {
	hub := memnet.NewHub()
	laptop := hub.Join()
	var mu sync.Mutex
	pinned := map[network.PeerID][]string{}
	var anchors []network.PeerID
	for range 2 {
		p := hub.Join()
		id := p.Self()
		s := Serve(p, func(_ context.Context, c string) error {
			mu.Lock()
			pinned[id] = append(pinned[id], c)
			mu.Unlock()
			return nil
		}, quiet)
		t.Cleanup(func() { _ = s.Close() })
		anchors = append(anchors, id)
	}
	gone := hub.Join()
	anchors = append(anchors, gone.Self())
	_ = gone.Close() // an anchor that left: not counted, not fatal

	if n := Request(context.Background(), laptop, anchors, cid, quiet); n != 2 {
		t.Fatalf("Request accepted by %d anchors, want 2", n)
	}
	deadline := time.Now().Add(5 * time.Second)
	for {
		mu.Lock()
		done := len(pinned) == 2
		mu.Unlock()
		if done {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("pinned %v, want the CID at both anchors", pinned)
		}
		time.Sleep(10 * time.Millisecond)
	}
	for id, cids := range pinned {
		if len(cids) != 1 || cids[0] != cid {
			t.Errorf("anchor %s pinned %v, want [%s]", id, cids, cid)
		}
	}
}

func TestServeRejectsMalformedCID(t *testing.T) {
	hub := memnet.NewHub()
	laptop, a := hub.Join(), hub.Join()
	called := false
	s := Serve(a, func(context.Context, string) error { called = true; return nil }, quiet)
	defer s.Close()
	if _, err := laptop.Request(context.Background(), a.Self(), Protocol, []byte("not a cid")); err == nil {
		t.Fatal("malformed CID accepted")
	}
	if called {
		t.Fatal("pin called for a malformed CID")
	}
}

func TestCloseCancelsPins(t *testing.T) {
	hub := memnet.NewHub()
	laptop, a := hub.Join(), hub.Join()
	started := make(chan struct{})
	s := Serve(a, func(ctx context.Context, _ string) error {
		close(started)
		<-ctx.Done()
		return ctx.Err()
	}, quiet)
	if n := Request(context.Background(), laptop, []network.PeerID{a.Self()}, cid, quiet); n != 1 {
		t.Fatalf("Request accepted by %d anchors, want 1", n)
	}
	<-started
	done := make(chan struct{})
	go func() { _ = s.Close(); close(done) }()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("Close did not cancel the pin in progress")
	}
}
