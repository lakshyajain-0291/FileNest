// Package nettest is the conformance suite for network.Network
// implementations. An implementation's tests call Run with a factory that
// builds connected peers; every implementation must pass it unchanged.
package nettest

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/network"
)

// Factory returns n peers of the implementation under test that can reach
// each other and whose Locator views have converged. It must arrange for the
// peers to be closed when the test ends (t.Cleanup); closing twice must be
// harmless.
type Factory func(t *testing.T, n int) []network.Network

const (
	protoEcho  network.Protocol = "/nettest/echo/1"
	protoFail  network.Protocol = "/nettest/fail/1"
	protoBlock network.Protocol = "/nettest/block/1"
	protoWho   network.Protocol = "/nettest/who/1"
)

// eventually bounds waits for asynchronous effects (gossip mesh formation).
const eventually = 15 * time.Second

// Run executes the conformance suite against newNetwork.
func Run(t *testing.T, newNetwork Factory) {
	t.Run("RequestResponse", func(t *testing.T) { testRequestResponse(t, newNetwork) })
	t.Run("RequestToSelf", func(t *testing.T) { testRequestToSelf(t, newNetwork) })
	t.Run("RemoteError", func(t *testing.T) { testRemoteError(t, newNetwork) })
	t.Run("NoHandler", func(t *testing.T) { testNoHandler(t, newNetwork) })
	t.Run("HandlerRemoval", func(t *testing.T) { testHandlerRemoval(t, newNetwork) })
	t.Run("RequestDeadline", func(t *testing.T) { testRequestDeadline(t, newNetwork) })
	t.Run("MessageSize", func(t *testing.T) { testMessageSize(t, newNetwork) })
	t.Run("ConcurrentRequests", func(t *testing.T) { testConcurrentRequests(t, newNetwork) })
	t.Run("ClosestPeersAgree", func(t *testing.T) { testClosestPeersAgree(t, newNetwork) })
	t.Run("PublishSubscribe", func(t *testing.T) { testPublishSubscribe(t, newNetwork) })
	t.Run("Close", func(t *testing.T) { testClose(t, newNetwork) })
}

func ctxTimeout(t *testing.T, d time.Duration) context.Context {
	ctx, cancel := context.WithTimeout(context.Background(), d)
	t.Cleanup(cancel)
	return ctx
}

func echo(_ context.Context, _ network.PeerID, req []byte) ([]byte, error) {
	return req, nil
}

func testRequestResponse(t *testing.T, newNetwork Factory) {
	peers := newNetwork(t, 2)
	a, b := peers[0], peers[1]
	b.Handle(protoEcho, echo)
	b.Handle(protoWho, func(_ context.Context, from network.PeerID, _ []byte) ([]byte, error) {
		return []byte(from), nil
	})

	resp, err := a.Request(ctxTimeout(t, 10*time.Second), b.Self(), protoEcho, []byte("ping"))
	if err != nil {
		t.Fatalf("Request: %v", err)
	}
	if string(resp) != "ping" {
		t.Fatalf("response = %q, want %q", resp, "ping")
	}

	resp, err = a.Request(ctxTimeout(t, 10*time.Second), b.Self(), protoWho, nil)
	if err != nil {
		t.Fatalf("Request: %v", err)
	}
	if network.PeerID(resp) != a.Self() {
		t.Fatalf("handler saw from = %q, want %q", resp, a.Self())
	}

	resp, err = a.Request(ctxTimeout(t, 10*time.Second), b.Self(), protoEcho, nil)
	if err != nil || len(resp) != 0 {
		t.Fatalf("empty request: resp=%q err=%v, want empty response", resp, err)
	}
}

func testRequestToSelf(t *testing.T, newNetwork Factory) {
	a := newNetwork(t, 1)[0]
	a.Handle(protoWho, func(_ context.Context, from network.PeerID, _ []byte) ([]byte, error) {
		return []byte(from), nil
	})
	resp, err := a.Request(ctxTimeout(t, 10*time.Second), a.Self(), protoWho, nil)
	if err != nil {
		t.Fatalf("Request to self: %v", err)
	}
	if network.PeerID(resp) != a.Self() {
		t.Fatalf("from = %q, want self %q", resp, a.Self())
	}
}

func testRemoteError(t *testing.T, newNetwork Factory) {
	peers := newNetwork(t, 2)
	a, b := peers[0], peers[1]
	b.Handle(protoFail, func(context.Context, network.PeerID, []byte) ([]byte, error) {
		return nil, errors.New("deliberate failure")
	})
	_, err := a.Request(ctxTimeout(t, 10*time.Second), b.Self(), protoFail, []byte("x"))
	var re *network.RemoteError
	if !errors.As(err, &re) {
		t.Fatalf("err = %v, want *RemoteError", err)
	}
	if !strings.Contains(re.Message, "deliberate failure") {
		t.Fatalf("RemoteError.Message = %q, want it to carry the handler error", re.Message)
	}
}

func testNoHandler(t *testing.T, newNetwork Factory) {
	peers := newNetwork(t, 2)
	_, err := peers[0].Request(ctxTimeout(t, 10*time.Second), peers[1].Self(), "/nettest/absent/1", nil)
	if !errors.Is(err, network.ErrNoHandler) {
		t.Fatalf("err = %v, want ErrNoHandler", err)
	}
}

func testHandlerRemoval(t *testing.T, newNetwork Factory) {
	peers := newNetwork(t, 2)
	a, b := peers[0], peers[1]
	b.Handle(protoEcho, echo)
	if _, err := a.Request(ctxTimeout(t, 10*time.Second), b.Self(), protoEcho, nil); err != nil {
		t.Fatalf("Request before removal: %v", err)
	}
	b.Handle(protoEcho, nil)
	if _, err := a.Request(ctxTimeout(t, 10*time.Second), b.Self(), protoEcho, nil); !errors.Is(err, network.ErrNoHandler) {
		t.Fatalf("after removal err = %v, want ErrNoHandler", err)
	}
}

func testRequestDeadline(t *testing.T, newNetwork Factory) {
	peers := newNetwork(t, 2)
	a, b := peers[0], peers[1]
	release := make(chan struct{})
	t.Cleanup(func() { close(release) })
	cancelled := make(chan struct{}, 1)
	b.Handle(protoBlock, func(ctx context.Context, _ network.PeerID, _ []byte) ([]byte, error) {
		select {
		case <-ctx.Done():
			cancelled <- struct{}{}
		case <-release:
		}
		return nil, nil
	})

	start := time.Now()
	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
	defer cancel()
	_, err := a.Request(ctx, b.Self(), protoBlock, nil)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v, want context.DeadlineExceeded", err)
	}
	if elapsed := time.Since(start); elapsed > 5*time.Second {
		t.Fatalf("Request returned after %v, want promptly after the deadline", elapsed)
	}
	select {
	case <-cancelled:
	case <-time.After(eventually):
		t.Fatalf("handler context was not cancelled after the requester gave up")
	}
}

func testMessageSize(t *testing.T, newNetwork Factory) {
	peers := newNetwork(t, 2)
	a, b := peers[0], peers[1]
	b.Handle(protoEcho, echo)

	big := bytes.Repeat([]byte{0xAB}, network.MaxMessageSize)
	resp, err := a.Request(ctxTimeout(t, 30*time.Second), b.Self(), protoEcho, big)
	if err != nil {
		t.Fatalf("Request with MaxMessageSize payload: %v", err)
	}
	if !bytes.Equal(resp, big) {
		t.Fatalf("MaxMessageSize payload corrupted in transit")
	}

	_, err = a.Request(ctxTimeout(t, 30*time.Second), b.Self(), protoEcho, append(big, 0))
	if !errors.Is(err, network.ErrTooLarge) {
		t.Fatalf("oversized request err = %v, want ErrTooLarge", err)
	}
}

func testConcurrentRequests(t *testing.T, newNetwork Factory) {
	peers := newNetwork(t, 3)
	for _, p := range peers {
		p.Handle(protoEcho, echo)
	}
	const perPair = 20
	var wg sync.WaitGroup
	errs := make(chan error, len(peers)*len(peers)*perPair)
	for _, from := range peers {
		for _, to := range peers {
			for i := range perPair {
				wg.Add(1)
				go func() {
					defer wg.Done()
					msg := []byte(fmt.Sprintf("%s->%s#%d", from.Self(), to.Self(), i))
					resp, err := from.Request(ctxTimeout(t, 20*time.Second), to.Self(), protoEcho, msg)
					if err == nil && !bytes.Equal(resp, msg) {
						err = fmt.Errorf("response %q, want %q", resp, msg)
					}
					if err != nil {
						errs <- err
					}
				}()
			}
		}
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
}

func testClosestPeersAgree(t *testing.T, newNetwork Factory) {
	const n = 6
	peers := newNetwork(t, n)
	all := make([]network.PeerID, n)
	for i, p := range peers {
		all[i] = p.Self()
	}
	selfClosest := map[network.PeerID]bool{}

	for k := range 40 {
		key := []byte(fmt.Sprintf("nettest-key-%d", k))
		var reference []network.PeerID
		for i, p := range peers {
			got, err := p.ClosestPeers(ctxTimeout(t, 20*time.Second), key, 3)
			if err != nil {
				t.Fatalf("ClosestPeers: %v", err)
			}
			if len(got) != 3 {
				t.Fatalf("ClosestPeers returned %d peers, want 3", len(got))
			}
			seen := map[network.PeerID]bool{}
			for _, id := range got {
				if seen[id] || !slices.Contains(all, id) {
					t.Fatalf("ClosestPeers = %v: duplicate or unknown peer %q", got, id)
				}
				seen[id] = true
			}
			if i == 0 {
				reference = got
			} else if !slices.Equal(got, reference) {
				t.Fatalf("key %q: peer %d sees %v, peer 0 sees %v; responsibility must agree", key, i, got, reference)
			}
		}
		selfClosest[reference[0]] = true
		if got, _ := peers[0].ClosestPeers(ctxTimeout(t, 20*time.Second), key, 2*n); len(got) != n {
			t.Fatalf("ClosestPeers(count > n) returned %d peers, want all %d", len(got), n)
		}
	}
	// Over 40 keys every peer should be primary for some key, including the
	// asker itself: the local peer is a candidate like any other.
	if len(selfClosest) < n/2 {
		t.Fatalf("only %d distinct primaries over 40 keys; is the local peer excluded?", len(selfClosest))
	}
}

func testPublishSubscribe(t *testing.T, newNetwork Factory) {
	peers := newNetwork(t, 3)
	const topic = "nettest/topic/1"
	type delivery struct {
		to   int
		from network.PeerID
		data string
	}
	got := make(chan delivery, 1024)
	for i, p := range peers {
		cancel, err := p.Subscribe(topic, func(from network.PeerID, data []byte) {
			got <- delivery{i, from, string(data)}
		})
		if err != nil {
			t.Fatalf("Subscribe: %v", err)
		}
		t.Cleanup(cancel)
	}

	// Mesh formation is asynchronous in real pub/sub systems: keep
	// publishing until both other peers have received a message.
	received := map[int]bool{}
	deadline := time.After(eventually)
	tick := time.NewTicker(200 * time.Millisecond)
	defer tick.Stop()
	for seq := 0; len(received) < 2; seq++ {
		if err := peers[0].Publish(ctxTimeout(t, 5*time.Second), topic, []byte(fmt.Sprint("m", seq))); err != nil {
			t.Fatalf("Publish: %v", err)
		}
	drain:
		for {
			select {
			case d := <-got:
				if d.to == 0 {
					t.Fatalf("publisher received its own message %q", d.data)
				}
				if d.from != peers[0].Self() {
					t.Fatalf("delivery from = %q, want %q", d.from, peers[0].Self())
				}
				received[d.to] = true
			case <-tick.C:
				break drain
			case <-deadline:
				t.Fatalf("subscribers that received a message: %v, want peers 1 and 2", received)
			}
		}
	}
}

func testClose(t *testing.T, newNetwork Factory) {
	peers := newNetwork(t, 2)
	a, b := peers[0], peers[1]
	b.Handle(protoEcho, echo)
	if _, err := a.Request(ctxTimeout(t, 10*time.Second), b.Self(), protoEcho, nil); err != nil {
		t.Fatalf("Request before close: %v", err)
	}
	if err := b.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := b.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if _, err := a.Request(ctxTimeout(t, 10*time.Second), b.Self(), protoEcho, nil); err == nil {
		t.Fatalf("Request to closed peer succeeded")
	}
	if _, err := b.Request(ctxTimeout(t, 10*time.Second), a.Self(), protoEcho, nil); !errors.Is(err, network.ErrClosed) {
		t.Fatalf("Request from closed peer err = %v, want ErrClosed", err)
	}
	if err := b.Publish(ctxTimeout(t, 10*time.Second), "nettest/topic/1", nil); !errors.Is(err, network.ErrClosed) {
		t.Fatalf("Publish on closed peer err = %v, want ErrClosed", err)
	}
}
