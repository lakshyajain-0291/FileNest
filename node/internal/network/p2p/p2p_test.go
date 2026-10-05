package p2p

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/network"
	"github.com/lakshyajain-0291/FileNest/node/internal/network/nettest"

	"github.com/libp2p/go-libp2p"
	lpnet "github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/protocol"
)

const (
	protoEcho  network.Protocol = "/p2ptest/echo/1"
	protoBlock network.Protocol = "/p2ptest/block/1"
)

func echo(_ context.Context, _ network.PeerID, req []byte) ([]byte, error) {
	return req, nil
}

func ctxTimeout(t *testing.T, d time.Duration) context.Context {
	ctx, cancel := context.WithTimeout(context.Background(), d)
	t.Cleanup(cancel)
	return ctx
}

// newHost starts a host on the default loopback address, with extra libp2p
// options, and closes it when the test ends.
func newHost(t *testing.T, cfg Config, extra ...libp2p.Option) *Host {
	t.Helper()
	h, err := start(ctxTimeout(t, 30*time.Second), cfg, extra...)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(func() { _ = h.Close() })
	return h
}

// newNetwork starts n hosts with ephemeral identities, bootstraps hosts
// 2..n from host 1 and waits until every routing table holds the other n-1
// peers, so that lookups from any peer see the same membership.
func newNetwork(t *testing.T, n int) []*Host {
	t.Helper()
	hosts := make([]*Host, n)
	for i := range hosts {
		var cfg Config
		if i > 0 {
			cfg.Bootstrap = hosts[0].Addrs()
		}
		hosts[i] = newHost(t, cfg)
	}
	awaitRoutingTables(t, hosts)
	return hosts
}

// awaitRoutingTables waits until every routing table holds all other hosts.
func awaitRoutingTables(t *testing.T, hosts []*Host) {
	t.Helper()
	deadline := time.Now().Add(20 * time.Second)
	for !routingTablesComplete(hosts) {
		if time.Now().After(deadline) {
			t.Fatalf("routing tables did not converge on all %d peers", len(hosts))
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func routingTablesComplete(hosts []*Host) bool {
	for _, h := range hosts {
		for _, o := range hosts {
			if o != h && h.dht.RoutingTable().Find(o.id) == "" {
				return false
			}
		}
	}
	return true
}

func TestConformance(t *testing.T) {
	nettest.Run(t, func(t *testing.T, n int) []network.Network {
		hosts := newNetwork(t, n)
		peers := make([]network.Network, n)
		for i, h := range hosts {
			peers[i] = h
		}
		return peers
	})
}

func TestIdentityPersists(t *testing.T) {
	path := filepath.Join(t.TempDir(), "state", "peer.key")
	first := newHost(t, Config{IdentityPath: path})
	if err := first.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if runtime.GOOS != "windows" { // Windows has no Unix permission bits
		info, err := os.Stat(path)
		if err != nil {
			t.Fatalf("identity file: %v", err)
		}
		if perm := info.Mode().Perm(); perm != 0o600 {
			t.Fatalf("identity file mode = %v, want 0600", perm)
		}
	}
	second := newHost(t, Config{IdentityPath: path})
	if second.Self() != first.Self() {
		t.Fatalf("restarted with %s, want the persisted identity %s", second.Self(), first.Self())
	}
	if a, b := newHost(t, Config{}), newHost(t, Config{}); a.Self() == b.Self() {
		t.Fatalf("two ephemeral hosts share an identity")
	}
}

func TestIdentityRejectsCorruptFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "peer.key")
	if err := os.WriteFile(path, []byte("not a key"), 0o600); err != nil {
		t.Fatal(err)
	}
	if h, err := New(ctxTimeout(t, 10*time.Second), Config{IdentityPath: path}); err == nil {
		_ = h.Close()
		t.Fatalf("New accepted a corrupt identity file")
	}
}

func TestNewRejectsBadBootstrap(t *testing.T) {
	gone := newHost(t, Config{})
	goneAddrs := gone.Addrs()
	if err := gone.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	for name, bootstrap := range map[string][]string{
		"malformed":   {"not-a-multiaddr"},
		"no peer id":  {"/ip4/127.0.0.1/tcp/1"},
		"unreachable": goneAddrs,
	} {
		t.Run(name, func(t *testing.T) {
			if h, err := New(ctxTimeout(t, 20*time.Second), Config{Bootstrap: bootstrap}); err == nil {
				_ = h.Close()
				t.Fatalf("New(Bootstrap: %q) succeeded", bootstrap)
			}
		})
	}
}

// A leaf answers a client it has never met: a knows c only by its ID and
// must find c's address through the DHT (a–b and b–c are connected).
func TestRequestToPeerKnownOnlyByID(t *testing.T) {
	b := newHost(t, Config{})
	a := newHost(t, Config{Bootstrap: b.Addrs()})
	c := newHost(t, Config{Bootstrap: b.Addrs()})
	c.Handle(protoEcho, echo)
	forget(a, c, []*Host{a, b, c})

	resp, err := a.Request(ctxTimeout(t, 20*time.Second), c.Self(), protoEcho, []byte("hello"))
	if err != nil {
		t.Fatalf("Request to a peer known only by ID: %v", err)
	}
	if string(resp) != "hello" {
		t.Fatalf("response = %q, want %q", resp, "hello")
	}
}

// forget makes a forget everything about b but its ID. The DHT may already
// have introduced a to b while filling the routing tables. It waits for the
// refreshes started by joining first: a lookup that just reached b re-adds
// it to a's routing table asynchronously, and a table entry without an
// address is a state a real peer never gets into.
func forget(a, b *Host, all []*Host) {
	for _, h := range all {
		<-h.dht.RefreshRoutingTable() // only completion matters, not lookup errors
	}
	_ = a.host.Network().ClosePeer(b.id)
	a.host.Peerstore().ClearAddrs(b.id)
	a.dht.RoutingTable().RemovePeer(b.id)
}

func TestRequestToUnknownPeer(t *testing.T) {
	hosts := newNetwork(t, 2)
	stranger := newHost(t, Config{}) // never joined the network
	_, err := hosts[0].Request(ctxTimeout(t, 20*time.Second), stranger.Self(), protoEcho, nil)
	if !errors.Is(err, network.ErrUnreachable) {
		t.Fatalf("err = %v, want ErrUnreachable", err)
	}
	_, err = hosts[0].Request(ctxTimeout(t, 20*time.Second), "not-a-peer-id", protoEcho, nil)
	if !errors.Is(err, network.ErrUnreachable) {
		t.Fatalf("malformed ID: err = %v, want ErrUnreachable", err)
	}
}

func TestHandlerPanic(t *testing.T) {
	hosts := newNetwork(t, 2)
	a, b := hosts[0], hosts[1]
	for _, h := range hosts {
		h.Handle(protoEcho, func(context.Context, network.PeerID, []byte) ([]byte, error) {
			panic("deliberate panic")
		})
	}
	for _, to := range []*Host{b, a} {
		_, err := a.Request(ctxTimeout(t, 10*time.Second), to.Self(), protoEcho, nil)
		var re *network.RemoteError
		if !errors.As(err, &re) || !strings.Contains(re.Message, "deliberate panic") {
			t.Fatalf("request to %s: err = %v, want *RemoteError carrying the panic", to.Self(), err)
		}
	}
	b.Handle(protoEcho, echo)
	if _, err := a.Request(ctxTimeout(t, 10*time.Second), b.Self(), protoEcho, nil); err != nil {
		t.Fatalf("Request after a handler panic: %v", err)
	}
}

func TestResponseTooLarge(t *testing.T) {
	hosts := newNetwork(t, 2)
	for _, h := range hosts {
		h.Handle(protoEcho, func(context.Context, network.PeerID, []byte) ([]byte, error) {
			return make([]byte, network.MaxMessageSize+1), nil
		})
	}
	for _, to := range hosts {
		_, err := hosts[0].Request(ctxTimeout(t, 30*time.Second), to.Self(), protoEcho, nil)
		if !errors.Is(err, network.ErrTooLarge) {
			t.Fatalf("request to %s: err = %v, want ErrTooLarge", to.Self(), err)
		}
	}
}

// A peer that ignores the limit is cut off before its payload is read.
func TestOversizedRequestFrameRejected(t *testing.T) {
	hosts := newNetwork(t, 2)
	a, b := hosts[0], hosts[1]
	called := make(chan struct{}, 1)
	b.Handle(protoEcho, func(context.Context, network.PeerID, []byte) ([]byte, error) {
		called <- struct{}{}
		return nil, nil
	})

	s, err := a.host.NewStream(ctxTimeout(t, 10*time.Second), b.id, protocol.ID(protoEcho))
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	defer s.Reset()
	if _, err := s.Write(binary.AppendUvarint(nil, network.MaxMessageSize+1)); err != nil {
		t.Fatalf("Write: %v", err)
	}
	if _, err := s.Read(make([]byte, 1)); !errors.Is(err, lpnet.ErrReset) {
		t.Fatalf("Read err = %v, want a stream reset", err)
	}
	select {
	case <-called:
		t.Fatalf("handler invoked for an oversized request")
	default:
	}
}

// blockingHandler blocks until its context ends and reports that on done.
func blockingHandler(started, done chan<- struct{}) network.Handler {
	return func(ctx context.Context, _ network.PeerID, _ []byte) ([]byte, error) {
		started <- struct{}{}
		<-ctx.Done()
		done <- struct{}{}
		return nil, ctx.Err()
	}
}

func TestCloseDuringRequest(t *testing.T) {
	await := func(t *testing.T, c <-chan struct{}, what string) {
		t.Helper()
		select {
		case <-c:
		case <-time.After(10 * time.Second):
			t.Fatalf("timed out waiting for %s", what)
		}
	}

	t.Run("RequesterCloses", func(t *testing.T) {
		hosts := newNetwork(t, 2)
		a, b := hosts[0], hosts[1]
		started, done := make(chan struct{}, 1), make(chan struct{}, 1)
		b.Handle(protoBlock, blockingHandler(started, done))
		errc := make(chan error, 1)
		go func() {
			_, err := a.Request(context.Background(), b.Self(), protoBlock, nil)
			errc <- err
		}()
		await(t, started, "the handler to start")
		if err := a.Close(); err != nil {
			t.Fatalf("Close: %v", err)
		}
		if err := <-errc; !errors.Is(err, network.ErrClosed) {
			t.Fatalf("in-flight Request err = %v, want ErrClosed", err)
		}
		await(t, done, "the remote handler's context to be cancelled")
	})

	t.Run("ResponderCloses", func(t *testing.T) {
		hosts := newNetwork(t, 2)
		a, b := hosts[0], hosts[1]
		started, done := make(chan struct{}, 1), make(chan struct{}, 1)
		b.Handle(protoBlock, blockingHandler(started, done))
		errc := make(chan error, 1)
		go func() {
			_, err := a.Request(context.Background(), b.Self(), protoBlock, nil)
			errc <- err
		}()
		await(t, started, "the handler to start")
		if err := b.Close(); err != nil {
			t.Fatalf("Close: %v", err)
		}
		await(t, done, "the handler's context to be cancelled")
		if err := <-errc; !errors.Is(err, network.ErrUnreachable) {
			t.Fatalf("Request to a closing peer err = %v, want ErrUnreachable", err)
		}
	})

	t.Run("SelfRequest", func(t *testing.T) {
		a := newHost(t, Config{})
		started, done := make(chan struct{}, 1), make(chan struct{}, 1)
		a.Handle(protoBlock, blockingHandler(started, done))
		errc := make(chan error, 1)
		go func() {
			_, err := a.Request(context.Background(), a.Self(), protoBlock, nil)
			errc <- err
		}()
		await(t, started, "the handler to start")
		if err := a.Close(); err != nil {
			t.Fatalf("Close: %v", err)
		}
		if err := <-errc; !errors.Is(err, network.ErrClosed) {
			t.Fatalf("in-flight self Request err = %v, want ErrClosed", err)
		}
		await(t, done, "the handler's context to be cancelled")
	})
}

func TestClosestPeersAlone(t *testing.T) {
	a := newHost(t, Config{})
	got, err := a.ClosestPeers(ctxTimeout(t, 10*time.Second), []byte("key"), 3)
	if err != nil {
		t.Fatalf("ClosestPeers: %v", err)
	}
	if !slices.Equal(got, []network.PeerID{a.Self()}) {
		t.Fatalf("ClosestPeers = %v, want only the local peer", got)
	}
	if got, err := a.ClosestPeers(ctxTimeout(t, 10*time.Second), []byte("key"), 0); err != nil || len(got) != 0 {
		t.Fatalf("ClosestPeers(count 0) = %v, %v; want none", got, err)
	}
	if err := a.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if _, err := a.ClosestPeers(ctxTimeout(t, 10*time.Second), []byte("key"), 3); !errors.Is(err, network.ErrClosed) {
		t.Fatalf("ClosestPeers after Close err = %v, want ErrClosed", err)
	}
}

// Pub/sub carries payloads up to network.MaxMessageSize, beyond GossipSub's
// default 1 MiB limit, and refuses larger ones.
func TestPublishMaxMessageSize(t *testing.T) {
	hosts := newNetwork(t, 2)
	a, b := hosts[0], hosts[1]
	const topic = "p2ptest/big/1"
	big := bytes.Repeat([]byte{0xCD}, network.MaxMessageSize)
	got := make(chan []byte, 16)
	cancel, err := b.Subscribe(topic, func(_ network.PeerID, data []byte) { got <- data })
	if err != nil {
		t.Fatalf("Subscribe: %v", err)
	}
	defer cancel()
	defer cancel() // cancelling twice is harmless

	if err := a.Publish(ctxTimeout(t, 5*time.Second), topic, append(big, 0)); !errors.Is(err, network.ErrTooLarge) {
		t.Fatalf("oversized Publish err = %v, want ErrTooLarge", err)
	}
	deadline := time.After(15 * time.Second)
	for {
		if err := a.Publish(ctxTimeout(t, 5*time.Second), topic, big); err != nil {
			t.Fatalf("Publish: %v", err)
		}
		select {
		case data := <-got:
			if !bytes.Equal(data, big) {
				t.Fatalf("MaxMessageSize payload corrupted in transit")
			}
			return
		case <-time.After(500 * time.Millisecond):
		case <-deadline:
			t.Fatalf("MaxMessageSize message never delivered")
		}
	}
}
