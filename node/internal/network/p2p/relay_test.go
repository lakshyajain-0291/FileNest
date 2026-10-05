package p2p

import (
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/network"
	"github.com/lakshyajain-0291/FileNest/node/internal/network/nettest"

	"github.com/libp2p/go-libp2p"
	"github.com/libp2p/go-libp2p/core/control"
	lpnet "github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
	ma "github.com/multiformats/go-multiaddr"
)

// firewall is a connection gater that refuses every inbound connection that
// does not come through a relay, like a host firewall that drops inbound
// connections: the host can dial out, but others reach it only through the
// relays it holds a reservation on.
type firewall struct{}

func (firewall) InterceptPeerDial(peer.ID) bool               { return true }
func (firewall) InterceptAddrDial(peer.ID, ma.Multiaddr) bool { return true }
func (firewall) InterceptAccept(c lpnet.ConnMultiaddrs) bool  { return isRelayed(c.RemoteMultiaddr()) }
func (firewall) InterceptSecured(lpnet.Direction, peer.ID, lpnet.ConnMultiaddrs) bool {
	return true
}
func (firewall) InterceptUpgraded(lpnet.Conn) (bool, control.DisconnectReason) { return true, 0 }

// behindFirewall puts a host behind a firewall.
var behindFirewall = libp2p.ConnectionGater(firewall{})

// TestConformanceMixed runs the conformance suite on a network in which
// some peers can be reached only through relays.
func TestConformanceMixed(t *testing.T) {
	nettest.Run(t, func(t *testing.T, n int) []network.Network {
		hosts := newMixedNetwork(t, n)
		peers := make([]network.Network, n)
		for i, h := range hosts {
			peers[i] = h
		}
		return peers
	})
}

// newMixedNetwork starts a network of two relays, two firewalled hosts
// holding reservations on both, and plain hosts, at least six hosts in all,
// waits until every routing table holds every other host, and returns n
// hosts, the firewalled ones first. The suite's two-peer tests then run
// between two firewalled hosts, so that every request crosses a relay, and
// its six-peer test covers the whole network.
func newMixedNetwork(t *testing.T, n int) []*Host {
	t.Helper()
	relay1 := newHost(t, Config{RelayService: true})
	relay2 := newHost(t, Config{RelayService: true, Bootstrap: relay1.Addrs()})
	relays := append(relay1.Addrs(), relay2.Addrs()...)
	firewalled := func() *Host {
		return newHost(t, Config{Bootstrap: relay1.Addrs(), Relays: relays}, behindFirewall)
	}
	plain := func() *Host { return newHost(t, Config{Bootstrap: relay1.Addrs()}) }

	hosts := []*Host{firewalled(), firewalled(), plain(), relay1, relay2, plain()}
	for len(hosts) < n {
		hosts = append(hosts, plain())
	}
	awaitRoutingTables(t, hosts)
	return hosts[:n]
}

// relayNetwork starts a relay, a firewalled host holding a reservation on
// it and a plain host, both bootstrapped from the relay.
func relayNetwork(t *testing.T) (relay, firewalled, plain *Host) {
	t.Helper()
	relay = newHost(t, Config{RelayService: true})
	firewalled = newHost(t, Config{Bootstrap: relay.Addrs(), Relays: relay.Addrs()}, behindFirewall)
	plain = newHost(t, Config{Bootstrap: relay.Addrs()})
	awaitRoutingTables(t, []*Host{relay, firewalled, plain})
	return relay, firewalled, plain
}

// requireRelayed fails unless from is connected to to through relays only,
// by ordinary (not limited) connections.
func requireRelayed(t *testing.T, from, to *Host) {
	t.Helper()
	conns := from.host.Network().ConnsToPeer(to.id)
	if len(conns) == 0 {
		t.Fatalf("no connection to %s", to.Self())
	}
	for _, c := range conns {
		if !isRelayed(c.RemoteMultiaddr()) {
			t.Fatalf("connection over %s, want relayed connections only", c.RemoteMultiaddr())
		}
		if c.Stat().Limited {
			t.Fatalf("relayed connection over %s is limited", c.RemoteMultiaddr())
		}
	}
	if got := from.host.Network().Connectedness(to.id); got != lpnet.Connected {
		t.Fatalf("connectedness = %v, want %v", got, lpnet.Connected)
	}
}

func TestRequestThroughRelay(t *testing.T) {
	// A plain host requests a firewalled host it has never been connected
	// to: it finds the relayed address in the DHT and reaches the host
	// through the relay. Request and the DHT open streams without
	// network.WithAllowLimitedConn, so both succeed only because the
	// relayed connection is not limited.
	t.Run("PlainToFirewalled", func(t *testing.T) {
		relay, fw, plain := relayNetwork(t)
		fw.Handle(protoEcho, echo)
		forget(plain, fw, []*Host{relay, fw, plain})

		resp, err := plain.Request(ctxTimeout(t, 20*time.Second), fw.Self(), protoEcho, []byte("hello"))
		if err != nil {
			t.Fatalf("Request to a firewalled host: %v", err)
		}
		if string(resp) != "hello" {
			t.Fatalf("response = %q, want %q", resp, "hello")
		}
		requireRelayed(t, plain, fw)
		if err := plain.dht.Ping(ctxTimeout(t, 10*time.Second), fw.id); err != nil {
			t.Fatalf("DHT request over the relayed connection: %v", err)
		}
		requireRelayed(t, plain, fw)
	})

	// A firewalled host requests a plain host it has never been connected
	// to: it dials out directly.
	t.Run("FirewalledToPlain", func(t *testing.T) {
		relay, fw, plain := relayNetwork(t)
		plain.Handle(protoEcho, echo)
		forget(fw, plain, []*Host{relay, fw, plain})

		resp, err := fw.Request(ctxTimeout(t, 20*time.Second), plain.Self(), protoEcho, []byte("hello"))
		if err != nil {
			t.Fatalf("Request from a firewalled host: %v", err)
		}
		if string(resp) != "hello" {
			t.Fatalf("response = %q, want %q", resp, "hello")
		}
		for _, c := range fw.host.Network().ConnsToPeer(plain.id) {
			if isRelayed(c.RemoteMultiaddr()) {
				t.Fatalf("connection over %s, want a direct connection", c.RemoteMultiaddr())
			}
		}
	})
}

// advertisesRelayed reports whether h advertises an address through a relay.
func advertisesRelayed(h *Host) bool {
	return slices.ContainsFunc(h.host.Addrs(), isRelayed)
}

// awaitCondition fails the test unless cond becomes true within 20 s.
func awaitCondition(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(20 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting until %s", what)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// A firewalled host notices that its relay went away, stops advertising
// addresses through it, wins a reservation back once the relay restarts
// (same identity and address), and is reachable through it again.
func TestReservationAfterRelayRestart(t *testing.T) {
	relayCfg := Config{RelayService: true, IdentityPath: filepath.Join(t.TempDir(), "relay.key")}
	relay := newHost(t, relayCfg)
	relayCfg.ListenAddrs = []string{relay.host.Addrs()[0].String()} // the same port after the restart
	fw := newHost(t, Config{Relays: relay.Addrs()}, behindFirewall)
	fw.Handle(protoEcho, echo)

	if err := relay.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	awaitCondition(t, "the firewalled host withdraws its relayed addresses", func() bool { return !advertisesRelayed(fw) })
	newHost(t, relayCfg)
	awaitCondition(t, "the firewalled host advertises relayed addresses again", func() bool { return advertisesRelayed(fw) })

	// The plain host knows the firewalled host only by its relayed
	// addresses and has never tried them, so no dial backoff interferes.
	plain := newHost(t, Config{})
	for _, a := range fw.Addrs() {
		if isRelayed(ma.StringCast(a)) {
			info, err := peer.AddrInfoFromString(a)
			if err != nil {
				t.Fatal(err)
			}
			plain.host.Peerstore().AddAddrs(info.ID, info.Addrs, time.Minute)
		}
	}
	if _, err := plain.Request(ctxTimeout(t, 20*time.Second), fw.Self(), protoEcho, nil); err != nil {
		t.Fatalf("Request through the restarted relay: %v", err)
	}
	requireRelayed(t, plain, fw)
}

// Every firewalled peer of one machine reserves from the same address; the
// relay must accept more of them than go-libp2p's default of 8 per IP (the
// experiment runs 10 on one laptop).
func TestRelayReservationsFromOneAddress(t *testing.T) {
	relay := newHost(t, Config{RelayService: true})
	for range 12 {
		newHost(t, Config{Relays: relay.Addrs()}, behindFirewall)
	}
}

func TestNewRejectsBadRelayConfig(t *testing.T) {
	relay := newHost(t, Config{RelayService: true})
	notRelay := newHost(t, Config{})
	gone := newHost(t, Config{RelayService: true})
	goneAddrs := gone.Addrs()
	if err := gone.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	for name, tc := range map[string]struct {
		cfg  Config
		want string // in the error
	}{
		"relay service with relays": {Config{RelayService: true, Relays: relay.Addrs()}, "mutually exclusive"},
		"malformed":                 {Config{Relays: []string{"not-a-multiaddr"}}, "relay address"},
		"no peer id":                {Config{Relays: []string{"/ip4/127.0.0.1/tcp/1"}}, "/p2p/<peer-id>"},
		"no address":                {Config{Relays: []string{"/p2p/" + relay.id.String()}}, "no address"},
		"not a relay":               {Config{Relays: notRelay.Addrs()}, notRelay.id.String()},
		"unreachable":               {Config{Relays: goneAddrs}, gone.id.String()},
	} {
		t.Run(name, func(t *testing.T) {
			h, err := New(ctxTimeout(t, 3*time.Second), tc.cfg)
			if err == nil {
				_ = h.Close()
				t.Fatalf("New(%+v) succeeded", tc.cfg)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("New: %v; want an error mentioning %q", err, tc.want)
			}
		})
	}
}

// The resource manager admits many connections with one address, which
// go-libp2p's default refuses after 8 at a time (or 16 in quick succession)
// for any address but loopback.
func TestResourceManagerConnectionsPerAddress(t *testing.T) {
	rm, err := newResourceManager()
	if err != nil {
		t.Fatalf("newResourceManager: %v", err)
	}
	defer rm.Close()
	server := ma.StringCast("/ip4/192.0.2.10/tcp/4201")
	for i := range 64 {
		dir := lpnet.DirOutbound
		if i%2 == 0 {
			dir = lpnet.DirInbound
		}
		scope, err := rm.OpenConnection(dir, true, server)
		if err != nil {
			t.Fatalf("connection %d with %s: %v", i+1, server, err)
		}
		defer scope.Done()
	}
}

// A firewalled host accepts no direct connection, which the mixed
// network's tests rely on.
func TestFirewallRejectsDirectConnections(t *testing.T) {
	_, fw, plain := relayNetwork(t)
	direct := slices.DeleteFunc(slices.Clone(fw.host.Addrs()), isRelayed)
	if len(direct) == 0 {
		t.Fatalf("firewalled host advertises no direct address: %v", fw.host.Addrs())
	}
	_ = plain.host.Network().ClosePeer(fw.id)
	plain.host.Peerstore().AddAddrs(fw.id, direct, time.Minute)
	ctx := lpnet.WithForceDirectDial(ctxTimeout(t, 10*time.Second), "test")
	if c, err := plain.host.Network().DialPeer(ctx, fw.id); err == nil {
		t.Fatalf("direct connection to a firewalled host over %s", c.RemoteMultiaddr())
	}
}
