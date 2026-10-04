// Package p2p implements network.Network on libp2p: a libp2p host for
// transport and request/response streams, a Kademlia DHT
// (go-libp2p-kad-dht) for ClosestPeers, and GossipSub (go-libp2p-pubsub)
// for Publish/Subscribe.
package p2p

import (
	"context"
	"errors"
	"log/slog"

	"github.com/lakshyajain-0291/FileNest/node/internal/network"

	// Dependencies of the implementation (workstream W1, docs/PLAN.md).
	_ "github.com/libp2p/go-libp2p"
	_ "github.com/libp2p/go-libp2p-kad-dht"
	_ "github.com/libp2p/go-libp2p-kbucket"
	_ "github.com/libp2p/go-libp2p-pubsub"
	_ "github.com/multiformats/go-multiaddr"
)

// CONTRACT STUB: Config, New, Host.Addrs and the network.Network method set
// are frozen; workstream W1 replaces the bodies and the Host fields.

// Config configures a Host.
type Config struct {
	// ListenAddrs are multiaddrs to listen on, e.g. "/ip4/0.0.0.0/tcp/4001".
	// Empty means "/ip4/127.0.0.1/tcp/0".
	ListenAddrs []string
	// Bootstrap are full multiaddrs (ending in /p2p/<peer-id>) of peers to
	// join through. Empty starts a new network.
	Bootstrap []string
	// IdentityPath is the file holding the peer's Ed25519 private key. It
	// is created on first start so the peer keeps its identifier (and thus
	// its DHT responsibilities) across restarts. Empty means an ephemeral
	// identity.
	IdentityPath string
	// Logger receives operational logs; nil means slog.Default().
	Logger *slog.Logger
}

var errNotImplemented = errors.New("p2p: not implemented")

// Host is a libp2p peer. It implements network.Network.
type Host struct{}

var _ network.Network = (*Host)(nil)

// New starts a libp2p host, joins the FileNest DHT through cfg.Bootstrap
// and returns once the DHT is bootstrapped.
func New(ctx context.Context, cfg Config) (*Host, error) { return nil, errNotImplemented }

// Addrs returns the multiaddrs, including /p2p/<peer-id>, at which other
// peers can reach this host; suitable for their Config.Bootstrap.
func (h *Host) Addrs() []string { return nil }

func (h *Host) Self() network.PeerID { return "" }

func (h *Host) Request(ctx context.Context, to network.PeerID, p network.Protocol, request []byte) ([]byte, error) {
	return nil, errNotImplemented
}

func (h *Host) Handle(p network.Protocol, handler network.Handler) {}

func (h *Host) ClosestPeers(ctx context.Context, key []byte, count int) ([]network.PeerID, error) {
	return nil, errNotImplemented
}

func (h *Host) Publish(ctx context.Context, topic string, data []byte) error {
	return errNotImplemented
}

func (h *Host) Subscribe(topic string, handler func(from network.PeerID, data []byte)) (func(), error) {
	return nil, errNotImplemented
}

func (h *Host) Peers() []network.PeerID { return nil }

func (h *Host) Close() error { return errNotImplemented }
