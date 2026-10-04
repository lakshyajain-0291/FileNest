// Package p2p implements network.Network on libp2p: a libp2p host for
// transport and request/response streams, a Kademlia DHT
// (go-libp2p-kad-dht) for ClosestPeers, and GossipSub (go-libp2p-pubsub)
// for Publish/Subscribe.
//
// The DHT runs in server mode under the protocol prefix "/filenest", so a
// FileNest network is a private DHT that never mixes with the public IPFS
// one. The host is wrapped in a routed host backed by that DHT: Request can
// reach a peer known only by its identifier (a leaf answering a client it has
// never met) because missing addresses are looked up in the DHT.
package p2p

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"sync"
	"sync/atomic"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/network"

	"github.com/libp2p/go-libp2p"
	dht "github.com/libp2p/go-libp2p-kad-dht"
	kb "github.com/libp2p/go-libp2p-kbucket"
	pubsub "github.com/libp2p/go-libp2p-pubsub"
	"github.com/libp2p/go-libp2p/core/peer"
	"github.com/libp2p/go-libp2p/core/protocol"
	routedhost "github.com/libp2p/go-libp2p/p2p/host/routed"
	ma "github.com/multiformats/go-multiaddr"
)

const (
	// defaultListenAddr is used when Config.ListenAddrs is empty.
	defaultListenAddr = "/ip4/127.0.0.1/tcp/0"

	// dhtPrefix makes the DHT protocol /filenest/kad/1.0.0.
	dhtPrefix protocol.ID = "/filenest"

	// joinTimeout bounds how long New waits for a bootstrap peer to enter
	// the routing table, so that a caller passing a context without a
	// deadline still gets an error instead of hanging.
	joinTimeout = 30 * time.Second
	// joinPoll is how often New checks the routing table while joining.
	joinPoll = 20 * time.Millisecond

	// pubsubEnvelope is the room a pub/sub RPC needs around a payload
	// (publisher identity, sequence number, signature, topic name), so that
	// payloads of up to network.MaxMessageSize are carried as the contract
	// requires; GossipSub's own default limit is 1 MiB.
	pubsubEnvelope = 64 << 10
)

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
	// RelayService makes this host a circuit-relay (v2) for peers that
	// cannot be dialled directly. Relayed connections carry every FileNest
	// protocol, so the service runs without data or duration limits; only
	// enable it on hosts that are directly reachable.
	RelayService bool
	// Relays are full multiaddrs (ending in /p2p/<peer-id>) of hosts running
	// RelayService. A host given relays assumes it is not directly reachable
	// (for example behind a firewall that drops inbound connections): it
	// reserves a slot on them, advertises the relayed addresses, and upgrades
	// relayed connections to direct ones by hole punching where possible.
	Relays []string
	// Logger receives operational logs; nil means slog.Default().
	Logger *slog.Logger
}

// Host is a libp2p peer. It implements network.Network.
type Host struct {
	host *routedhost.RoutedHost
	dht  *dht.IpfsDHT
	ps   *pubsub.PubSub
	id   peer.ID
	self network.PeerID
	log  *slog.Logger

	// ctx is cancelled by Close; it bounds pub/sub, every handler
	// invocation and every in-flight request.
	ctx    context.Context
	cancel context.CancelFunc

	mu       sync.RWMutex
	closed   bool
	handlers map[network.Protocol]network.Handler
	topics   map[string]*pubsub.Topic
}

var _ network.Network = (*Host)(nil)

// New starts a libp2p host, joins the FileNest DHT through cfg.Bootstrap
// and returns once the DHT is bootstrapped.
//
// With bootstrap peers, New connects to all of them and waits until at least
// one has entered the routing table; it fails if none is reachable or none
// joins within ctx and a 30 s bound. The DHT then fills the rest of its
// routing table in the background.
func New(ctx context.Context, cfg Config) (*Host, error) {
	log := cfg.Logger
	if log == nil {
		log = slog.Default()
	}
	key, err := loadIdentity(cfg.IdentityPath)
	if err != nil {
		return nil, err
	}
	bootstrap, err := parseBootstrap(cfg.Bootstrap)
	if err != nil {
		return nil, err
	}
	listen := cfg.ListenAddrs
	if len(listen) == 0 {
		listen = []string{defaultListenAddr}
	}

	basic, err := libp2p.New(libp2p.Identity(key), libp2p.ListenAddrStrings(listen...))
	if err != nil {
		return nil, fmt.Errorf("p2p: start host: %w", err)
	}
	kad, err := dht.New(basic,
		dht.Mode(dht.ModeServer),
		dht.ProtocolPrefix(dhtPrefix),
		// Re-seed the routing table from these peers if it ever empties.
		dht.BootstrapPeers(bootstrap...),
		// FileNest stores no records in the DHT (docs/ARCHITECTURE.md §3):
		// refuse other peers' values and provider records too.
		dht.DisableValues(),
		dht.DisableProviders(),
	)
	if err != nil {
		return nil, errors.Join(fmt.Errorf("p2p: start DHT: %w", err), basic.Close())
	}

	hctx, cancel := context.WithCancel(context.Background())
	h := &Host{
		host:     routedhost.Wrap(basic, kad),
		dht:      kad,
		id:       basic.ID(),
		self:     network.PeerID(basic.ID().String()),
		log:      log,
		ctx:      hctx,
		cancel:   cancel,
		handlers: make(map[network.Protocol]network.Handler),
		topics:   make(map[string]*pubsub.Topic),
	}
	h.ps, err = pubsub.NewGossipSub(hctx, h.host, pubsub.WithMaxMessageSize(network.MaxMessageSize+pubsubEnvelope))
	if err != nil {
		return nil, errors.Join(fmt.Errorf("p2p: start pub/sub: %w", err), h.Close())
	}
	if len(bootstrap) > 0 {
		if err := h.join(ctx, bootstrap); err != nil {
			return nil, errors.Join(err, h.Close())
		}
	}
	return h, nil
}

func parseBootstrap(addrs []string) ([]peer.AddrInfo, error) {
	maddrs := make([]ma.Multiaddr, 0, len(addrs))
	for _, s := range addrs {
		a, err := ma.NewMultiaddr(s)
		if err != nil {
			return nil, fmt.Errorf("p2p: bootstrap address %q: %w", s, err)
		}
		maddrs = append(maddrs, a)
	}
	infos, err := peer.AddrInfosFromP2pAddrs(maddrs...)
	if err != nil {
		return nil, fmt.Errorf("p2p: bootstrap addresses must end in /p2p/<peer-id>: %w", err)
	}
	return infos, nil
}

// join connects to the bootstrap peers and waits until the DHT has accepted
// one of them into its routing table (after identify and a probe lookup).
func (h *Host) join(ctx context.Context, peers []peer.AddrInfo) error {
	ctx, cancel := context.WithTimeout(ctx, joinTimeout)
	defer cancel()

	var wg sync.WaitGroup
	var connected atomic.Int32
	for _, p := range peers {
		wg.Go(func() {
			if err := h.host.Connect(ctx, p); err != nil {
				h.log.Warn("p2p: bootstrap peer unreachable", "peer", p.ID, "err", err)
				return
			}
			connected.Add(1)
		})
	}
	wg.Wait()
	if connected.Load() == 0 {
		return fmt.Errorf("p2p: none of %d bootstrap peers is reachable", len(peers))
	}

	tick := time.NewTicker(joinPoll)
	defer tick.Stop()
	for h.dht.RoutingTable().Size() == 0 {
		select {
		case <-ctx.Done():
			return fmt.Errorf("p2p: no bootstrap peer joined the routing table: %w", ctx.Err())
		case <-tick.C:
		}
	}
	return nil
}

// Addrs returns the multiaddrs, including /p2p/<peer-id>, at which other
// peers can reach this host; suitable for their Config.Bootstrap.
func (h *Host) Addrs() []string {
	addrs := h.host.Addrs()
	out := make([]string, len(addrs))
	for i, a := range addrs {
		out[i] = a.String() + "/p2p/" + h.id.String()
	}
	return out
}

// Self implements network.Messenger: the libp2p peer ID in its string form.
func (h *Host) Self() network.PeerID { return h.self }

// ClosestPeers implements network.Locator with an iterative Kademlia lookup.
//
// The lookup's result (up to the DHT bucket size, 20, of the closest peers
// that did not fail to answer) is merged with the local peer and sorted by
// XOR distance between SHA-256 digests of the key and of each peer ID, the
// DHT's own metric. Every call is a network lookup; nothing is cached.
func (h *Host) ClosestPeers(ctx context.Context, key []byte, count int) ([]network.PeerID, error) {
	if h.isClosed() {
		return nil, network.ErrClosed
	}
	candidates := []peer.ID{h.id}
	found, err := h.dht.GetClosestPeers(ctx, string(key))
	switch {
	case err == nil:
		candidates = append(candidates, found...)
	case errors.Is(err, kb.ErrLookupFailure):
		// Empty routing table: the local peer is the whole network.
	case ctx.Err() != nil:
		return nil, ctx.Err()
	default:
		return nil, h.closedOr(fmt.Errorf("p2p: lookup: %w", err))
	}

	sorted := kb.SortClosestPeers(candidates, kb.ConvertKey(string(key)))
	n := min(max(count, 0), len(sorted))
	out := make([]network.PeerID, n)
	for i := range n {
		out[i] = network.PeerID(sorted[i].String())
	}
	return out, nil
}

// Peers implements network.Network: the peers with an open connection.
func (h *Host) Peers() []network.PeerID {
	if h.isClosed() {
		return nil
	}
	ids := h.host.Network().Peers()
	out := make([]network.PeerID, len(ids))
	for i, id := range ids {
		out[i] = network.PeerID(id.String())
	}
	return out
}

// Close implements network.Network. It is idempotent.
func (h *Host) Close() error {
	h.mu.Lock()
	if h.closed {
		h.mu.Unlock()
		return nil
	}
	h.closed = true
	h.mu.Unlock()

	h.cancel()
	return errors.Join(h.dht.Close(), h.host.Close())
}

func (h *Host) isClosed() bool {
	h.mu.RLock()
	defer h.mu.RUnlock()
	return h.closed
}

// closedOr returns ErrClosed if the host has been closed, which explains
// any failure of the libp2p components it shut down, and err otherwise.
func (h *Host) closedOr(err error) error {
	if h.ctx.Err() != nil {
		return network.ErrClosed
	}
	return err
}
