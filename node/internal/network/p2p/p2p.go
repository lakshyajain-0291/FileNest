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
//
// Hosts that cannot be dialled directly reach the network through circuit
// relays (Config.Relays, Config.RelayService; see relay.go). Hosts on one
// local network can also find each other over mDNS (Config.MDNSService; see
// mdns.go).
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
	lpnet "github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
	"github.com/libp2p/go-libp2p/core/protocol"
	"github.com/libp2p/go-libp2p/p2p/discovery/mdns"
	rcmgr "github.com/libp2p/go-libp2p/p2p/host/resource-manager"
	routedhost "github.com/libp2p/go-libp2p/p2p/host/routed"
	relayv2 "github.com/libp2p/go-libp2p/p2p/protocol/circuitv2/relay"
	"github.com/libp2p/go-libp2p/x/rate"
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
	// MDNSService, when not empty, discovers and connects to peers on the
	// local network that announce the same service name over mDNS (use the
	// network's name, so separate networks on one LAN do not mix). Empty
	// disables mDNS.
	MDNSService string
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

	relay        *relayv2.Relay // with Config.RelayService
	reservations *reservations  // with Config.Relays
	mdns         mdns.Service   // with Config.MDNSService
	lookups      *lookupCache   // answers ClosestPeers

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
// With relays (cfg.Relays), New first waits until one of them has granted a
// reservation and the host advertises its address through it, so that the
// host is reachable when New returns; it fails if no relay grants one within
// ctx and a 30 s bound. Reservations on the other relays, refreshes, and new
// reservations after a relay restarts follow in the background.
//
// With bootstrap peers, New connects to all of them and waits until at least
// one has entered the routing table; it fails if none is reachable or none
// joins within ctx and a 30 s bound. The DHT then fills the rest of its
// routing table in the background.
func New(ctx context.Context, cfg Config) (*Host, error) {
	return start(ctx, cfg)
}

// start is New with extra libp2p options after the host's own. Tests use it
// to put a host behind a simulated firewall.
func start(ctx context.Context, cfg Config, extra ...libp2p.Option) (*Host, error) {
	log := cfg.Logger
	if log == nil {
		log = slog.Default()
	}
	if cfg.RelayService && len(cfg.Relays) > 0 {
		return nil, errors.New("p2p: RelayService and Relays are mutually exclusive: " +
			"a host that needs relays is not directly reachable and cannot serve as one")
	}
	bootstrap, err := parsePeers("bootstrap", cfg.Bootstrap)
	if err != nil {
		return nil, err
	}
	relays, err := parsePeers("relay", cfg.Relays)
	if err != nil {
		return nil, err
	}
	for _, r := range relays {
		if len(r.Addrs) == 0 {
			return nil, fmt.Errorf("p2p: relay %s: no address to dial it at", r.ID)
		}
	}
	key, err := loadIdentity(cfg.IdentityPath)
	if err != nil {
		return nil, err
	}
	listen := cfg.ListenAddrs
	if len(listen) == 0 {
		listen = []string{defaultListenAddr}
	}

	rm, err := newResourceManager()
	if err != nil {
		return nil, fmt.Errorf("p2p: resource manager: %w", err)
	}
	opts := []libp2p.Option{
		libp2p.Identity(key),
		libp2p.ListenAddrStrings(listen...),
		libp2p.ResourceManager(rm),
		// DCUtR upgrades a relayed connection to a direct one by hole
		// punching. Both ends need it, so every host enables it. go-libp2p
		// only punches holes towards public addresses: on a private network
		// it stays idle and relayed connections stay relayed.
		libp2p.EnableHolePunching(),
	}
	if len(relays) > 0 {
		// The address manager advertises relayed addresses (published by
		// reservations) in place of public ones only while reachability is
		// private; forcing it also skips AutoNAT probing. The DHT stays in
		// server mode regardless (dht.Mode below), so the host remains a
		// full member of every routing table.
		opts = append(opts, libp2p.ForceReachabilityPrivate())
	}
	basic, err := libp2p.New(append(opts, extra...)...)
	if err != nil {
		// libp2p.New closes rm on some failures only; closing it twice is
		// harmless.
		return nil, errors.Join(fmt.Errorf("p2p: start host: %w", err), rm.Close())
	}
	// No address or peer filter is configured, and dht.New applies none by
	// default: the public-address filters exist for the dual (Amino WAN)
	// DHT only. Peers known only by private, loopback or /p2p-circuit
	// addresses are therefore queried and kept in routing tables like any
	// other, which is what firewalled peers on a private network need.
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
	h.lookups = newLookupCache(hctx, kad.GetClosestPeers)
	if cfg.RelayService {
		// Started directly rather than with libp2p.EnableRelayService, which
		// starts the service only once AutoNAT finds the host publicly
		// reachable: that never happens on a private network such as
		// 192.0.2.0/24. RelayService is the operator's word that the host is
		// reachable.
		h.relay, err = relayv2.New(basic, relayv2.WithResources(relayResources()))
		if err != nil {
			return nil, errors.Join(fmt.Errorf("p2p: start relay service: %w", err), h.Close())
		}
	}
	h.ps, err = pubsub.NewGossipSub(hctx, h.host, pubsub.WithMaxMessageSize(network.MaxMessageSize+pubsubEnvelope))
	if err != nil {
		return nil, errors.Join(fmt.Errorf("p2p: start pub/sub: %w", err), h.Close())
	}
	if cfg.MDNSService != "" {
		// mDNS only adds peers on the local network to those reached
		// through bootstrap peers and relays: a host whose network has no
		// usable multicast interface still works, so a failure is logged
		// rather than returned.
		if h.mdns, err = startMDNS(hctx, h.host, cfg.MDNSService, log); err != nil {
			log.Warn("p2p: mDNS discovery unavailable", "err", err)
		}
	}
	if len(relays) > 0 {
		h.reservations, err = startReservations(hctx, basic, relays, log)
		if err == nil {
			err = h.reservations.await(ctx)
		}
		if err != nil {
			return nil, errors.Join(err, h.Close())
		}
	}
	if len(bootstrap) > 0 {
		if err := h.join(ctx, bootstrap); err != nil {
			return nil, errors.Join(err, h.Close())
		}
	}
	return h, nil
}

// newResourceManager returns go-libp2p's default resource manager without
// its limits on connections per IP address (8 at a time and 0.2 new ones
// per second after a burst of 16, inbound and outbound alike, loopback
// exempt). Those limits defend a public node against one host opening many
// connections, but FileNest runs many peers per machine (paper §1): in the
// experiment every laptop peer connects to 35 peers sharing the server's
// address, and relayed connections count against the relay's address, so
// most of them would be refused. The system-wide limits still apply.
func newResourceManager() (lpnet.ResourceManager, error) {
	limits := rcmgr.DefaultLimits
	libp2p.SetDefaultServiceLimits(&limits)
	return rcmgr.NewResourceManager(rcmgr.NewFixedLimiter(limits.AutoScale()),
		rcmgr.WithLimitPerSubnet([]rcmgr.ConnLimitPerSubnet{}, []rcmgr.ConnLimitPerSubnet{}),
		rcmgr.WithConnRateLimiters(&rate.Limiter{}),
	)
}

// parsePeers parses full multiaddrs (ending in /p2p/<peer-id>) of the given
// kind of peer, merging the addresses of each peer.
func parsePeers(kind string, addrs []string) ([]peer.AddrInfo, error) {
	maddrs := make([]ma.Multiaddr, 0, len(addrs))
	for _, s := range addrs {
		a, err := ma.NewMultiaddr(s)
		if err != nil {
			return nil, fmt.Errorf("p2p: %s address %q: %w", kind, s, err)
		}
		maddrs = append(maddrs, a)
	}
	infos, err := peer.AddrInfosFromP2pAddrs(maddrs...)
	if err != nil {
		return nil, fmt.Errorf("p2p: %s addresses must end in /p2p/<peer-id>: %w", kind, err)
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
// peers can reach this host; suitable for their Config.Bootstrap. A host
// with relays includes its addresses through the relays that granted it a
// reservation.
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

// ClosestPeers implements network.Locator with an iterative Kademlia lookup,
// reused for a short time (see lookupCache).
//
// The lookup's result (up to the DHT bucket size, 20, of the closest peers
// that did not fail to answer) is merged with the local peer and sorted by
// XOR distance between SHA-256 digests of the key and of each peer ID, the
// DHT's own metric.
func (h *Host) ClosestPeers(ctx context.Context, key []byte, count int) ([]network.PeerID, error) {
	if h.isClosed() {
		return nil, network.ErrClosed
	}
	candidates := []peer.ID{h.id}
	found, err := h.lookups.closest(ctx, string(key))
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
	var errs []error
	if h.mdns != nil {
		errs = append(errs, h.mdns.Close())
	}
	if h.relay != nil {
		errs = append(errs, h.relay.Close())
	}
	errs = append(errs, h.dht.Close(), h.host.Close())
	if h.reservations != nil {
		errs = append(errs, h.reservations.close())
	}
	return errors.Join(errs...)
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
