package p2p

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/libp2p/go-libp2p/core/event"
	"github.com/libp2p/go-libp2p/core/host"
	lpnet "github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
	"github.com/libp2p/go-libp2p/p2p/host/eventbus"
	"github.com/libp2p/go-libp2p/p2p/protocol/circuitv2/client"
	relayv2 "github.com/libp2p/go-libp2p/p2p/protocol/circuitv2/relay"
	ma "github.com/multiformats/go-multiaddr"
)

// Circuit relay (v2) lets a peer that cannot be dialled directly, such as a
// peer behind a firewall that drops inbound connections, take part in the
// network. The peer holds a reservation on relays that are directly
// reachable (Config.RelayService) and advertises addresses through them,
//
//	<relay address>/p2p/<relay>/p2p-circuit
//
// which every host dials like any other address (go-libp2p enables the relay
// transport by default): the relay forwards the connection over the one the
// firewalled peer opened to it. The firewalled peer dials everyone directly.
//
// go-libp2p's AutoRelay is not used for the reservations: it derives the
// relayed addresses from the relay's public addresses only
// (autorelay.cleanupAddressSet), so it advertises nothing for a relay on a
// private network such as 192.0.2.0/24, and it does not report when a
// reservation is held, which New waits for. reservations does that part.

const (
	// relayTimeout bounds how long New waits for the first reservation, for
	// the same reason as joinTimeout.
	relayTimeout = 30 * time.Second
	// reserveTimeout bounds one reservation attempt: dialling the relay and
	// the RESERVE exchange.
	reserveTimeout = 10 * time.Second
	// reserveRetry is the pause after a failed attempt. It is short because
	// a firewalled peer is unreachable while it holds no reservation, so it
	// must win a slot back soon after a relay restarts.
	reserveRetry = 2 * time.Second
	// relayProtectTag protects connections to relays from the connection
	// manager: trimming one would cancel the reservation it carries.
	relayProtectTag = "filenest-relay"
	// relayMaxCircuits is the number of relayed connections a peer may have
	// through one relay at a time; see relayResources.
	relayMaxCircuits = 64
)

// errRelayLost is the reason a reservation ends when the connection to the
// relay closes: the relay drops a reservation together with the last
// connection of the peer that holds it.
var errRelayLost = errors.New("connection to the relay lost")

// relayResources configures the relay service for FileNest, whose
// firewalled peers are reached through it by every other peer for as long
// as they run.
func relayResources() relayv2.Resources {
	rc := relayv2.DefaultResources()
	// No limit per relayed connection. go-libp2p's default (2 min and
	// 128 KiB each way) suits a relay that only bootstraps hole punching:
	// the relay announces the limit, the client marks the connection
	// "limited", and libp2p opens no stream on a limited connection unless
	// the caller passes network.WithAllowLimitedConn, which neither the DHT,
	// GossipSub nor Request does. Without a limit the relay announces none
	// and the relayed connection is an ordinary one.
	rc.Limit = nil
	// All firewalled peers of one machine reserve from the same IP address
	// (ten laptop peers in the experiment); the default of 8 reservations
	// per IP guards a public relay against one host taking every slot.
	rc.MaxReservationsPerIP = rc.MaxReservations
	// Every other peer may reach a firewalled peer through the same relay
	// at once, which the default of 16 circuits per peer does not allow. 64
	// is the resource manager's per-peer stream limit for the relay service
	// (libp2p.SetDefaultServiceLimits), which caps circuits per peer anyway.
	rc.MaxCircuits = relayMaxCircuits
	return rc
}

// reservations keeps a slot reserved on each relay of a host that cannot be
// dialled directly, and advertises the host's addresses through the relays
// that granted one.
type reservations struct {
	// host is the unrouted host: relays are dialled at their configured
	// addresses, never looked up.
	host    host.Host
	log     *slog.Logger
	emitter event.Emitter
	wg      sync.WaitGroup

	mu     sync.Mutex
	relays []relayState
}

type relayState struct {
	info  peer.AddrInfo  // immutable
	addrs []ma.Multiaddr // the host's addresses through the relay; immutable
	live  bool           // a reservation is held
	err   error          // why not, if not
}

// startReservations starts keeping a reservation on each relay until ctx
// ends. close must be called after the host has been closed.
func startReservations(ctx context.Context, h host.Host, relays []peer.AddrInfo, log *slog.Logger) (*reservations, error) {
	// The basic host's address manager takes relayed addresses from this
	// event, as it would from AutoRelay, and advertises them in place of
	// the host's public addresses while reachability is private.
	emitter, err := h.EventBus().Emitter(new(event.EvtAutoRelayAddrsUpdated), eventbus.Stateful)
	if err != nil {
		return nil, fmt.Errorf("p2p: relayed addresses: %w", err)
	}
	r := &reservations{host: h, log: log, emitter: emitter, relays: make([]relayState, len(relays))}
	lost := make(map[peer.ID]chan struct{}, len(relays))
	for i, info := range relays {
		r.relays[i] = relayState{info: info, addrs: relayedAddrs(info)}
		lost[info.ID] = make(chan struct{}, 1)
	}
	h.Network().Notify(&lpnet.NotifyBundle{DisconnectedF: func(n lpnet.Network, c lpnet.Conn) {
		p := c.RemotePeer()
		if ch, ok := lost[p]; ok && n.Connectedness(p) != lpnet.Connected {
			select {
			case ch <- struct{}{}:
			default:
			}
		}
	}})
	for i, info := range relays {
		r.wg.Go(func() { r.keep(ctx, i, lost[info.ID]) })
	}
	return r, nil
}

// relayedAddrs returns the addresses through relay at which a peer holding
// a reservation on it is reached. They are built from the relay's configured
// addresses, which are the ones known to be reachable.
func relayedAddrs(relay peer.AddrInfo) []ma.Multiaddr {
	suffix := ma.StringCast("/p2p/" + relay.ID.String() + "/p2p-circuit")
	out := make([]ma.Multiaddr, len(relay.Addrs))
	for i, a := range relay.Addrs {
		out[i] = a.Encapsulate(suffix)
	}
	return out
}

// isRelayed reports whether a is an address through a relay.
func isRelayed(a ma.Multiaddr) bool {
	_, err := a.ValueForProtocol(ma.P_CIRCUIT)
	return err == nil
}

// keep holds a reservation on relay i: it reserves, refreshes the
// reservation halfway to its expiry, reserves again as soon as the
// connection to the relay is lost, and retries failures every reserveRetry.
func (r *reservations) keep(ctx context.Context, i int, lost <-chan struct{}) {
	relay := r.relays[i].info
	r.host.ConnManager().Protect(relay.ID, relayProtectTag)
	for {
		select {
		case <-lost: // a loss before this attempt is handled by it
		default:
		}
		rsvp, err := r.reserve(ctx, relay)
		if ctx.Err() != nil {
			return
		}
		wait := reserveRetry
		if err == nil {
			wait = max(time.Until(rsvp.Expiration)/2, reserveRetry)
		}
		r.set(i, err)

		timer := time.NewTimer(wait)
		select {
		case <-ctx.Done():
			timer.Stop()
			return
		case <-lost:
			timer.Stop()
			r.set(i, errRelayLost)
		case <-timer.C:
		}
	}
}

func (r *reservations) reserve(ctx context.Context, relay peer.AddrInfo) (*client.Reservation, error) {
	// A relay is dialled directly anyway; forcing it also bypasses the
	// swarm's dial backoff, which grows to minutes while a relay is down and
	// would keep the host unreachable long after the relay is back.
	ctx = lpnet.WithForceDirectDial(ctx, "relay reservation")
	ctx, cancel := context.WithTimeout(ctx, reserveTimeout)
	defer cancel()
	return client.Reserve(ctx, r.host, relay)
}

// set records the outcome of the latest reservation attempt on relay i (nil
// error: a reservation is held) and advertises the new set of relayed
// addresses if the relay's share changed. The event is emitted under the
// lock so that address updates cannot overtake each other.
func (r *reservations) set(i int, err error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	s := &r.relays[i]
	wasLive, prevErr := s.live, s.err
	s.live, s.err = err == nil, err
	switch {
	case s.live && !wasLive:
		r.log.Info("p2p: relay reservation active", "relay", s.info.ID)
	case !s.live && prevErr == nil:
		r.log.Warn("p2p: no reservation on relay", "relay", s.info.ID, "err", err)
	case !s.live:
		r.log.Debug("p2p: no reservation on relay", "relay", s.info.ID, "err", err)
	}
	if s.live == wasLive {
		return
	}
	var addrs []ma.Multiaddr
	for _, s := range r.relays {
		if s.live {
			addrs = append(addrs, s.addrs...)
		}
	}
	if err := r.emitter.Emit(event.EvtAutoRelayAddrsUpdated{RelayAddrs: addrs}); err != nil {
		r.log.Error("p2p: advertise relayed addresses", "err", err)
	}
}

// await waits until the host advertises an address through a relay, that
// is until a relay has granted a reservation and the address manager has
// taken it up, or until ctx ends or relayTimeout passes.
func (r *reservations) await(ctx context.Context) error {
	ctx, cancel := context.WithTimeout(ctx, relayTimeout)
	defer cancel()
	tick := time.NewTicker(joinPoll)
	defer tick.Stop()
	for !slices.ContainsFunc(r.host.Addrs(), isRelayed) {
		select {
		case <-ctx.Done():
			return fmt.Errorf("p2p: no relay granted a reservation: %w%s", ctx.Err(), r.failures())
		case <-tick.C:
		}
	}
	return nil
}

// failures describes why each relay without a reservation has none, as
// "; relay <id>: <error>" for each.
func (r *reservations) failures() string {
	r.mu.Lock()
	defer r.mu.Unlock()
	var b strings.Builder
	for _, s := range r.relays {
		if s.err != nil {
			fmt.Fprintf(&b, "; relay %s: %v", s.info.ID, s.err)
		}
	}
	return b.String()
}

// close waits for the keepers to stop. The host must have been closed and
// the keepers' context cancelled, which ends any attempt in flight.
func (r *reservations) close() error {
	r.wg.Wait()
	return r.emitter.Close()
}
