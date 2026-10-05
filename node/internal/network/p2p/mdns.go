package p2p

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"log/slog"
	"time"

	"github.com/libp2p/go-libp2p/core/host"
	lpnet "github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
	"github.com/libp2p/go-libp2p/p2p/discovery/mdns"
)

const (
	// mdnsConnectTimeout bounds one connection attempt to a peer found
	// over mDNS.
	mdnsConnectTimeout = 10 * time.Second
	// mdnsDialAttempts bounds the connection attempts per announcement,
	// mdnsRetryDelay apart: zeroconf reports a peer once, not on every
	// announcement, so a failed attempt is retried here.
	mdnsDialAttempts = 3
	mdnsRetryDelay   = 2 * time.Second
	// mdnsMaxDials bounds the connection attempts to peers found over mDNS
	// in flight at once; further announcements are dropped (a peer is
	// announced again periodically).
	mdnsMaxDials = 8
)

// mdnsServiceType is the DNS-SD service type under which hosts given name
// as Config.MDNSService announce themselves. Deriving it from a digest
// makes any name usable (DNS-SD service types are at most 15 letters,
// digits and hyphens) while hosts given different names browse for
// different types and so never see each other.
func mdnsServiceType(name string) string {
	sum := sha256.Sum256([]byte(name))
	return "_fn-" + hex.EncodeToString(sum[:])[:11] + "._udp"
}

// mdnsNotifee connects to the peers mDNS finds.
type mdnsNotifee struct {
	ctx   context.Context // the host's: cancelled by Close
	host  host.Host
	log   *slog.Logger
	slots chan struct{} // one per dial in flight, mdnsMaxDials in all
}

// startMDNS announces h on the local network under the service derived
// from name and connects to the hosts announcing the same one.
func startMDNS(ctx context.Context, h host.Host, name string, log *slog.Logger) (mdns.Service, error) {
	n := &mdnsNotifee{ctx: ctx, host: h, log: log, slots: make(chan struct{}, mdnsMaxDials)}
	s := mdns.NewMdnsService(h, mdnsServiceType(name), n)
	if err := s.Start(); err != nil {
		return nil, err
	}
	return s, nil
}

// HandlePeerFound implements mdns.Notifee.
//
// Two hosts usually find each other at the same moment. If both dialled at
// once, TCP simultaneous open (go-libp2p reuses the listening port for
// dials) would join the two dials into one connection on which both sides
// start the security handshake as initiators, and both fail. So only the
// host with the smaller peer ID dials at once; the other dials after
// mdnsRetryDelay, if no connection has appeared by then.
func (n *mdnsNotifee) HandlePeerFound(info peer.AddrInfo) {
	select {
	case n.slots <- struct{}{}:
	default:
		n.log.Debug("p2p: mDNS: too many dials in flight; skipping peer", "peer", info.ID)
		return
	}
	defer func() { <-n.slots }()

	wait := time.Duration(0)
	if n.host.ID() > info.ID {
		wait = mdnsRetryDelay
	}
	for attempt := 1; attempt <= mdnsDialAttempts; attempt++ {
		select {
		case <-n.ctx.Done():
			return
		case <-time.After(wait):
		}
		wait = mdnsRetryDelay
		if n.host.Network().Connectedness(info.ID) == lpnet.Connected {
			return
		}
		ctx, cancel := context.WithTimeout(n.ctx, mdnsConnectTimeout)
		err := n.host.Connect(ctx, info)
		cancel()
		if err == nil {
			n.log.Debug("p2p: mDNS: connected to peer", "peer", info.ID)
			return
		}
		n.log.Debug("p2p: mDNS: cannot connect to peer", "peer", info.ID, "attempt", attempt, "err", err)
	}
}
