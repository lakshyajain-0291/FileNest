// Package anchor keeps content added by unreachable peers available.
//
// A laptop behind a firewall can open connections but not accept them, so
// the bytes of a file it adds to IPFS can be fetched only over connections
// it opened. Another firewalled laptop cannot reach it at all. After adding
// a new file, such a peer therefore asks the network's anchor nodes (its
// relays, which are directly reachable) to keep a copy: an anchor pins the
// CID in its own IPFS node, which fetches the bytes over the connection the
// laptop's IPFS node keeps to it, and from then on serves them to everyone.
package anchor

import (
	"context"
	"log/slog"
	"sync"
	"time"

	gocid "github.com/ipfs/go-cid"

	"github.com/lakshyajain-0291/FileNest/node/internal/network"
)

// Protocol carries one request: the CID to keep, as UTF-8 text. The anchor
// acknowledges before fetching (an empty response) and fetches in the
// background, so the requester never waits for the transfer.
const Protocol network.Protocol = "/filenest/anchor/1"

// pinTimeout bounds one background fetch-and-pin.
const pinTimeout = 10 * time.Minute

// Pinner keeps a copy of a CID, fetching it if necessary.
type Pinner func(ctx context.Context, cid string) error

// Server answers anchor requests by pinning in the background.
type Server struct {
	net    network.Messenger
	pin    Pinner
	log    *slog.Logger
	ctx    context.Context
	cancel context.CancelFunc
	wg     sync.WaitGroup
}

// Serve registers the anchor protocol on m. Close unregisters it and waits
// for pins in progress to be cancelled.
func Serve(m network.Messenger, pin Pinner, log *slog.Logger) *Server {
	ctx, cancel := context.WithCancel(context.Background())
	s := &Server{net: m, pin: pin, log: log, ctx: ctx, cancel: cancel}
	m.Handle(Protocol, s.handle)
	return s
}

func (s *Server) handle(_ context.Context, from network.PeerID, req []byte) ([]byte, error) {
	c, err := gocid.Decode(string(req))
	if err != nil {
		return nil, err
	}
	cid := c.String()
	s.wg.Go(func() {
		ctx, cancel := context.WithTimeout(s.ctx, pinTimeout)
		defer cancel()
		start := time.Now()
		if err := s.pin(ctx, cid); err != nil {
			s.log.Warn("anchor: pin failed", "cid", cid, "for", from, "err", err)
			return
		}
		s.log.Info("anchor: keeping a copy", "cid", cid, "for", from, "took", time.Since(start).Round(time.Millisecond))
	})
	return nil, nil
}

// Close stops serving and cancels pins in progress.
func (s *Server) Close() error {
	s.net.Handle(Protocol, nil)
	s.cancel()
	s.wg.Wait()
	return nil
}

// Request asks every anchor to keep a copy of cid, concurrently, and returns
// how many accepted. It is best effort: a file stays indexed whether or not
// an anchor answers, so failures are only logged.
func Request(ctx context.Context, m network.Messenger, anchors []network.PeerID, cid string, log *slog.Logger) int {
	var (
		wg sync.WaitGroup
		mu sync.Mutex
		ok int
	)
	for _, a := range anchors {
		wg.Go(func() {
			if _, err := m.Request(ctx, a, Protocol, []byte(cid)); err != nil {
				log.Debug("anchor: request failed", "anchor", a, "cid", cid, "err", err)
				return
			}
			mu.Lock()
			ok++
			mu.Unlock()
		})
	}
	wg.Wait()
	return ok
}
