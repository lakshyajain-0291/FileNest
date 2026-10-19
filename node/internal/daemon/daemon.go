// Package daemon composes a FileNest peer: a libp2p host joined to the
// network, the overlay engine running on it, and the local gRPC API
// (node.v1) serving the engine. It is the composition shared by filenestd
// (the bare daemon of the experiment harness) and `filenest start`, and the
// only place that chooses the network implementation.
package daemon

import (
	"context"
	"errors"
	"fmt"
	"net"
	"sync"
	"time"

	"google.golang.org/grpc"

	nodev1 "github.com/lakshyajain-0291/FileNest/node/gen/filenest/api/node/v1"
	"github.com/lakshyajain-0291/FileNest/node/internal/api"
	"github.com/lakshyajain-0291/FileNest/node/internal/network"
	"github.com/lakshyajain-0291/FileNest/node/internal/network/p2p"
	"github.com/lakshyajain-0291/FileNest/node/internal/overlay"
)

// ShutdownGrace bounds how long Close waits for in-flight API calls before
// cancelling them; an Index call without a deadline could otherwise delay
// shutdown indefinitely.
const ShutdownGrace = 5 * time.Second

// Options configures a Daemon.
type Options struct {
	// Overlay is the engine's configuration (see internal/config).
	Overlay overlay.Config
	// P2P configures the libp2p host.
	P2P p2p.Config
	// APIAddr is the TCP address of the gRPC API, e.g. 127.0.0.1:7070.
	APIAddr string
	// SearchTimeout bounds an API search whose caller set no deadline;
	// non-positive means api.DefaultSearchTimeout.
	SearchTimeout time.Duration
}

// Daemon is a running peer.
type Daemon struct {
	host   *p2p.Host
	node   *overlay.Node
	srv    *grpc.Server
	addr   net.Addr
	failed chan error

	closeOnce sync.Once
	closeErr  error
}

// Start binds the API address, starts the p2p host (joining the network
// through opts.P2P.Bootstrap), starts the overlay node on it and serves the
// API. The API address is bound first so that a port conflict fails before
// the network is touched. On failure everything already started is stopped.
func Start(ctx context.Context, opts Options) (_ *Daemon, err error) {
	lis, err := net.Listen("tcp", opts.APIAddr)
	if err != nil {
		return nil, fmt.Errorf("api: %w", err)
	}
	defer func() {
		if err != nil {
			lis.Close()
		}
	}()

	host, err := p2p.New(ctx, opts.P2P)
	if err != nil {
		return nil, fmt.Errorf("start p2p host: %w", err)
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, closeErr("p2p host", host.Close()))
		}
	}()

	node, err := overlay.New(host, opts.Overlay)
	if err != nil {
		return nil, fmt.Errorf("create overlay node: %w", err)
	}
	if err := node.Start(ctx); err != nil {
		// Close releases the state file New opened.
		return nil, errors.Join(fmt.Errorf("start overlay node: %w", err), closeErr("overlay node", node.Close()))
	}

	d := &Daemon{
		host:   host,
		node:   node,
		srv:    grpc.NewServer(),
		addr:   lis.Addr(),
		failed: make(chan error, 1),
	}
	nodev1.RegisterNodeServiceServer(d.srv, api.NewServer(node, api.Options{SearchTimeout: opts.SearchTimeout}))
	go func() {
		// Serve returns nil once Close stops the server, an error only if
		// serving fails on its own.
		if err := d.srv.Serve(lis); err != nil {
			d.failed <- err
		}
	}()
	return d, nil
}

// Node is the running overlay engine.
func (d *Daemon) Node() *overlay.Node { return d.node }

// Network is the peer's network, for application protocols beside the
// overlay's (such as internal/anchor).
func (d *Daemon) Network() network.Network { return d.host }

// PeerID is the local peer's identifier.
func (d *Daemon) PeerID() string { return string(d.host.Self()) }

// Addrs are the multiaddrs, including /p2p/<peer-id>, at which other peers
// can reach this one (p2p.Host.Addrs).
func (d *Daemon) Addrs() []string { return d.host.Addrs() }

// Peers are the identifiers of the peers with an open connection.
func (d *Daemon) Peers() []string {
	ids := d.host.Peers()
	out := make([]string, len(ids))
	for i, id := range ids {
		out[i] = string(id)
	}
	return out
}

// APIAddr is the address the gRPC API listens on.
func (d *Daemon) APIAddr() net.Addr { return d.addr }

// Failed receives the error that stopped the API server if it stops
// serving before Close.
func (d *Daemon) Failed() <-chan error { return d.failed }

// Close stops the API server (letting in-flight calls finish for at most
// ShutdownGrace), the overlay node and the p2p host, in that order. It is
// idempotent.
func (d *Daemon) Close() error {
	d.closeOnce.Do(func() {
		stopServer(d.srv)
		d.closeErr = errors.Join(closeErr("overlay node", d.node.Close()), closeErr("p2p host", d.host.Close()))
	})
	return d.closeErr
}

// stopServer stops srv, letting in-flight calls finish for at most
// ShutdownGrace before cancelling them.
func stopServer(srv *grpc.Server) {
	done := make(chan struct{})
	go func() {
		srv.GracefulStop()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(ShutdownGrace):
		srv.Stop()
		<-done
	}
}

// closeErr names the component in a close error; nil stays nil.
func closeErr(what string, err error) error {
	if err == nil {
		return nil
	}
	return fmt.Errorf("close %s: %w", what, err)
}
