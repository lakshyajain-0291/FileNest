// Package kubo runs a private IPFS node (Kubo) for a FileNest node: the
// content-addressed storage layer of the paper (Section 4.1), managed so that
// users install nothing besides filenest.
//
// The first Start downloads the official Kubo release for the running
// platform from GitHub, verifies its published SHA-512 checksum and keeps it
// in Config.Home/bin. The repository lives in Config.Home/ipfs and is
// configured for a private network: the network bundle's swarm key, only the
// given bootstrap peers, no public bootstrap, mDNS, delegated routing,
// AutoConf, QUIC or relays, and the RPC API on loopback only, so content is
// never announced outside the FileNest network.
//
// CONTRACT STUB: workstream U4 (docs/APP_PLAN.md) replaces the bodies and
// the Process fields; the exported names and signatures are frozen.
package kubo

import (
	"context"
	"errors"
	"log/slog"
)

// Version is the Kubo release FileNest downloads and runs.
const Version = "v0.43.1"

// Config configures the managed IPFS node.
type Config struct {
	// Home holds bin/ (the Kubo binary) and ipfs/ (the repository).
	Home string
	// Binary is an existing ipfs executable to use instead of downloading.
	Binary string
	// SwarmKey is the private network's key: 64 hexadecimal characters.
	SwarmKey string
	// Bootstrap are full multiaddrs of other FileNest nodes' Kubo.
	Bootstrap []string
	// SwarmListen is the multiaddr the swarm listens on, e.g.
	// /ip4/0.0.0.0/tcp/4401.
	SwarmListen string
	// APIPort is the loopback port of the RPC API.
	APIPort int
	Logger  *slog.Logger
}

var errNotImplemented = errors.New("kubo: not implemented")

// Process is a running managed Kubo daemon.
type Process struct{}

// Start makes sure the binary and the private repository exist, applies cfg
// to the repository's configuration, starts the daemon and returns once its
// RPC API answers.
func Start(ctx context.Context, cfg Config) (*Process, error) { return nil, errNotImplemented }

// APIURL is the RPC base URL, e.g. http://127.0.0.1:5001.
func (p *Process) APIURL() string { return "" }

// Addresses are the daemon's full swarm multiaddrs (with /p2p/<id>), for
// other nodes' Config.Bootstrap (network invites).
func (p *Process) Addresses() []string { return nil }

// Stop shuts the daemon down gracefully, killing it after a timeout.
func (p *Process) Stop() error { return errNotImplemented }
