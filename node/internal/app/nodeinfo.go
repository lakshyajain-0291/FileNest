package app

import (
	"errors"
	"fmt"
	"io/fs"
	"slices"
	"strings"
	"time"

	ma "github.com/multiformats/go-multiaddr"
	manet "github.com/multiformats/go-multiaddr/net"

	"github.com/lakshyajain-0291/FileNest/node/internal/bundle"
)

// ErrNeverStarted reports a home directory without node.json.
var ErrNeverStarted = errors.New("the node has never been started")

// NodeInfo is node.json: what `filenest start` reports about the running
// node, kept after it stops so that invites can be made from the last run
// (the p2p identity, and so the addresses, survive restarts).
type NodeInfo struct {
	Network string `json:"network"`
	PeerID  string `json:"peerId"`
	// P2PAddresses are the node's full p2p multiaddrs (p2p.Host.Addrs).
	P2PAddresses []string `json:"p2pAddresses"`
	// IPFSAddresses are the managed IPFS node's full swarm multiaddrs.
	IPFSAddresses []string `json:"ipfsAddresses"`
	// RelayService is set when the node relays for firewalled peers.
	RelayService bool `json:"relayService,omitempty"`
	// UIURL is the loopback URL of the web UI and HTTP API.
	UIURL string `json:"uiUrl"`
	// GRPCAddress is the gRPC API's address.
	GRPCAddress string    `json:"grpcAddress"`
	PID         int       `json:"pid"`
	Started     time.Time `json:"started"`
}

// LoadNodeInfo reads node.json; ErrNeverStarted if it does not exist.
func (h Home) LoadNodeInfo() (NodeInfo, error) {
	var info NodeInfo
	err := readJSON(h.NodeInfoPath(), &info)
	if errors.Is(err, fs.ErrNotExist) {
		return NodeInfo{}, ErrNeverStarted
	}
	if err != nil {
		return NodeInfo{}, fmt.Errorf("read node information: %w", err)
	}
	return info, nil
}

// SaveNodeInfo writes node.json.
func (h Home) SaveNodeInfo(info NodeInfo) error {
	if err := writeJSON(h.NodeInfoPath(), info, 0o644); err != nil {
		return fmt.Errorf("write node information: %w", err)
	}
	return nil
}

// Invite returns b extended with the node described by info, so that whoever
// joins the result can reach this node: its reachable p2p addresses become
// bootstrap addresses (and relay addresses if it runs the relay service),
// and its reachable IPFS addresses become IPFS bootstrap addresses. Entries
// of the same peers already in b are replaced, so an invite made after an
// address change does not keep the stale ones.
func Invite(b bundle.Bundle, info NodeInfo) (bundle.Bundle, error) {
	if info.Network != b.Name {
		return bundle.Bundle{}, fmt.Errorf("the last started node belongs to network %q, not %q: "+
			"start the node of this network first", info.Network, b.Name)
	}
	p2pAddrs := reachable(info.P2PAddresses)
	if len(p2pAddrs) == 0 {
		return bundle.Bundle{}, errors.New("the node has no address other machines can reach " +
			"(only loopback ones): start it on a network interface, e.g. with --public <ip>")
	}
	out := b
	out.Bootstrap = withPeerAddrs(b.Bootstrap, p2pAddrs)
	if info.RelayService {
		direct := slices.DeleteFunc(slices.Clone(p2pAddrs), isRelayed)
		out.Relays = withPeerAddrs(b.Relays, direct)
	}
	out.IPFS.Bootstrap = withPeerAddrs(b.IPFS.Bootstrap, reachable(info.IPFSAddresses))
	return out, out.Validate()
}

// reachable keeps the addresses other machines may dial: not loopback,
// unspecified or IPv6 link-local (which needs a zone of the dialler's own
// interface).
func reachable(addrs []string) []string {
	var out []string
	for _, s := range addrs {
		m, err := ma.NewMultiaddr(s)
		if err != nil || manet.IsIPLoopback(m) || manet.IsIPUnspecified(m) || manet.IsIP6LinkLocal(m) {
			continue
		}
		out = append(out, s)
	}
	return out
}

func isRelayed(addr string) bool { return strings.Contains(addr, "/p2p-circuit") }

// withPeerAddrs returns list without the entries of the peers that addrs
// belong to, followed by addrs.
func withPeerAddrs(list, addrs []string) []string {
	peers := map[string]bool{}
	for _, a := range addrs {
		peers[peerOf(a)] = true
	}
	out := slices.DeleteFunc(slices.Clone(list), func(a string) bool { return peers[peerOf(a)] })
	return append(out, addrs...)
}

// peerOf is the peer an address ends in: the last /p2p/ component (for a
// relayed address, the peer behind the relay).
func peerOf(addr string) string {
	i := strings.LastIndex(addr, "/p2p/")
	if i < 0 {
		return ""
	}
	return strings.TrimSuffix(addr[i+len("/p2p/"):], "/")
}

// WithoutPeer returns addrs without the addresses of peer id; a node uses
// it to drop itself from a bundle's bootstrap and relay lists (dialling
// oneself fails).
func WithoutPeer(addrs []string, id string) []string {
	if id == "" {
		return addrs
	}
	return slices.DeleteFunc(slices.Clone(addrs), func(a string) bool { return peerOf(a) == id })
}
