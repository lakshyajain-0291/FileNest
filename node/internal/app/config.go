package app

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"net"

	"github.com/lakshyajain-0291/FileNest/node/internal/bundle"
	"github.com/lakshyajain-0291/FileNest/node/internal/config"
)

// Default ports (docs/APP_PLAN.md).
const (
	DefaultP2PPort     = 4001 // libp2p, all interfaces or the public IP
	DefaultUIPort      = 7080 // web UI and HTTP API, loopback unless ServeLAN
	DefaultGRPCPort    = 7070 // gRPC API for the Python SDK, loopback
	DefaultIPFSPort    = 4401 // managed IPFS swarm, on the p2p interface
	DefaultIPFSAPIPort = 5001 // managed IPFS RPC API, loopback
)

// ErrNotJoined reports a home directory that has not joined a network.
var ErrNotJoined = errors.New("not joined to a network")

// Config is config.json: the joined network and the node's settings.
type Config struct {
	Network bundle.Bundle `json:"network"`
	Node    Settings      `json:"node"`
}

// Settings are the node's settings, chosen with `filenest start` flags and
// kept for the next start.
type Settings struct {
	// PublicIP, when set, is the address the node listens on and other
	// machines dial it at; the node then uses no relays and may serve as
	// one. Empty means listening on all interfaces, reached through the
	// network's relays when it cannot be dialled directly.
	PublicIP string `json:"publicIP,omitempty"`
	// RelayService makes a node with a PublicIP relay for firewalled peers.
	RelayService bool `json:"relayService,omitempty"`
	// ServeLAN serves the web UI and HTTP API on all interfaces (other
	// machines then need a token) instead of loopback only.
	ServeLAN    bool `json:"serveLAN,omitempty"`
	P2PPort     int  `json:"p2pPort"`
	UIPort      int  `json:"uiPort"`
	GRPCPort    int  `json:"grpcPort"`
	IPFSPort    int  `json:"ipfsPort"`
	IPFSAPIPort int  `json:"ipfsAPIPort"`
}

// DefaultSettings are the settings of a newly joined node.
func DefaultSettings() Settings {
	return Settings{
		P2PPort:     DefaultP2PPort,
		UIPort:      DefaultUIPort,
		GRPCPort:    DefaultGRPCPort,
		IPFSPort:    DefaultIPFSPort,
		IPFSAPIPort: DefaultIPFSAPIPort,
	}
}

// Validate checks the settings.
func (s Settings) Validate() error {
	var errs []error
	if s.PublicIP != "" && net.ParseIP(s.PublicIP) == nil {
		errs = append(errs, fmt.Errorf("public address %q is not an IP address", s.PublicIP))
	}
	if s.RelayService && s.PublicIP == "" {
		errs = append(errs, errors.New("relay service needs a public address: only a node "+
			"other machines can dial directly can relay for others"))
	}
	ports := []struct {
		name string
		port int
	}{
		{"p2p", s.P2PPort}, {"ui", s.UIPort}, {"grpc", s.GRPCPort}, {"ipfs", s.IPFSPort}, {"ipfs-api", s.IPFSAPIPort},
	}
	seen := map[int]string{}
	for _, p := range ports {
		if p.port < 1 || p.port > 65535 {
			errs = append(errs, fmt.Errorf("%s port %d outside 1-65535", p.name, p.port))
			continue
		}
		if other, dup := seen[p.port]; dup {
			errs = append(errs, fmt.Errorf("%s and %s ports are both %d", other, p.name, p.port))
		}
		seen[p.port] = p.name
	}
	return errors.Join(errs...)
}

// LoadConfig reads config.json; ErrNotJoined if the home has not joined a
// network.
func (h Home) LoadConfig() (Config, error) {
	var c Config
	err := readJSON(h.ConfigPath(), &c)
	if errors.Is(err, fs.ErrNotExist) {
		return Config{}, ErrNotJoined
	}
	if err != nil {
		return Config{}, fmt.Errorf("read configuration: %w", err)
	}
	if err := c.validate(); err != nil {
		return Config{}, fmt.Errorf("configuration %s: %w", h.ConfigPath(), err)
	}
	return c, nil
}

// SaveConfig writes config.json, readable by its owner only (the bundle
// holds the swarm key).
func (h Home) SaveConfig(c Config) error {
	if err := c.validate(); err != nil {
		return err
	}
	if err := h.Init(); err != nil {
		return err
	}
	if err := writeJSON(h.ConfigPath(), c, 0o600); err != nil {
		return fmt.Errorf("write configuration: %w", err)
	}
	return nil
}

func (c Config) validate() error {
	return errors.Join(c.Network.Validate(), c.Node.Validate())
}

// JoinOutcome says what Join did.
type JoinOutcome int

const (
	// Joined: the home had no network; it now has b with default settings.
	Joined JoinOutcome = iota
	// Updated: the home had the same network; its bundle (addresses,
	// embedder, threshold, name) was replaced by b and its settings kept.
	Updated
)

// SwitchError reports a bundle of another network than the one the home
// directory has joined. A home holds one network's identity, library and
// IPFS repository, so switching is refused rather than done silently.
type SwitchError struct {
	Joined, Offered string // network names
}

func (e *SwitchError) Error() string {
	return fmt.Sprintf("this home directory belongs to network %q; the bundle is for another network (%q)",
		e.Joined, e.Offered)
}

// Join makes the home directory a member of the network in b, or updates
// its bundle if it already belongs to that network (an invite with new
// addresses). The genesis is validated as the node will load it, so a bad
// bundle fails here rather than at start.
func (h Home) Join(b bundle.Bundle) (JoinOutcome, error) {
	if err := b.Validate(); err != nil {
		return 0, err
	}
	if _, err := config.Parse(b.Genesis, config.Local{}); err != nil {
		return 0, fmt.Errorf("bundle: %w", err)
	}
	current, err := h.LoadConfig()
	switch {
	case errors.Is(err, ErrNotJoined):
		return Joined, h.SaveConfig(Config{Network: b, Node: DefaultSettings()})
	case err != nil:
		return 0, err
	}
	same, err := SameNetwork(current.Network, b)
	if err != nil {
		return 0, err
	}
	if !same {
		return 0, &SwitchError{Joined: current.Network.Name, Offered: b.Name}
	}
	current.Network = b
	return Updated, h.SaveConfig(current)
}

// SameNetwork reports whether two bundles describe the same network: the
// same IPFS swarm key and the same genesis.
func SameNetwork(a, b bundle.Bundle) (bool, error) {
	if a.IPFS.SwarmKey != b.IPFS.SwarmKey {
		return false, nil
	}
	var ga, gb bytes.Buffer
	if err := json.Compact(&ga, a.Genesis); err != nil {
		return false, fmt.Errorf("genesis: %w", err)
	}
	if err := json.Compact(&gb, b.Genesis); err != nil {
		return false, fmt.Errorf("genesis: %w", err)
	}
	return bytes.Equal(ga.Bytes(), gb.Bytes()), nil
}
