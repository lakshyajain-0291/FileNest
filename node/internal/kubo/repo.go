package kubo

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"

	"github.com/libp2p/go-libp2p/core/peer"
	ma "github.com/multiformats/go-multiaddr"
)

// environ is the environment of every ipfs invocation on the repository at
// repo. LIBP2P_FORCE_PNET makes Kubo refuse to start without a swarm key,
// so that a missing key cannot silently put the node on the public network.
func environ(repo string) []string {
	return append(os.Environ(), "IPFS_PATH="+repo, "LIBP2P_FORCE_PNET=1")
}

// prepareRepo creates the repository at repo with `ipfs init --empty-repo`
// if it has no configuration yet, writes the swarm key and applies cfg to
// the repository's configuration.
func prepareRepo(ctx context.Context, binary, repo string, cfg Config) error {
	if _, err := os.Stat(filepath.Join(repo, "config")); errors.Is(err, os.ErrNotExist) {
		if err := os.MkdirAll(repo, 0o700); err != nil {
			return err
		}
		cmd := exec.CommandContext(ctx, binary, "init", "--empty-repo")
		cmd.Env = environ(repo)
		hideConsole(cmd)
		if out, err := cmd.CombinedOutput(); err != nil {
			return fmt.Errorf("kubo: ipfs init: %w: %s", err, bytes.TrimSpace(out))
		}
	} else if err != nil {
		return err
	}
	if err := writeSwarmKey(repo, cfg.SwarmKey); err != nil {
		return err
	}
	return configure(repo, cfg)
}

// writeSwarmKey writes the private network's key in the format Kubo reads
// from <repo>/swarm.key, readable by the owner only.
func writeSwarmKey(repo, key string) error {
	path := filepath.Join(repo, "swarm.key")
	data := "/key/swarm/psk/1.0.0/\n/base16/\n" + key + "\n"
	if err := os.WriteFile(path, []byte(data), 0o600); err != nil {
		return fmt.Errorf("kubo: write swarm key: %w", err)
	}
	// WriteFile keeps the mode of an existing file.
	return os.Chmod(path, 0o600)
}

// configure applies cfg to the configuration file of the repository at repo
// by editing its JSON, leaving every other setting (the identity among
// them) as Kubo wrote it. The daemon must not be running.
//
// The settings make Kubo a private node that only ever talks to the
// FileNest network's own Kubo nodes: no public bootstrap peers, mDNS,
// delegated routing or publishing, DNS-over-HTTPS resolvers or AutoTLS;
// TCP only, since Kubo's private networks support no other transport; no
// relays; the RPC API on loopback and no HTTP gateway.
func configure(repo string, cfg Config) error {
	peering, err := peeringPeers(cfg.Bootstrap)
	if err != nil {
		return err
	}
	path := filepath.Join(repo, "config")
	raw, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("kubo: read configuration: %w", err)
	}
	conf := map[string]any{}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber() // keep numbers exactly as written
	if err := dec.Decode(&conf); err != nil {
		return fmt.Errorf("kubo: parse %s: %w", path, err)
	}

	bootstrap := append([]string{}, cfg.Bootstrap...) // never null
	settings := []struct {
		path  []string
		value any
	}{
		{[]string{"Addresses", "Swarm"}, []string{cfg.SwarmListen}},
		{[]string{"Addresses", "API"}, fmt.Sprintf("/ip4/127.0.0.1/tcp/%d", cfg.APIPort)},
		{[]string{"Addresses", "Gateway"}, []string{}},
		{[]string{"Bootstrap"}, bootstrap},
		// Peering keeps a connection to every bootstrap peer and redials it
		// when it drops, so the private swarm stays connected.
		{[]string{"Peering", "Peers"}, peering},
		{[]string{"Discovery", "MDNS", "Enabled"}, false},
		{[]string{"Routing", "Type"}, "dht"},
		{[]string{"Routing", "DelegatedRouters"}, []string{}},
		{[]string{"Ipns", "DelegatedPublishers"}, []string{}},
		{[]string{"DNS", "Resolvers"}, map[string]string{}},
		// AutoConf fetches public network settings; Kubo refuses to start a
		// private network with it enabled.
		{[]string{"AutoConf", "Enabled"}, false},
		{[]string{"AutoTLS", "Enabled"}, false},
		{[]string{"Swarm", "Transports", "Network", "QUIC"}, false},
		{[]string{"Swarm", "Transports", "Network", "WebTransport"}, false},
		{[]string{"Swarm", "Transports", "Network", "WebRTCDirect"}, false},
		{[]string{"Swarm", "Transports", "Network", "Websocket"}, false},
		{[]string{"Swarm", "RelayClient", "Enabled"}, false},
		{[]string{"Swarm", "RelayService", "Enabled"}, false},
	}
	for _, s := range settings {
		if err := set(conf, s.value, s.path...); err != nil {
			return fmt.Errorf("kubo: %s: %w", path, err)
		}
	}

	out, err := json.MarshalIndent(conf, "", "  ")
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(repo, ".config-*")
	if err != nil {
		return err
	}
	_, err = tmp.Write(append(out, '\n'))
	err = errors.Join(err, tmp.Chmod(0o600), tmp.Close())
	if err == nil {
		err = os.Rename(tmp.Name(), path)
	}
	if err != nil {
		_ = os.Remove(tmp.Name())
		return fmt.Errorf("kubo: write configuration: %w", err)
	}
	return nil
}

// set sets the value at path in conf, creating the objects along the way.
func set(conf map[string]any, value any, path ...string) error {
	m := conf
	for i, key := range path[:len(path)-1] {
		next, ok := m[key].(map[string]any)
		if !ok {
			if m[key] != nil {
				return fmt.Errorf("%v is not an object", path[:i+1])
			}
			next = map[string]any{}
			m[key] = next
		}
		m = next
	}
	m[path[len(path)-1]] = value
	return nil
}

// peeringPeer is an entry of Kubo's Peering.Peers.
type peeringPeer struct {
	ID    string
	Addrs []string
}

// peeringPeers groups full multiaddrs (ending in /p2p/<peer-id>) by peer,
// in order of first appearance so that the configuration is deterministic.
func peeringPeers(addrs []string) ([]peeringPeer, error) {
	out := []peeringPeer{}
	index := map[string]int{}
	for _, s := range addrs {
		a, err := ma.NewMultiaddr(s)
		if err != nil {
			return nil, fmt.Errorf("kubo: bootstrap address %q: %w", s, err)
		}
		transport, id := peer.SplitAddr(a)
		if transport == nil || id == "" {
			return nil, fmt.Errorf("kubo: bootstrap address %q must be a transport address ending in /p2p/<peer-id>", s)
		}
		i, ok := index[id.String()]
		if !ok {
			i = len(out)
			index[id.String()] = i
			out = append(out, peeringPeer{ID: id.String(), Addrs: []string{}})
		}
		out[i].Addrs = append(out[i].Addrs, transport.String())
	}
	return out, nil
}
