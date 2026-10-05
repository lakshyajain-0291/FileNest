package kubo

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// initConfig is an excerpt of the configuration `ipfs init` writes.
const initConfig = `{
  "Identity": {"PeerID": "12D3KooWG6p2GoeCaAweefbGPKyfc1o9VsgJajQp3NsDqBBSdpkf", "PrivKey": "secret"},
  "Addresses": {"API": "/ip4/127.0.0.1/tcp/5001", "Gateway": "/ip4/127.0.0.1/tcp/8080",
    "Swarm": ["/ip4/0.0.0.0/tcp/4001", "/ip4/0.0.0.0/udp/4001/quic-v1"]},
  "Bootstrap": ["auto"],
  "Datastore": {"StorageMax": "10GB", "BloomFilterSize": 0},
  "Discovery": {"MDNS": {"Enabled": true}},
  "Routing": {"Type": null},
  "Swarm": {"ConnMgr": {}, "Transports": {"Network": {}}}
}`

const (
	peerA = "12D3KooWQPTkLtiFT9953sVeNQaiPXnYmoK7h6zEANbMC2umrWq1"
	peerB = "12D3KooWG6p2GoeCaAweefbGPKyfc1o9VsgJajQp3NsDqBBSdpkf"
)

func TestConfigure(t *testing.T) {
	repo := t.TempDir()
	path := filepath.Join(repo, "config")
	if err := os.WriteFile(path, []byte(initConfig), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg := Config{
		SwarmListen: "/ip4/0.0.0.0/tcp/4401",
		APIPort:     5001,
		Bootstrap: []string{
			"/ip4/192.0.2.10/tcp/4401/p2p/" + peerA,
			"/ip4/192.0.2.11/tcp/4401/p2p/" + peerB,
			"/ip4/192.168.1.5/tcp/4401/p2p/" + peerA,
		},
	}
	if err := configure(repo, cfg); err != nil {
		t.Fatalf("configure: %v", err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var got map[string]any
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatalf("configuration is not JSON: %v", err)
	}

	for _, tc := range []struct {
		path string
		want any
	}{
		{"Identity.PeerID", peerB},
		{"Identity.PrivKey", "secret"},
		{"Datastore.StorageMax", "10GB"},
		{"Datastore.BloomFilterSize", 0.0},
		{"Addresses.Swarm", []any{"/ip4/0.0.0.0/tcp/4401"}},
		{"Addresses.API", "/ip4/127.0.0.1/tcp/5001"},
		{"Addresses.Gateway", []any{}},
		{"Bootstrap", []any{cfg.Bootstrap[0], cfg.Bootstrap[1], cfg.Bootstrap[2]}},
		{"Peering.Peers", []any{
			map[string]any{"ID": peerA, "Addrs": []any{"/ip4/192.0.2.10/tcp/4401", "/ip4/192.168.1.5/tcp/4401"}},
			map[string]any{"ID": peerB, "Addrs": []any{"/ip4/192.0.2.11/tcp/4401"}},
		}},
		{"Discovery.MDNS.Enabled", false},
		{"Routing.Type", "dht"},
		{"Routing.DelegatedRouters", []any{}},
		{"Ipns.DelegatedPublishers", []any{}},
		{"DNS.Resolvers", map[string]any{}},
		{"AutoConf.Enabled", false},
		{"AutoTLS.Enabled", false},
		{"Swarm.ConnMgr", map[string]any{}},
		{"Swarm.Transports.Network.QUIC", false},
		{"Swarm.Transports.Network.WebTransport", false},
		{"Swarm.Transports.Network.WebRTCDirect", false},
		{"Swarm.Transports.Network.Websocket", false},
		{"Swarm.RelayClient.Enabled", false},
		{"Swarm.RelayService.Enabled", false},
	} {
		v := any(got)
		for key := range strings.SplitSeq(tc.path, ".") {
			v = v.(map[string]any)[key]
		}
		if !reflect.DeepEqual(v, tc.want) {
			t.Errorf("%s = %#v, want %#v", tc.path, v, tc.want)
		}
	}
}

func TestConfigureWithoutBootstrap(t *testing.T) {
	repo := t.TempDir()
	if err := os.WriteFile(filepath.Join(repo, "config"), []byte(initConfig), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := configure(repo, Config{SwarmListen: "/ip4/0.0.0.0/tcp/4401", APIPort: 5001}); err != nil {
		t.Fatalf("configure: %v", err)
	}
	raw, err := os.ReadFile(filepath.Join(repo, "config"))
	if err != nil {
		t.Fatal(err)
	}
	// A new network's first node: empty lists, not null, so that Kubo's
	// defaults (the public bootstrap peers) never apply.
	for _, want := range []string{`"Bootstrap": []`, `"Peers": []`} {
		if !strings.Contains(string(raw), want) {
			t.Errorf("configuration lacks %s:\n%s", want, raw)
		}
	}
}

func TestConfigureRejectsPartialBootstrapAddress(t *testing.T) {
	repo := t.TempDir()
	if err := os.WriteFile(filepath.Join(repo, "config"), []byte(initConfig), 0o600); err != nil {
		t.Fatal(err)
	}
	err := configure(repo, Config{SwarmListen: "/ip4/0.0.0.0/tcp/4401", APIPort: 5001,
		Bootstrap: []string{"/ip4/192.0.2.10/tcp/4401"}})
	if err == nil || !strings.Contains(err.Error(), "/p2p/<peer-id>") {
		t.Fatalf("configure: %v, want an error asking for /p2p/<peer-id>", err)
	}
}

func TestWriteSwarmKey(t *testing.T) {
	repo := t.TempDir()
	key := strings.Repeat("0f", 32)
	if err := writeSwarmKey(repo, key); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(filepath.Join(repo, "swarm.key"))
	if err != nil {
		t.Fatal(err)
	}
	if want := "/key/swarm/psk/1.0.0/\n/base16/\n" + key + "\n"; string(got) != want {
		t.Errorf("swarm.key = %q, want %q", got, want)
	}
}

func TestDialable(t *testing.T) {
	const id = "/p2p/" + peerA
	lan := "/ip4/192.0.2.10/tcp/4401" + id
	loop := "/ip4/127.0.0.1/tcp/4401" + id
	for _, tc := range []struct {
		in, want []string
	}{
		{[]string{loop, lan, "/ip6/fe80::1/tcp/4401" + id, "/ip4/192.0.2.10/tcp/4401", "/ip6/::1/tcp/4401" + id}, []string{lan}},
		{[]string{loop, "/ip4/192.0.2.10/tcp/4401"}, []string{loop}},
		{nil, nil},
	} {
		if got := dialable(tc.in); !reflect.DeepEqual(got, tc.want) {
			t.Errorf("dialable(%v) = %v, want %v", tc.in, got, tc.want)
		}
	}
}

func TestStartValidatesConfig(t *testing.T) {
	valid := Config{Home: t.TempDir(), SwarmKey: strings.Repeat("ab", 32), SwarmListen: "/ip4/0.0.0.0/tcp/4401", APIPort: 5001}
	for _, tc := range []struct {
		desc   string
		modify func(*Config)
		want   string
	}{
		{"no home", func(c *Config) { c.Home = "" }, "Home"},
		{"short key", func(c *Config) { c.SwarmKey = "abcd" }, "SwarmKey"},
		{"non-hex key", func(c *Config) { c.SwarmKey = strings.Repeat("zz", 32) }, "SwarmKey"},
		{"bad listen", func(c *Config) { c.SwarmListen = "0.0.0.0:4401" }, "SwarmListen"},
		{"no port", func(c *Config) { c.APIPort = 0 }, "APIPort"},
	} {
		cfg := valid
		tc.modify(&cfg)
		if _, err := Start(t.Context(), cfg); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: Start: %v, want an error about %s", tc.desc, err, tc.want)
		}
	}
}
