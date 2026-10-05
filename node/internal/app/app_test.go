package app

import (
	"crypto/rand"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"

	"github.com/libp2p/go-libp2p/core/crypto"
	"github.com/libp2p/go-libp2p/core/peer"

	"github.com/lakshyajain-0291/FileNest/node/internal/bundle"
)

const testGenesis = `{"model":{"name":"m","dimension":2},"hierarchy":{"maxDepth":2,"alpha1":1,"beta0":0.5},` +
	`"replication":1,"roots":[{"vector":[1,0],"count":"1"}]}`

// Peer IDs of the invite tests; addresses are parsed, so they must be valid.
const (
	selfID    = "12D3KooWMxEaJPjXHYJLm2f7uNu9cSMbZmq5PfuoHNbcC5wNvBrz"
	otherID   = "12D3KooWQFAhTEW9bR4HU9EP9AtmB9bWyUZs6oSNTKdfwVjztLLi"
	selfIPFS  = "12D3KooWSj68GpYPudijSbmkXiuziens2Mr8isMaGrRQaq38QYw6"
	otherIPFS = "12D3KooWEvxPeS2xbbaUVVcPp12bh2wjKqrvnvAa9aFm52vDgmKY"
)

func newBundle(t *testing.T, name string) bundle.Bundle {
	t.Helper()
	b, err := bundle.Create(name, []byte(testGenesis), "192.0.2.10:50051", 0.4)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func newHome(t *testing.T) Home {
	return Home{Dir: filepath.Join(t.TempDir(), "home")}
}

func TestResolveHome(t *testing.T) {
	env := map[string]string{}
	getenv := func(k string) string { return env[k] }

	flagDir := t.TempDir()
	if h, err := ResolveHome(flagDir, getenv); err != nil || h.Dir != flagDir {
		t.Errorf("flag: ResolveHome = %v, %v; want %s", h, err, flagDir)
	}
	env[HomeEnv] = filepath.Join(flagDir, "env")
	if h, err := ResolveHome("", getenv); err != nil || h.Dir != env[HomeEnv] {
		t.Errorf("env: ResolveHome = %v, %v; want %s", h, err, env[HomeEnv])
	}
	if h, err := ResolveHome(flagDir, getenv); err != nil || h.Dir != flagDir {
		t.Errorf("flag over env: ResolveHome = %v, %v; want %s", h, err, flagDir)
	}

	delete(env, HomeEnv)
	h, err := ResolveHome("", getenv)
	if err != nil {
		t.Fatal(err)
	}
	want := ".filenest"
	if runtime.GOOS == "windows" {
		want = "FileNest"
	}
	if filepath.Base(h.Dir) != want || !filepath.IsAbs(h.Dir) {
		t.Errorf("default home %q, want an absolute path ending in %s", h.Dir, want)
	}
}

func TestJoinNewHome(t *testing.T) {
	h := newHome(t)
	if _, err := h.LoadConfig(); !errors.Is(err, ErrNotJoined) {
		t.Fatalf("LoadConfig of a new home = %v, want ErrNotJoined", err)
	}
	b := newBundle(t, "lab")
	outcome, err := h.Join(b)
	if err != nil || outcome != Joined {
		t.Fatalf("Join = %v, %v; want Joined", outcome, err)
	}
	cfg, err := h.LoadConfig()
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Node != DefaultSettings() || cfg.Network.IPFS.SwarmKey != b.IPFS.SwarmKey {
		t.Errorf("config after join = %+v", cfg)
	}
	if runtime.GOOS != "windows" {
		fi, err := os.Stat(h.ConfigPath())
		if err != nil {
			t.Fatal(err)
		}
		if fi.Mode().Perm() != 0o600 {
			t.Errorf("config.json mode %v, want 0600 (it holds the swarm key)", fi.Mode().Perm())
		}
	}
}

func TestJoinUpdatesSameNetworkAndKeepsSettings(t *testing.T) {
	h := newHome(t)
	b := newBundle(t, "lab")
	if _, err := h.Join(b); err != nil {
		t.Fatal(err)
	}
	cfg, _ := h.LoadConfig()
	cfg.Node.PublicIP, cfg.Node.UIPort = "192.0.2.10", 8080
	if err := h.SaveConfig(cfg); err != nil {
		t.Fatal(err)
	}

	invite := b
	invite.Bootstrap = []string{"/ip4/192.0.2.10/tcp/4001/p2p/12D3KooWServer"}
	invite.Genesis = []byte(strings.ReplaceAll(testGenesis, ",", ", ")) // same genesis, other spacing
	outcome, err := h.Join(invite)
	if err != nil || outcome != Updated {
		t.Fatalf("Join of an invite = %v, %v; want Updated", outcome, err)
	}
	cfg, _ = h.LoadConfig()
	if !reflect.DeepEqual(cfg.Network.Bootstrap, invite.Bootstrap) || cfg.Node.PublicIP != "192.0.2.10" ||
		cfg.Node.UIPort != 8080 {
		t.Errorf("config after update = %+v", cfg)
	}
}

func TestJoinRefusesOtherNetwork(t *testing.T) {
	h := newHome(t)
	if _, err := h.Join(newBundle(t, "lab")); err != nil {
		t.Fatal(err)
	}
	other := newBundle(t, "lab") // same name, fresh swarm key
	var switchErr *SwitchError
	if _, err := h.Join(other); !errors.As(err, &switchErr) {
		t.Fatalf("Join of another network = %v, want a SwitchError", err)
	}
	cfg, _ := h.LoadConfig()
	if cfg.Network.IPFS.SwarmKey == other.IPFS.SwarmKey {
		t.Error("the refused bundle replaced the joined one")
	}
}

func TestJoinValidatesGenesis(t *testing.T) {
	b := newBundle(t, "lab")
	b.Genesis = []byte(`{"model":{"name":"m","dimension":2},"replication":1}`)
	h := newHome(t)
	if _, err := h.Join(b); err == nil || !strings.Contains(err.Error(), "genesis") {
		t.Errorf("Join = %v, want a genesis error", err)
	}
	if _, err := os.Stat(h.ConfigPath()); !errors.Is(err, os.ErrNotExist) {
		t.Error("a rejected bundle was written")
	}
}

func TestSettingsValidate(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*Settings)
		want   string // substring of the error; empty for valid
	}{
		{"defaults", func(*Settings) {}, ""},
		{"public with relay", func(s *Settings) { s.PublicIP, s.RelayService = "192.0.2.10", true }, ""},
		{"ipv6 public", func(s *Settings) { s.PublicIP = "2001:db8::1" }, ""},
		{"bad public", func(s *Settings) { s.PublicIP = "lab.example" }, "not an IP"},
		{"relay without public", func(s *Settings) { s.RelayService = true }, "public address"},
		{"port zero", func(s *Settings) { s.UIPort = 0 }, "ui port 0"},
		{"port too large", func(s *Settings) { s.P2PPort = 70000 }, "p2p port 70000"},
		{"duplicate ports", func(s *Settings) { s.IPFSAPIPort = s.UIPort }, "ui and ipfs-api ports"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			s := DefaultSettings()
			c.mutate(&s)
			err := s.Validate()
			if c.want == "" && err != nil || c.want != "" && (err == nil || !strings.Contains(err.Error(), c.want)) {
				t.Errorf("Validate = %v, want %q", err, c.want)
			}
		})
	}
}

func TestPeerID(t *testing.T) {
	h := newHome(t)
	if id, err := h.PeerID(); err != nil || id != "" {
		t.Errorf("PeerID without identity = %q, %v; want empty", id, err)
	}
	key, _, err := crypto.GenerateEd25519Key(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	data, _ := crypto.MarshalPrivateKey(key)
	if err := h.Init(); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(h.IdentityPath(), data, 0o600); err != nil {
		t.Fatal(err)
	}
	want, _ := peer.IDFromPrivateKey(key)
	if id, err := h.PeerID(); err != nil || id != want.String() {
		t.Errorf("PeerID = %q, %v; want %s", id, err, want)
	}
}

func TestNodeInfoRoundTrip(t *testing.T) {
	h := newHome(t)
	if _, err := h.LoadNodeInfo(); !errors.Is(err, ErrNeverStarted) {
		t.Fatalf("LoadNodeInfo = %v, want ErrNeverStarted", err)
	}
	info := NodeInfo{Network: "lab", PeerID: "12D3KooWA", P2PAddresses: []string{"/ip4/10.0.0.1/tcp/4001/p2p/12D3KooWA"},
		UIURL: "http://127.0.0.1:7080", PID: 42}
	if err := h.SaveNodeInfo(info); err != nil {
		t.Fatal(err)
	}
	got, err := h.LoadNodeInfo()
	if err != nil || !reflect.DeepEqual(got, info) {
		t.Errorf("LoadNodeInfo = %+v, %v; want %+v", got, err, info)
	}
}

func TestInvite(t *testing.T) {
	b := newBundle(t, "lab")
	b.Bootstrap = []string{
		"/ip4/10.0.0.9/tcp/4001/p2p/" + otherID,
		"/ip4/10.0.0.5/tcp/4001/p2p/" + selfID, // stale address of this node
	}
	b.IPFS.Bootstrap = []string{"/ip4/10.0.0.9/tcp/4401/p2p/" + otherIPFS}
	info := NodeInfo{
		Network: "lab",
		PeerID:  selfID,
		P2PAddresses: []string{
			"/ip4/127.0.0.1/tcp/4001/p2p/" + selfID,
			"/ip4/192.0.2.10/tcp/4001/p2p/" + selfID,
			"/ip6/fe80::1/tcp/4001/p2p/" + selfID,
			"/ip4/10.0.0.9/tcp/4001/p2p/" + otherID + "/p2p-circuit/p2p/" + selfID,
		},
		IPFSAddresses: []string{
			"/ip4/127.0.0.1/tcp/4401/p2p/" + selfIPFS,
			"/ip4/192.0.2.10/tcp/4401/p2p/" + selfIPFS,
		},
		RelayService: true,
	}
	got, err := Invite(b, info)
	if err != nil {
		t.Fatal(err)
	}
	wantBootstrap := []string{
		"/ip4/10.0.0.9/tcp/4001/p2p/" + otherID,
		"/ip4/192.0.2.10/tcp/4001/p2p/" + selfID,
		"/ip4/10.0.0.9/tcp/4001/p2p/" + otherID + "/p2p-circuit/p2p/" + selfID,
	}
	if !reflect.DeepEqual(got.Bootstrap, wantBootstrap) {
		t.Errorf("bootstrap = %q\nwant %q", got.Bootstrap, wantBootstrap)
	}
	if want := []string{"/ip4/192.0.2.10/tcp/4001/p2p/" + selfID}; !reflect.DeepEqual(got.Relays, want) {
		t.Errorf("relays = %q, want %q", got.Relays, want)
	}
	wantIPFS := []string{"/ip4/10.0.0.9/tcp/4401/p2p/" + otherIPFS, "/ip4/192.0.2.10/tcp/4401/p2p/" + selfIPFS}
	if !reflect.DeepEqual(got.IPFS.Bootstrap, wantIPFS) {
		t.Errorf("ipfs bootstrap = %q, want %q", got.IPFS.Bootstrap, wantIPFS)
	}
	if got.IPFS.SwarmKey != b.IPFS.SwarmKey || len(b.Relays) != 0 || len(b.Bootstrap) != 2 {
		t.Error("Invite changed the swarm key or modified its input")
	}

	info.RelayService = false
	if got, _ := Invite(b, info); len(got.Relays) != 0 {
		t.Errorf("relays without the relay service = %q, want none", got.Relays)
	}
}

func TestInviteErrors(t *testing.T) {
	b := newBundle(t, "lab")
	if _, err := Invite(b, NodeInfo{Network: "other"}); err == nil || !strings.Contains(err.Error(), `"other"`) {
		t.Errorf("Invite from another network's node = %v", err)
	}
	loopbackOnly := NodeInfo{Network: "lab", P2PAddresses: []string{"/ip4/127.0.0.1/tcp/4001/p2p/" + selfID}}
	if _, err := Invite(b, loopbackOnly); err == nil || !strings.Contains(err.Error(), "loopback") {
		t.Errorf("Invite from a loopback-only node = %v", err)
	}
}

func TestWithoutPeer(t *testing.T) {
	addrs := []string{"/ip4/10.0.0.1/tcp/4001/p2p/A", "/ip4/10.0.0.2/tcp/4001/p2p/B"}
	if got := WithoutPeer(addrs, "A"); !reflect.DeepEqual(got, addrs[1:]) {
		t.Errorf("WithoutPeer = %q", got)
	}
	if got := WithoutPeer(addrs, ""); !reflect.DeepEqual(got, addrs) {
		t.Errorf("WithoutPeer of no peer = %q", got)
	}
}
