package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/app"
	"github.com/lakshyajain-0291/FileNest/node/internal/bundle"
)

const testGenesis = `{
  "model": {"name": "test-model", "dimension": 2},
  "hierarchy": {"maxDepth": 2, "alpha1": 1.0, "beta0": 0.5},
  "replication": 1,
  "roots": [{"vector": [1, 0], "count": "1"}]
}`

// serverID is a valid peer ID (addresses are parsed by invites).
const serverID = "12D3KooWMxEaJPjXHYJLm2f7uNu9cSMbZmq5PfuoHNbcC5wNvBrz"

// createNetwork runs `network create` and returns the bundle's path.
func createNetwork(t *testing.T, te *testEnv) string {
	t.Helper()
	dir := t.TempDir()
	genesis := filepath.Join(dir, "genesis.json")
	if err := os.WriteFile(genesis, []byte(testGenesis), 0o600); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "lab.fnet")
	te.mustRun(t, "network", "create", "--genesis", genesis, "--embedder", "192.0.2.10:50051",
		"--name", "lab", "--default-threshold", "0.35", "--out", out)
	return out
}

func TestNetworkCreate(t *testing.T) {
	te := newTestEnv(t)
	path := createNetwork(t, te)
	b, err := bundle.Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if b.Name != "lab" || b.Embedder != "192.0.2.10:50051" || b.DefaultThreshold != 0.35 {
		t.Errorf("bundle = %+v", b)
	}
	if !strings.Contains(te.out.String(), "secret key") {
		t.Errorf("no warning about the secret key:\n%s", te.out)
	}

	genesis := filepath.Join(filepath.Dir(path), "genesis.json")
	if code := te.run(t.Context(), "network", "create", "--genesis", genesis, "--embedder", "e:1",
		"--name", "lab", "--out", path); code != 1 || !strings.Contains(te.err.String(), "already exists") {
		t.Errorf("creating over an existing bundle: exit %d, stderr %s", code, te.err)
	}
}

func TestNetworkCreateRejectsBadGenesis(t *testing.T) {
	te := newTestEnv(t)
	genesis := filepath.Join(t.TempDir(), "genesis.json")
	if err := os.WriteFile(genesis, []byte(`{"model":{"name":"m"},"roots":[]}`), 0o600); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(t.TempDir(), "x.fnet")
	if code := te.run(t.Context(), "network", "create", "--genesis", genesis, "--embedder", "e:1",
		"--name", "lab", "--out", out); code != 1 || !strings.Contains(te.err.String(), "genesis") {
		t.Errorf("exit %d, stderr %s; want a genesis error", code, te.err)
	}
	if _, err := os.Stat(out); err == nil {
		t.Error("a bundle was written for a bad genesis")
	}
}

func TestJoinInviteAndRejoin(t *testing.T) {
	server := newTestEnv(t)
	labPath := createNetwork(t, server)
	server.mustRun(t, "join", labPath)

	if code := server.run(t.Context(), "network", "invite"); code != 1 ||
		!strings.Contains(server.err.String(), "filenest start") {
		t.Fatalf("invite before the first start: exit %d, stderr %s", code, server.err)
	}
	if err := server.home.SaveNodeInfo(app.NodeInfo{
		Network:       "lab",
		PeerID:        serverID,
		P2PAddresses:  []string{"/ip4/127.0.0.1/tcp/4001/p2p/" + serverID, "/ip4/192.0.2.10/tcp/4001/p2p/" + serverID},
		IPFSAddresses: []string{"/ip4/192.0.2.10/tcp/4401/p2p/" + serverID},
		RelayService:  true,
		Started:       time.Now(),
	}); err != nil {
		t.Fatal(err)
	}
	invitePath := filepath.Join(t.TempDir(), "lab-invite.fnet")
	server.mustRun(t, "network", "invite", "--out", invitePath)
	invite, err := bundle.Load(invitePath)
	if err != nil {
		t.Fatal(err)
	}
	want := "/ip4/192.0.2.10/tcp/4001/p2p/" + serverID
	if len(invite.Bootstrap) != 1 || invite.Bootstrap[0] != want || len(invite.Relays) != 1 ||
		len(invite.IPFS.Bootstrap) != 1 {
		t.Errorf("invite = %+v", invite)
	}

	laptop := newTestEnv(t)
	out := laptop.mustRun(t, "join", invitePath)
	if !strings.Contains(out, `Joined network "lab"`) {
		t.Errorf("join output %q", out)
	}
	out = laptop.mustRun(t, "join", invitePath)
	if !strings.Contains(out, `Updated network "lab"`) {
		t.Errorf("second join output %q", out)
	}

	other := createNetwork(t, newTestEnv(t))
	if code := laptop.run(t.Context(), "join", other); code != 1 ||
		!strings.Contains(laptop.err.String(), "belongs to network") ||
		!strings.Contains(laptop.err.String(), "--home") {
		t.Errorf("joining another network: exit %d, stderr %s", code, laptop.err)
	}
	cfg, err := laptop.home.LoadConfig()
	if err != nil || cfg.Network.IPFS.SwarmKey != invite.IPFS.SwarmKey {
		t.Errorf("the refused join changed the configuration: %v", err)
	}
}

func TestJoinMissingFile(t *testing.T) {
	te := newTestEnv(t)
	if code := te.run(t.Context(), "join", filepath.Join(t.TempDir(), "absent.fnet")); code != 1 ||
		!strings.Contains(te.err.String(), "no such file") {
		t.Errorf("exit %d, stderr %s", code, te.err)
	}
}

func TestTokens(t *testing.T) {
	te := newTestEnv(t)
	te.mustRun(t, "join", createNetwork(t, te))
	if out := te.mustRun(t, "token", "list"); !strings.Contains(out, "No tokens") {
		t.Errorf("empty list: %q", out)
	}
	out := te.mustRun(t, "token", "create", "--name", "alice")
	lines := strings.Split(out, "\n")
	if len(lines) < 3 {
		t.Fatalf("token create output %q", out)
	}
	token := strings.TrimSpace(lines[2])
	store, err := app.OpenTokens(te.home.TokensPath())
	if err != nil {
		t.Fatal(err)
	}
	if !store.Valid(token) {
		t.Errorf("printed token %q is not valid", token)
	}
	if out := te.mustRun(t, "token", "list"); !strings.Contains(out, "alice") || strings.Contains(out, token) {
		t.Errorf("list = %q, want alice without the token", out)
	}
	te.mustRun(t, "token", "revoke", "alice")
	if store.Valid(token) {
		t.Error("revoked token still valid")
	}
	if code := te.run(t.Context(), "token", "revoke", "alice"); code != 1 ||
		!strings.Contains(te.err.String(), "no such token") {
		t.Errorf("revoking twice: exit %d, stderr %s", code, te.err)
	}
}
