package daemon

import (
	"log/slog"
	"net"
	"strings"
	"testing"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"

	nodev1 "github.com/lakshyajain-0291/FileNest/node/gen/filenest/api/node/v1"
	"github.com/lakshyajain-0291/FileNest/node/internal/config"
	"github.com/lakshyajain-0291/FileNest/node/internal/network/p2p"
	"github.com/lakshyajain-0291/FileNest/node/internal/overlay"
)

const testGenesis = `{
  "model": {"name": "test-model", "dimension": 2},
  "hierarchy": {"maxDepth": 2, "alpha1": 1.0, "beta0": 0.5},
  "replication": 1,
  "roots": [{"vector": [1, 0], "count": "1"}]
}`

func overlayConfig(t *testing.T) overlay.Config {
	t.Helper()
	cfg, err := config.Parse([]byte(testGenesis), config.Local{Logger: slog.New(slog.DiscardHandler)})
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

// freeAddr returns a loopback TCP address that was free a moment ago.
func freeAddr(t *testing.T) string {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := lis.Addr().String()
	lis.Close()
	return addr
}

func options(t *testing.T, p2pPort string) Options {
	return Options{
		Overlay: overlayConfig(t),
		P2P: p2p.Config{
			ListenAddrs: []string{"/ip4/127.0.0.1/tcp/" + p2pPort},
			Logger:      slog.New(slog.DiscardHandler),
		},
		APIAddr: "127.0.0.1:0",
	}
}

func TestStartServesAndCloses(t *testing.T) {
	d, err := Start(t.Context(), options(t, "0"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { d.Close() })

	if addrs := d.Addrs(); len(addrs) == 0 || !strings.HasSuffix(addrs[0], "/p2p/"+d.PeerID()) {
		t.Errorf("Addrs = %v, want addresses ending in /p2p/%s", addrs, d.PeerID())
	}
	if got := string(d.Node().Status().PeerID); got != d.PeerID() {
		t.Errorf("node peer ID %q, want the host's %q", got, d.PeerID())
	}
	if peers := d.Peers(); len(peers) != 0 {
		t.Errorf("Peers = %v, want none in a one-peer network", peers)
	}

	conn, err := grpc.NewClient(d.APIAddr().String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	status, err := nodev1.NewNodeServiceClient(conn).GetStatus(t.Context(), &nodev1.GetStatusRequest{})
	if err != nil {
		t.Fatalf("GetStatus over the API: %v", err)
	}
	if status.GetPeerId() != d.PeerID() {
		t.Errorf("API peer ID %q, want %q", status.GetPeerId(), d.PeerID())
	}

	if err := d.Close(); err != nil {
		t.Fatalf("Close = %v", err)
	}
	if err := d.Close(); err != nil {
		t.Errorf("second Close = %v, want nil", err)
	}
	select {
	case err := <-d.Failed():
		t.Errorf("Failed reported %v after a clean Close", err)
	default:
	}
}

func TestStartAPIAddressInUse(t *testing.T) {
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer lis.Close()
	opts := options(t, "0")
	opts.APIAddr = lis.Addr().String()
	if _, err := Start(t.Context(), opts); err == nil || !strings.HasPrefix(err.Error(), "api:") {
		t.Errorf("Start = %v, want an api error", err)
	}
}

// A failure after the host started releases the API and p2p addresses.
func TestStartFailureReleasesEverything(t *testing.T) {
	apiAddr, p2pAddr := freeAddr(t), freeAddr(t)
	_, p2pPort, _ := net.SplitHostPort(p2pAddr)
	opts := options(t, p2pPort)
	opts.APIAddr = apiAddr
	opts.Overlay.Replication = 0 // rejected by overlay.New

	if _, err := Start(t.Context(), opts); err == nil || !strings.Contains(err.Error(), "create overlay node") {
		t.Fatalf("Start = %v, want an overlay error", err)
	}
	for _, addr := range []string{apiAddr, p2pAddr} {
		lis, err := net.Listen("tcp", addr)
		if err != nil {
			t.Errorf("%s still in use after the failed start: %v", addr, err)
			continue
		}
		lis.Close()
	}
}
