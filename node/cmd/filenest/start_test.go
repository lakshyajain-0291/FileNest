package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/app"
	"github.com/lakshyajain-0291/FileNest/node/internal/bundle"
	"github.com/lakshyajain-0291/FileNest/node/internal/daemon"
	"github.com/lakshyajain-0291/FileNest/node/internal/kubo"
	"github.com/lakshyajain-0291/FileNest/node/internal/network"
	"github.com/lakshyajain-0291/FileNest/node/internal/network/memnet"
	"github.com/lakshyajain-0291/FileNest/node/internal/overlay"
	"github.com/lakshyajain-0291/FileNest/node/internal/service"
)

// events records what the fake components did, in order.
type events struct {
	mu  sync.Mutex
	log []string
}

func (e *events) add(s string) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.log = append(e.log, s)
}

func (e *events) list() []string {
	e.mu.Lock()
	defer e.mu.Unlock()
	return slices.Clone(e.log)
}

type fakeIPFS struct{ ev *events }

func (f fakeIPFS) APIURL() string      { return "http://127.0.0.1:5001" }
func (f fakeIPFS) Addresses() []string { return []string{"/ip4/127.0.0.1/tcp/4401/p2p/" + serverID} }
func (f fakeIPFS) Stop() error         { f.ev.add("stop ipfs"); return nil }

func (f fakeIPFS) Pin(context.Context, string) error { return nil }

type fakePeer struct{ ev *events }

func (f fakePeer) Node() *overlay.Node { return nil }

func (f fakePeer) Network() network.Network { return memnet.NewHub().Join() }
func (f fakePeer) PeerID() string           { return serverID }
func (f fakePeer) Addrs() []string          { return []string{"/ip4/127.0.0.1/tcp/4001/p2p/" + serverID} }
func (f fakePeer) Peers() []string          { return nil }
func (f fakePeer) APIAddr() net.Addr        { return &net.TCPAddr{IP: net.IPv4(127, 0, 0, 1), Port: 7070} }
func (f fakePeer) Failed() <-chan error     { return nil }
func (f fakePeer) Close() error             { f.ev.add("close peer"); return nil }

type fakeService struct {
	service.API // unused methods
	ev          *events
}

func (f fakeService) Close() error { f.ev.add("close service"); return nil }

// Library answers the probe of `filenest info` and `filenest stop`.
func (f fakeService) Library(context.Context) ([]service.LibraryEntry, error) { return nil, nil }

func (f fakeService) Status(context.Context) (service.Status, error) {
	return service.Status{ConnectedPeers: 1, Peers: []string{serverID}, Embedder: service.Healthy, IPFS: service.Healthy}, nil
}

// fakeDeps returns constructors of fakes recording into ev; the one named
// failing fails instead.
func fakeDeps(ev *events, failing string) (dependencies, *service.Config) {
	var svcCfg service.Config
	boom := errors.New("boom")
	return dependencies{
		startIPFS: func(_ context.Context, cfg kubo.Config) (ipfsNode, error) {
			if failing == "ipfs" {
				return nil, boom
			}
			ev.add("start ipfs")
			return fakeIPFS{ev}, nil
		},
		startPeer: func(_ context.Context, opts daemon.Options) (peerNode, error) {
			if failing == "peer" {
				return nil, boom
			}
			ev.add("start peer")
			return fakePeer{ev}, nil
		},
		newService: func(_ context.Context, cfg service.Config) (appService, error) {
			if failing == "service" {
				return nil, boom
			}
			svcCfg = cfg
			ev.add("start service")
			return fakeService{ev: ev}, nil
		},
	}, &svcCfg
}

func testConfig(t *testing.T) app.Config {
	t.Helper()
	b, err := bundle.Create("lab", []byte(testGenesis), "192.0.2.10:50051", 0.4)
	if err != nil {
		t.Fatal(err)
	}
	b.Bootstrap = []string{"/ip4/10.0.0.1/tcp/4001/p2p/" + serverID, "/ip4/10.0.0.2/tcp/4001/p2p/12D3KooWOther"}
	b.Relays = []string{"/ip4/10.0.0.2/tcp/4001/p2p/12D3KooWOther"}
	b.IPFS.Bootstrap = []string{"/ip4/10.0.0.2/tcp/4401/p2p/12D3KooWOtherIPFS"}
	return app.Config{Network: b, Node: app.DefaultSettings()}
}

func discard() *slog.Logger { return slog.New(slog.DiscardHandler) }

func discardLogs() nodeLogs { return nodeLogs{log: discard(), events: discard()} }

func TestPlanStartLaptop(t *testing.T) {
	home := app.Home{Dir: t.TempDir()}
	cfg := testConfig(t)
	plan, err := planStart(home, cfg, serverID, "v1", nil, discardLogs())
	if err != nil {
		t.Fatal(err)
	}
	p := plan.peer.P2P
	if want := []string{"/ip4/0.0.0.0/tcp/4001"}; !reflect.DeepEqual(p.ListenAddrs, want) {
		t.Errorf("listen = %q, want %q", p.ListenAddrs, want)
	}
	if want := cfg.Network.Bootstrap[1:]; !reflect.DeepEqual(p.Bootstrap, want) {
		t.Errorf("bootstrap = %q, want %q (without this node)", p.Bootstrap, want)
	}
	if !reflect.DeepEqual(p.Relays, cfg.Network.Relays) || p.RelayService || !strings.HasPrefix(p.MDNSService, "filenest-") {
		t.Errorf("laptop p2p config = %+v, want the bundle's relays and mDNS", p)
	}
	if p.IdentityPath != home.IdentityPath() || plan.peer.APIAddr != "127.0.0.1:7070" {
		t.Errorf("identity %q, gRPC %q", p.IdentityPath, plan.peer.APIAddr)
	}
	wantIPFS := kubo.Config{Home: home.Dir, SwarmKey: cfg.Network.IPFS.SwarmKey, Bootstrap: cfg.Network.IPFS.Bootstrap,
		SwarmListen: "/ip4/0.0.0.0/tcp/4401", APIPort: 5001, Logger: plan.ipfs.Logger}
	if !reflect.DeepEqual(plan.ipfs, wantIPFS) {
		t.Errorf("ipfs = %+v\nwant %+v", plan.ipfs, wantIPFS)
	}
	s := plan.service
	if s.Embedder != "192.0.2.10:50051" || s.DefaultThreshold != 0.4 || s.NetworkName != "lab" ||
		s.LibraryPath != home.LibraryPath() || s.Version != "v1" {
		t.Errorf("service = %+v", s)
	}
	if plan.httpAddr != "127.0.0.1:7080" || plan.uiURL != "http://127.0.0.1:7080" {
		t.Errorf("http %q, ui %q", plan.httpAddr, plan.uiURL)
	}
	if plan.peer.Overlay.Model != "test-model" || plan.peer.Overlay.StatePath != home.StatePath() {
		t.Errorf("overlay config not from the bundle's genesis with the home's state file: %+v", plan.peer.Overlay)
	}
	if want := []network.PeerID{"12D3KooWOther"}; plan.anchorServe || !slices.Equal(plan.anchors, want) {
		t.Errorf("anchor serve %v, anchors %q; want a laptop anchoring at its relays %q", plan.anchorServe, plan.anchors, want)
	}
}

func TestPlanStartServer(t *testing.T) {
	cfg := testConfig(t)
	cfg.Node.PublicIP, cfg.Node.RelayService, cfg.Node.ServeLAN = "192.0.2.10", true, true
	plan, err := planStart(app.Home{Dir: t.TempDir()}, cfg, "", "v1", nil, discardLogs())
	if err != nil {
		t.Fatal(err)
	}
	p := plan.peer.P2P
	if want := []string{"/ip4/192.0.2.10/tcp/4001"}; !reflect.DeepEqual(p.ListenAddrs, want) {
		t.Errorf("listen = %q, want %q", p.ListenAddrs, want)
	}
	if len(p.Relays) != 0 || !p.RelayService || p.MDNSService != "" || len(p.Bootstrap) != 2 {
		t.Errorf("server p2p config = %+v, want no relays, the relay service and the whole bootstrap", p)
	}
	if !plan.anchorServe || len(plan.anchors) != 0 {
		t.Errorf("anchor serve %v, anchors %q; want a relay node serving anchors", plan.anchorServe, plan.anchors)
	}
	if plan.ipfs.SwarmListen != "/ip4/192.0.2.10/tcp/4401" || plan.httpAddr != ":7080" ||
		plan.uiURL != "http://127.0.0.1:7080" {
		t.Errorf("ipfs listen %q, http %q, ui %q", plan.ipfs.SwarmListen, plan.httpAddr, plan.uiURL)
	}

	cfg.Node.PublicIP = "2001:db8::1"
	plan, err = planStart(app.Home{Dir: t.TempDir()}, cfg, "", "v1", nil, discardLogs())
	if err != nil || plan.peer.P2P.ListenAddrs[0] != "/ip6/2001:db8::1/tcp/4001" {
		t.Errorf("IPv6 listen = %v, %v", plan.peer.P2P.ListenAddrs, err)
	}
}

func TestMDNSServiceSeparatesNetworks(t *testing.T) {
	a, b := testConfig(t).Network, testConfig(t).Network // same name, different keys
	if mdnsService(a.IPFS.SwarmKey) == mdnsService(b.IPFS.SwarmKey) {
		t.Error("two networks share an mDNS service name")
	}
	if name := mdnsService(a.IPFS.SwarmKey); !regexp.MustCompile(`^[a-z0-9-]{1,63}$`).MatchString(name) {
		t.Errorf("mDNS service name %q is not a DNS label", name)
	}
}

func TestCheckPorts(t *testing.T) {
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer lis.Close()
	err = checkPorts([]portUse{{"127.0.0.1:0", "--ok"}, {lis.Addr().String(), "--ui-port"}})
	if err == nil || !strings.Contains(err.Error(), "--ui-port") || strings.Contains(err.Error(), "--ok") {
		t.Errorf("checkPorts = %v, want only the taken port reported with its flag", err)
	}
}

// testPlan is a plan for fakes with a free HTTP port.
func testPlan(t *testing.T) startPlan {
	plan, err := planStart(app.Home{Dir: t.TempDir()}, testConfig(t), "", "v1", nil, discardLogs())
	if err != nil {
		t.Fatal(err)
	}
	plan.httpAddr = "127.0.0.1:0"
	return plan
}

func TestStartNodeFailureStopsWhatStarted(t *testing.T) {
	cases := []struct {
		failing string
		want    []string
	}{
		{"ipfs", nil},
		{"peer", []string{"start ipfs", "stop ipfs"}},
		{"service", []string{"start ipfs", "start peer", "close peer", "stop ipfs"}},
	}
	for _, c := range cases {
		t.Run(c.failing, func(t *testing.T) {
			ev := &events{}
			deps, _ := fakeDeps(ev, c.failing)
			n, err := startNode(t.Context(), deps, testPlan(t))
			if err == nil || n != nil || !strings.Contains(err.Error(), "boom") {
				t.Fatalf("startNode = %v, %v; want the constructor's error", n, err)
			}
			if got := ev.list(); !reflect.DeepEqual(got, c.want) {
				t.Errorf("events = %q, want %q", got, c.want)
			}
		})
	}
}

func TestStartNodeHTTPPortTaken(t *testing.T) {
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer lis.Close()
	ev := &events{}
	deps, _ := fakeDeps(ev, "")
	plan := testPlan(t)
	plan.httpAddr = lis.Addr().String()
	if _, err := startNode(t.Context(), deps, plan); err == nil || !strings.Contains(err.Error(), "web UI") {
		t.Fatalf("startNode = %v, want a web UI error", err)
	}
	want := []string{"start ipfs", "start peer", "start service", "close service", "close peer", "stop ipfs"}
	if got := ev.list(); !reflect.DeepEqual(got, want) {
		t.Errorf("events = %q, want %q", got, want)
	}
}

func TestStartNodeWiresService(t *testing.T) {
	ev := &events{}
	deps, svcCfg := fakeDeps(ev, "")
	n, err := startNode(t.Context(), deps, testPlan(t))
	if err != nil {
		t.Fatal(err)
	}
	if svcCfg.IPFSAPI != "http://127.0.0.1:5001" || svcCfg.Peers == nil || svcCfg.Addresses == nil ||
		svcCfg.Embedder != "192.0.2.10:50051" || svcCfg.Anchor == nil {
		t.Errorf("service config = %+v", *svcCfg)
	}
	if err := n.stop(); err != nil {
		t.Fatal(err)
	}
	want := []string{"start ipfs", "start peer", "start service", "close service", "close peer", "stop ipfs"}
	if got := ev.list(); !reflect.DeepEqual(got, want) {
		t.Errorf("events = %q, want %q", got, want)
	}
}

// freePort returns a loopback TCP port that was free a moment ago.
func freePort(t *testing.T) string {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer lis.Close()
	return strconv.Itoa(lis.Addr().(*net.TCPAddr).Port)
}

// The start command runs the composition until cancelled, records node.json,
// serves HTTP, remembers its settings, and stops everything in reverse order.
func TestStartCommand(t *testing.T) {
	te := newTestEnv(t)
	te.mustRun(t, "join", createNetwork(t, te))
	ev := &events{}
	te.deps, _ = fakeDeps(ev, "")
	browsed := make(chan string, 1)
	te.openBrowser = func(url string) error {
		browsed <- url
		return nil
	}
	uiPort := freePort(t)
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan int)
	go func() {
		done <- te.run(ctx, "start", "--public", "127.0.0.1", "--ui-port", uiPort, "--p2p-port", freePort(t),
			"--ipfs-port", freePort(t), "--ipfs-api-port", freePort(t), "--grpc-port", freePort(t))
	}()

	url := "http://127.0.0.1:" + uiPort
	select {
	case opened := <-browsed:
		if opened != url {
			t.Errorf("browser opened %s, want %s", opened, url)
		}
	case code := <-done:
		cancel()
		t.Fatalf("start ended with exit %d\nstdout:\n%s\nstderr:\n%s", code, te.out, te.err)
	}
	resp, err := http.Get(url + "/")
	if err != nil {
		t.Fatalf("the web UI is not served: %v", err)
	}
	io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
	info, err := te.home.LoadNodeInfo()
	if err != nil {
		t.Fatal(err)
	}
	if info.Network != "lab" || info.PeerID != serverID || info.UIURL != url || len(info.IPFSAddresses) != 1 {
		t.Errorf("node.json = %+v", info)
	}

	cancel()
	if code := <-done; code != 0 {
		t.Fatalf("start: exit %d\nstderr:\n%s", code, te.err)
	}
	want := []string{"start ipfs", "start peer", "start service", "close service", "close peer", "stop ipfs"}
	if got := ev.list(); !reflect.DeepEqual(got, want) {
		t.Errorf("events = %q, want %q", got, want)
	}
	for _, s := range []string{"FileNest is running", url, "Stopped."} {
		if !strings.Contains(te.out.String(), s) {
			t.Errorf("output lacks %q:\n%s", s, te.out)
		}
	}
	cfg, err := te.home.LoadConfig()
	if err != nil || cfg.Node.PublicIP != "127.0.0.1" || strconv.Itoa(cfg.Node.UIPort) != uiPort {
		t.Errorf("settings not remembered: %+v, %v", cfg.Node, err)
	}

	// The event log has the node's life, every record naming the peer.
	var msgs []string
	for _, r := range eventRecords(t, te.home.TracePath()) {
		if r["peer"] != serverID {
			t.Errorf("event without the peer: %v", r)
		}
		msgs = append(msgs, r["msg"].(string))
	}
	if want := []string{"node.start", "node.status", "node.stop"}; !slices.Equal(msgs, want) {
		t.Errorf("events = %q, want %q", msgs, want)
	}
}

// eventRecords decodes an event log.
func eventRecords(t *testing.T, path string) []map[string]any {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var out []map[string]any
	for line := range strings.Lines(string(data)) {
		var m map[string]any
		if err := json.Unmarshal([]byte(line), &m); err != nil {
			t.Fatalf("event %q: %v", line, err)
		}
		out = append(out, m)
	}
	return out
}

// statusSequence is a service whose Status answers from a script, one
// entry per call, repeating the last.
type statusSequence struct {
	service.API
	mu    sync.Mutex
	seq   []service.Status
	calls int
}

func (s *statusSequence) Status(context.Context) (service.Status, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	st := s.seq[min(s.calls, len(s.seq)-1)]
	s.calls++
	return st, nil
}

func (s *statusSequence) done() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.calls > len(s.seq)+2
}

func TestMonitorStatusLogsChanges(t *testing.T) {
	one := service.Status{ConnectedPeers: 1, Peers: []string{"B"}, Embedder: service.Healthy, IPFS: service.Healthy}
	two := one
	two.ConnectedPeers, two.Peers = 2, []string{"C", "B"}
	down := two
	down.Embedder = service.Unavailable
	svc := &statusSequence{seq: []service.Status{one, one, two, two, down}}

	var buf syncBuffer
	ctx, cancel := context.WithCancel(t.Context())
	stopped := make(chan struct{})
	go func() {
		monitorStatus(ctx, svc, slog.New(slog.NewJSONHandler(&buf, nil)), time.Millisecond)
		close(stopped)
	}()
	for !svc.done() {
		time.Sleep(time.Millisecond)
	}
	cancel()
	<-stopped

	var got []string
	for line := range strings.Lines(buf.String()) {
		var m map[string]any
		if err := json.Unmarshal([]byte(line), &m); err != nil {
			t.Fatal(err)
		}
		got = append(got, fmt.Sprintf("%v %v %v", m["peers"], m["connected"], m["embedder"]))
	}
	want := []string{"1 [B] ok", "2 [B C] ok", "2 [B C] unavailable"}
	if !slices.Equal(got, want) {
		t.Errorf("node.status events = %q, want one per change %q", got, want)
	}
}

func TestStartRejectsInvalidSettings(t *testing.T) {
	te := newTestEnv(t)
	te.mustRun(t, "join", createNetwork(t, te))
	if code := te.run(t.Context(), "start", "--relay-service"); code != 2 ||
		!strings.Contains(te.err.String(), "public address") {
		t.Errorf("exit %d, stderr %s", code, te.err)
	}
	if cfg, _ := te.home.LoadConfig(); cfg.Node.RelayService {
		t.Error("invalid settings were saved")
	}
}

func TestLANHosts(t *testing.T) {
	addrs := []string{
		"/ip4/127.0.0.1/tcp/4001/p2p/" + serverID,
		"/ip4/10.0.0.5/tcp/4001/p2p/" + serverID,
		"/ip4/10.0.0.5/udp/4001/quic-v1/p2p/" + serverID,
		"/ip6/2001:db8::1/tcp/4001/p2p/" + serverID,
	}
	if got := lanHosts("", addrs); !slices.Equal(got, []string{"10.0.0.5"}) {
		t.Errorf("lanHosts = %q", got)
	}
	if got := lanHosts("192.0.2.10", addrs); !slices.Equal(got, []string{"192.0.2.10"}) {
		t.Errorf("lanHosts with a public IP = %q", got)
	}
}

// shipped writes a fake filenest executable, and an ipfs next to it if
// withIPFS, into a new directory and returns the executable's path.
func shipped(t *testing.T, withIPFS bool) string {
	t.Helper()
	dir := t.TempDir()
	exe := filepath.Join(dir, "filenest.exe")
	if err := os.WriteFile(exe, nil, 0o755); err != nil {
		t.Fatal(err)
	}
	if withIPFS {
		if err := os.WriteFile(filepath.Join(dir, kubo.BinaryName(runtime.GOOS)), nil, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	return exe
}

func TestShippedIPFS(t *testing.T) {
	c := &cli{env: &env{}}
	if got := c.shippedIPFS(); got != "" {
		t.Errorf("without an executable: %q", got)
	}
	exe := shipped(t, true)
	c.executable = func() (string, error) { return exe, nil }
	if want := filepath.Join(filepath.Dir(exe), kubo.BinaryName(runtime.GOOS)); c.shippedIPFS() != want {
		t.Errorf("shippedIPFS = %q, want %q", c.shippedIPFS(), want)
	}
	bare := shipped(t, false)
	c.executable = func() (string, error) { return bare, nil }
	if got := c.shippedIPFS(); got != "" {
		t.Errorf("with no ipfs next to filenest: %q", got)
	}
}

// A link to filenest (e.g. /usr/local/bin/filenest) leads to the directory
// it was installed in.
func TestShippedIPFSFollowsLinks(t *testing.T) {
	exe := shipped(t, true)
	c := &cli{env: &env{}}
	link := filepath.Join(t.TempDir(), "filenest")
	if err := os.Symlink(exe, link); err != nil {
		t.Skipf("cannot create a symbolic link here: %v", err)
	}
	c.executable = func() (string, error) { return link, nil }
	if want := filepath.Join(filepath.Dir(exe), kubo.BinaryName(runtime.GOOS)); c.shippedIPFS() != want {
		t.Errorf("through a link: shippedIPFS = %q, want %q", c.shippedIPFS(), want)
	}
}

func TestStartRunsShippedIPFS(t *testing.T) {
	te := newTestEnv(t)
	te.mustRun(t, "join", createNetwork(t, te))
	exe := shipped(t, true)
	te.executable = func() (string, error) { return exe, nil }
	deps, _ := fakeDeps(&events{}, "")
	binaries := make(chan string, 1)
	startIPFS := deps.startIPFS
	deps.startIPFS = func(ctx context.Context, cfg kubo.Config) (ipfsNode, error) {
		binaries <- cfg.Binary
		return startIPFS(ctx, cfg)
	}
	te.deps = deps
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan int)
	go func() {
		done <- te.run(ctx, "start", "--no-browser", "--ui-port", freePort(t), "--p2p-port", freePort(t),
			"--ipfs-port", freePort(t), "--ipfs-api-port", freePort(t), "--grpc-port", freePort(t))
	}()
	select {
	case got := <-binaries:
		if want := filepath.Join(filepath.Dir(exe), kubo.BinaryName(runtime.GOOS)); got != want {
			t.Errorf("IPFS ran %q, want the shipped %q", got, want)
		}
	case code := <-done:
		t.Fatalf("start ended with exit %d\nstderr:\n%s", code, te.err)
	}
	cancel()
	if code := <-done; code != 0 {
		t.Fatalf("start: exit %d\nstderr:\n%s", code, te.err)
	}
	if strings.Contains(te.out.String(), "downloads IPFS") {
		t.Errorf("output promises a download although IPFS is shipped:\n%s", te.out)
	}
}
