package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"time"

	ma "github.com/multiformats/go-multiaddr"
	manet "github.com/multiformats/go-multiaddr/net"

	"github.com/lakshyajain-0291/FileNest/node/internal/anchor"
	"github.com/lakshyajain-0291/FileNest/node/internal/app"
	"github.com/lakshyajain-0291/FileNest/node/internal/config"
	"github.com/lakshyajain-0291/FileNest/node/internal/daemon"
	"github.com/lakshyajain-0291/FileNest/node/internal/httpapi"
	"github.com/lakshyajain-0291/FileNest/node/internal/kubo"
	"github.com/lakshyajain-0291/FileNest/node/internal/network"
	"github.com/lakshyajain-0291/FileNest/node/internal/network/p2p"
	"github.com/lakshyajain-0291/FileNest/node/internal/oplog"
	"github.com/lakshyajain-0291/FileNest/node/internal/overlay"
	"github.com/lakshyajain-0291/FileNest/node/internal/service"
)

// HTTP server limits. Uploads and downloads may be large and slow, so the
// body timeouts only cut off clients that stall for minutes.
const (
	httpReadHeaderTimeout = 10 * time.Second
	// anchorRequestTimeout bounds asking the relays to keep a copy of an
	// added file; they acknowledge before fetching it.
	anchorRequestTimeout = 10 * time.Second
	httpBodyTimeout      = 10 * time.Minute
	httpIdleTimeout      = 2 * time.Minute
	httpMaxHeaderBytes   = 64 << 10
	// httpShutdownGrace bounds how long stopping waits for open requests.
	httpShutdownGrace = 5 * time.Second
	// statusInterval is how often the node checks whether its status
	// changed, for the node.status events of its event log.
	statusInterval = 30 * time.Second
)

// ipfsNode is the managed IPFS node (*kubo.Process).
type ipfsNode interface {
	APIURL() string
	Addresses() []string
	Pin(ctx context.Context, cid string) error
	Stop() error
}

// peerNode is the running peer (*daemon.Daemon).
type peerNode interface {
	Node() *overlay.Node
	Network() network.Network
	PeerID() string
	Addrs() []string
	Peers() []string
	APIAddr() net.Addr
	Failed() <-chan error
	Close() error
}

// appService is the application service (*service.Service).
type appService interface {
	service.API
	Close() error
}

// dependencies are the constructors `start` composes; tests replace them.
type dependencies struct {
	startIPFS  func(context.Context, kubo.Config) (ipfsNode, error)
	startPeer  func(context.Context, daemon.Options) (peerNode, error)
	newService func(context.Context, service.Config) (appService, error)
}

func defaultDependencies() dependencies {
	return dependencies{
		startIPFS: func(ctx context.Context, cfg kubo.Config) (ipfsNode, error) {
			p, err := kubo.Start(ctx, cfg)
			if err != nil {
				return nil, err
			}
			return p, nil
		},
		startPeer: func(ctx context.Context, opts daemon.Options) (peerNode, error) {
			d, err := daemon.Start(ctx, opts)
			if err != nil {
				return nil, err
			}
			return d, nil
		},
		newService: func(ctx context.Context, cfg service.Config) (appService, error) {
			s, err := service.New(ctx, cfg)
			if err != nil {
				return nil, err
			}
			return s, nil
		},
	}
}

func (c *cli) start(ctx context.Context, args []string) error {
	fs := c.flagSet("start")
	headless := fs.Bool("headless", false,
		"run without a screen (servers): no browser, and logs also go to the terminal for service managers")
	noBrowser := fs.Bool("no-browser", false, "do not open the web UI in a browser")
	// Settings flags write into s; those given are copied into the saved
	// settings below.
	s := app.DefaultSettings()
	fs.StringVar(&s.PublicIP, "public", "",
		"listen on this `IP`, which other machines can dial directly (servers); no relays are used")
	fs.BoolVar(&s.RelayService, "relay-service", false,
		"relay connections for laptops behind firewalls (needs --public)")
	fs.BoolVar(&s.ServeLAN, "serve-lan", false,
		"serve the web UI and HTTP API to other machines too; they need an access token")
	fs.IntVar(&s.P2PPort, "p2p-port", s.P2PPort, "peer-to-peer `port`")
	fs.IntVar(&s.UIPort, "ui-port", s.UIPort, "web UI and HTTP API `port`")
	fs.IntVar(&s.GRPCPort, "grpc-port", s.GRPCPort, "gRPC API `port` for the Python SDK (this machine only)")
	fs.IntVar(&s.IPFSPort, "ipfs-port", s.IPFSPort, "IPFS swarm `port`")
	fs.IntVar(&s.IPFSAPIPort, "ipfs-api-port", s.IPFSAPIPort,
		"IPFS API `port` (this machine only); change it if another IPFS uses it")
	rest, err := c.parse(fs, args)
	if err != nil {
		return err
	}
	if err := expectArgs(fs, rest, 0, 0, ""); err != nil {
		return err
	}

	home, err := c.homeDir()
	if err != nil {
		return err
	}
	cfg, err := home.LoadConfig()
	if err != nil {
		return err
	}
	if changed := applySettings(fs, s, &cfg.Node); changed {
		if err := cfg.Node.Validate(); err != nil {
			return &usageError{command: "start", err: err}
		}
		if err := home.SaveConfig(cfg); err != nil {
			return err
		}
	}

	var console io.Writer
	if *headless {
		console = c.stderr
	}
	logs, closeLogs, err := openLogs(home, console)
	if err != nil {
		return err
	}
	defer closeLogs()
	tokens, err := app.OpenTokens(home.TokensPath())
	if err != nil {
		return err
	}
	self, err := home.PeerID()
	if err != nil {
		return err
	}
	plan, err := planStart(home, cfg, self, c.version, tokens, logs)
	if err != nil {
		return err
	}
	plan.ipfs.Binary = c.shippedIPFS()
	if err := checkPorts(plan.ports); err != nil {
		return err
	}
	// `filenest stop` (POST /api/v1/node/stop) ends the node as Ctrl+C does.
	ctx, stopNode := context.WithCancel(ctx)
	defer stopNode()
	plan.http.Stop = stopNode

	if plan.ipfs.Binary == "" {
		fmt.Fprintf(c.stdout, "Starting FileNest on network %q (the first start downloads IPFS and may take a minute)...\n",
			cfg.Network.Name)
	} else {
		fmt.Fprintf(c.stdout, "Starting FileNest on network %q...\n", cfg.Network.Name)
	}
	n, err := startNode(ctx, c.deps, plan)
	if err != nil {
		return fmt.Errorf("%w\nDetails are in %s", err, home.LogPath())
	}
	info := app.NodeInfo{
		Network:       cfg.Network.Name,
		PeerID:        n.peer.PeerID(),
		P2PAddresses:  n.peer.Addrs(),
		IPFSAddresses: n.ipfs.Addresses(),
		RelayService:  plan.peer.P2P.RelayService,
		UIURL:         plan.uiURL,
		GRPCAddress:   n.peer.APIAddr().String(),
		PID:           os.Getpid(),
		Started:       time.Now().UTC().Truncate(time.Second),
	}
	if err := home.SaveNodeInfo(info); err != nil {
		// Only invites need it; the node itself runs fine.
		fmt.Fprintf(c.stderr, "warning: %v; `filenest network invite` will not know this node's addresses\n", err)
	}
	n.events.Info("node.start", "version", c.version, "network", cfg.Network.Name, "addrs", info.P2PAddresses,
		"public", cfg.Node.PublicIP, "relay_service", plan.peer.P2P.RelayService, "serve_lan", cfg.Node.ServeLAN)
	monitorCtx, stopMonitor := context.WithCancel(ctx)
	monitorDone := make(chan struct{})
	go func() {
		defer close(monitorDone)
		monitorStatus(monitorCtx, n.svc, n.events, statusInterval)
	}()
	c.printRunning(cfg, info, home)
	if !*headless && !*noBrowser {
		if err := c.openBrowser(plan.uiURL); err != nil {
			fmt.Fprintf(c.stdout, "Open %s in your browser.\n", plan.uiURL)
		}
	}

	var runErr error
	select {
	case <-ctx.Done():
	case err := <-n.peer.Failed():
		runErr = fmt.Errorf("gRPC API stopped: %w", err)
	case err := <-n.httpFailed:
		runErr = fmt.Errorf("web UI stopped: %w", err)
	}
	stopMonitor()
	<-monitorDone
	fmt.Fprintln(c.stdout, "Stopping FileNest...")
	err = errors.Join(runErr, n.stop())
	var errText string
	if err != nil {
		errText = err.Error()
	}
	n.events.Info("node.stop", "uptime_s", time.Since(info.Started).Seconds(), "err", errText)
	if err != nil {
		return err
	}
	fmt.Fprintln(c.stdout, "Stopped.")
	return nil
}

// monitorStatus emits a node.status event (docs/TRACING.md) at once and
// then whenever the node's status changed, checking every interval until
// ctx is done.
func monitorStatus(ctx context.Context, svc service.API, events *slog.Logger, interval time.Duration) {
	tick := time.NewTicker(interval)
	defer tick.Stop()
	var last []any
	for {
		st, err := svc.Status(ctx)
		// A check cut short by the stop would report the dependencies as
		// unavailable.
		if ctx.Err() != nil {
			return
		}
		if attrs := statusAttrs(st); err == nil && !reflect.DeepEqual(attrs, last) {
			events.Info("node.status", attrs...)
			last = attrs
		}
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
		}
	}
}

// statusAttrs are the attributes of a node.status event.
func statusAttrs(st service.Status) []any {
	connected := slices.Sorted(slices.Values(st.Peers))
	if connected == nil {
		connected = []string{}
	}
	return []any{"peers", st.ConnectedPeers, "connected", connected, "roots", st.RootVectors,
		"hosted_nodes", st.HostedNodes, "hosted_entries", st.HostedEntries, "library", st.LibraryFiles,
		"embedder", string(st.Embedder), "ipfs", string(st.IPFS)}
}

// shippedIPFS returns the ipfs executable shipped next to filenest (the
// release archives and the desktop app put it there, scripts/release.sh), or
// "" if there is none, in which case the node downloads it on its first
// start. A symbolic link to filenest (e.g. /usr/local/bin/filenest) is
// followed to the directory it was installed in.
func (c *cli) shippedIPFS() string {
	if c.executable == nil {
		return ""
	}
	exe, err := c.executable()
	if err != nil {
		return ""
	}
	if resolved, err := filepath.EvalSymlinks(exe); err == nil {
		exe = resolved
	}
	path := filepath.Join(filepath.Dir(exe), kubo.BinaryName(runtime.GOOS))
	if info, err := os.Stat(path); err != nil || !info.Mode().IsRegular() {
		return ""
	}
	return path
}

// applySettings copies the settings flags given on the command line from s
// into saved and reports whether any was given.
func applySettings(fs *flag.FlagSet, s app.Settings, saved *app.Settings) bool {
	copyFlag := map[string]func(){
		"public":        func() { saved.PublicIP = s.PublicIP },
		"relay-service": func() { saved.RelayService = s.RelayService },
		"serve-lan":     func() { saved.ServeLAN = s.ServeLAN },
		"p2p-port":      func() { saved.P2PPort = s.P2PPort },
		"ui-port":       func() { saved.UIPort = s.UIPort },
		"grpc-port":     func() { saved.GRPCPort = s.GRPCPort },
		"ipfs-port":     func() { saved.IPFSPort = s.IPFSPort },
		"ipfs-api-port": func() { saved.IPFSAPIPort = s.IPFSAPIPort },
	}
	changed := false
	fs.Visit(func(f *flag.Flag) {
		if apply, ok := copyFlag[f.Name]; ok {
			apply()
			changed = true
		}
	})
	return changed
}

// portUse is a TCP address a component will listen on and the flag that
// changes its port.
type portUse struct {
	addr string
	flag string
}

// startPlan is what `start` will run, derived from the configuration
// before anything starts.
type startPlan struct {
	ipfs kubo.Config
	peer daemon.Options
	// service lacks the fields only running nodes provide (Node, Peers,
	// Addresses, IPFSAPI).
	service service.Config
	// anchorServe makes this node keep copies of content for peers that
	// cannot be dialled directly (relay nodes); anchors are the peers this
	// node asks to do so (a laptop's relays). See internal/anchor.
	anchorServe bool
	anchors     []network.PeerID
	// events is the event log; startNode adds the peer ID to its records.
	events   *slog.Logger
	http     httpapi.Options
	httpAddr string
	uiURL    string
	ports    []portUse
}

// planStart derives the composition from the configuration. selfID is this
// node's peer ID ("" before its first start); it is dropped from the
// bundle's bootstrap and relay lists, since a node cannot dial itself.
//
// Without a public IP (a laptop) the node listens on all interfaces, uses
// the bundle's relays in case it cannot be dialled directly, and discovers
// peers on the local network with mDNS. With a public IP (a server) it
// listens on that address only, uses no relays and may serve as one.
func planStart(home app.Home, cfg app.Config, selfID, version string, tokens httpapi.TokenChecker,
	logs nodeLogs) (startPlan, error) {
	logger := logs.log
	overlayCfg, err := config.Parse(cfg.Network.Genesis,
		config.Local{Logger: logger, Trace: logs.events, StatePath: home.StatePath()})
	if err != nil {
		return startPlan{}, err
	}
	s, b := cfg.Node, cfg.Network
	ip, proto := listenIP(s), "ip4"
	if net.ParseIP(ip).To4() == nil {
		proto = "ip6"
	}
	p2pCfg := p2p.Config{
		ListenAddrs:  []string{fmt.Sprintf("/%s/%s/tcp/%d", proto, ip, s.P2PPort)},
		Bootstrap:    app.WithoutPeer(b.Bootstrap, selfID),
		IdentityPath: home.IdentityPath(),
		Logger:       logger,
	}
	if s.PublicIP == "" {
		p2pCfg.Relays = app.WithoutPeer(b.Relays, selfID)
		p2pCfg.MDNSService = mdnsService(b.IPFS.SwarmKey)
	} else {
		p2pCfg.RelayService = s.RelayService
	}
	return startPlan{
		ipfs: kubo.Config{
			Home:        home.Dir,
			SwarmKey:    b.IPFS.SwarmKey,
			Bootstrap:   b.IPFS.Bootstrap,
			SwarmListen: fmt.Sprintf("/%s/%s/tcp/%d", proto, ip, s.IPFSPort),
			APIPort:     s.IPFSAPIPort,
			Logger:      logger,
		},
		peer: daemon.Options{Overlay: overlayCfg, P2P: p2pCfg, APIAddr: grpcAddr(s)},
		service: service.Config{
			Embedder:         b.Embedder,
			LibraryPath:      home.LibraryPath(),
			NetworkName:      b.Name,
			DefaultThreshold: b.DefaultThreshold,
			Version:          version,
			Logger:           logger,
		},
		anchorServe: s.PublicIP != "" && s.RelayService,
		anchors:     anchorsOf(p2pCfg.Relays),
		events:      logs.events,
		http:        httpapi.Options{Tokens: tokens, Version: version, Logger: logger},
		httpAddr:    httpAddr(s),
		uiURL:       localURL(s.UIPort),
		ports:       nodePorts(s),
	}, nil
}

// nodePorts are the TCP addresses a node with settings s listens on, with
// the flags that change them: start checks that they are free, stop waits
// until they are again.
func nodePorts(s app.Settings) []portUse {
	ip := listenIP(s)
	return []portUse{
		{net.JoinHostPort(ip, strconv.Itoa(s.P2PPort)), "--p2p-port"},
		{net.JoinHostPort(ip, strconv.Itoa(s.IPFSPort)), "--ipfs-port"},
		{net.JoinHostPort("127.0.0.1", strconv.Itoa(s.IPFSAPIPort)), "--ipfs-api-port"},
		{grpcAddr(s), "--grpc-port"},
		{httpAddr(s), "--ui-port"},
	}
}

// listenIP is the IP of the peer-to-peer and IPFS swarm ports: the public
// IP of a server, all interfaces on a laptop.
func listenIP(s app.Settings) string {
	if s.PublicIP != "" {
		return s.PublicIP
	}
	return "0.0.0.0"
}

// grpcAddr is the gRPC API's address, on this machine only.
func grpcAddr(s app.Settings) string {
	return net.JoinHostPort("127.0.0.1", strconv.Itoa(s.GRPCPort))
}

// httpAddr is the web UI and HTTP API's address: this machine only, or all
// interfaces with --serve-lan.
func httpAddr(s app.Settings) string {
	host := "127.0.0.1"
	if s.ServeLAN {
		host = ""
	}
	return net.JoinHostPort(host, strconv.Itoa(s.UIPort))
}

// anchorsOf returns the peer IDs of relay multiaddrs (ending in
// /p2p/<id>), each once.
func anchorsOf(relays []string) []network.PeerID {
	var out []network.PeerID
	for _, r := range relays {
		if i := strings.LastIndex(r, "/p2p/"); i >= 0 {
			if id := network.PeerID(r[i+len("/p2p/"):]); !slices.Contains(out, id) {
				out = append(out, id)
			}
		}
	}
	return out
}

// mdnsService is the mDNS service name of a network. It is derived from the
// swarm key rather than the network's name, so two networks on one LAN that
// share a name never mix. The digest reveals nothing about the key.
func mdnsService(swarmKey string) string {
	sum := sha256.Sum256([]byte("filenest-mdns:" + swarmKey))
	return "filenest-" + hex.EncodeToString(sum[:8])
}

// checkPorts reports the ports already taken, before anything starts, so
// that a conflict is named with the flag that resolves it rather than
// surfacing as a component's start-up error.
func checkPorts(uses []portUse) error {
	var errs []error
	for _, u := range uses {
		lis, err := net.Listen("tcp", u.addr)
		if err != nil {
			_, port, _ := net.SplitHostPort(u.addr)
			errs = append(errs, fmt.Errorf("port %s is in use (by another program, or FileNest is already "+
				"running): choose another with %s", port, u.flag))
			continue
		}
		lis.Close()
	}
	return errors.Join(errs...)
}

// runningNode is everything `start` runs.
type runningNode struct {
	ipfs       ipfsNode
	peer       peerNode
	svc        appService
	events     *slog.Logger // the event log, with this peer's ID on every record
	httpFailed chan error
	// stops are the components' stop functions in start order.
	stops []namedStop
}

type namedStop struct {
	what string
	stop func() error
}

// startNode starts IPFS, the peer, the service and the HTTP server, in
// that order. If one fails, the ones already started are stopped.
func startNode(ctx context.Context, deps dependencies, plan startPlan) (_ *runningNode, err error) {
	n := &runningNode{httpFailed: make(chan error, 1)}
	defer func() {
		if err != nil {
			err = errors.Join(err, n.stop())
		}
	}()

	if n.ipfs, err = deps.startIPFS(ctx, plan.ipfs); err != nil {
		return nil, fmt.Errorf("start IPFS: %w", err)
	}
	n.push("IPFS", n.ipfs.Stop)

	if n.peer, err = deps.startPeer(ctx, plan.peer); err != nil {
		return nil, fmt.Errorf("join the network: %w", err)
	}
	n.push("peer-to-peer node", n.peer.Close)

	if plan.anchorServe {
		a := anchor.Serve(n.peer.Network(), n.ipfs.Pin, plan.service.Logger)
		n.push("anchor", a.Close)
	}

	n.events = plan.events.With("peer", n.peer.PeerID())
	sc := plan.service
	sc.Node, sc.Peers, sc.Addresses, sc.IPFSAPI = n.peer.Node(), n.peer.Peers, n.peer.Addrs, n.ipfs.APIURL()
	sc.Events = n.events
	if len(plan.anchors) > 0 {
		net, log := n.peer.Network(), plan.service.Logger
		sc.Anchor = func(ctx context.Context, cid string) {
			ctx, cancel := context.WithTimeout(ctx, anchorRequestTimeout)
			defer cancel()
			if anchor.Request(ctx, net, plan.anchors, cid, log) == 0 {
				log.Warn("no relay node agreed to keep a copy; peers that cannot reach this one directly may not open the file",
					"cid", cid)
			}
		}
	}
	if n.svc, err = deps.newService(ctx, sc); err != nil {
		return nil, fmt.Errorf("start the service: %w", err)
	}
	n.push("service", n.svc.Close)

	lis, err := net.Listen("tcp", plan.httpAddr)
	if err != nil {
		return nil, fmt.Errorf("web UI: %w", err)
	}
	httpOpts := plan.http
	httpOpts.Events = n.events
	srv := &http.Server{
		Handler:           httpapi.New(n.svc, httpOpts),
		ReadHeaderTimeout: httpReadHeaderTimeout,
		ReadTimeout:       httpBodyTimeout,
		WriteTimeout:      httpBodyTimeout,
		IdleTimeout:       httpIdleTimeout,
		MaxHeaderBytes:    httpMaxHeaderBytes,
		ErrorLog:          slog.NewLogLogger(plan.service.Logger.Handler(), slog.LevelWarn),
	}
	go func() {
		if err := srv.Serve(lis); !errors.Is(err, http.ErrServerClosed) {
			n.httpFailed <- err
		}
	}()
	n.push("web UI", func() error { return shutdownHTTP(srv) })
	return n, nil
}

func (n *runningNode) push(what string, stop func() error) {
	n.stops = append(n.stops, namedStop{what, stop})
}

// stop stops the components in reverse start order, each even if an
// earlier one failed to stop.
func (n *runningNode) stop() error {
	var errs []error
	for _, s := range slices.Backward(n.stops) {
		if err := s.stop(); err != nil {
			errs = append(errs, fmt.Errorf("stop %s: %w", s.what, err))
		}
	}
	n.stops = nil
	return errors.Join(errs...)
}

// shutdownHTTP lets open requests finish for httpShutdownGrace, then
// closes the remaining connections.
func shutdownHTTP(srv *http.Server) error {
	ctx, cancel := context.WithTimeout(context.Background(), httpShutdownGrace)
	defer cancel()
	err := srv.Shutdown(ctx)
	if errors.Is(err, context.DeadlineExceeded) {
		return srv.Close()
	}
	return err
}

// nodeLogs are a node's two logs: log for people (logs/filenest.log, and
// the terminal with --headless) and events, the event log
// (logs/trace.jsonl, docs/TRACING.md), whose records carry the operation
// ID of the context they are logged with.
type nodeLogs struct {
	log, events *slog.Logger
}

// openLogs opens the node's logs in the home directory; with console set,
// the log for people is also written there.
func openLogs(home app.Home, console io.Writer) (nodeLogs, func() error, error) {
	if err := home.Init(); err != nil {
		return nodeLogs{}, nil, err
	}
	text, err := app.OpenLogFile(home.LogPath(), app.LogLimit)
	if err != nil {
		return nodeLogs{}, nil, err
	}
	trace, err := app.OpenLogFile(home.TracePath(), app.LogLimit)
	if err != nil {
		text.Close()
		return nodeLogs{}, nil, err
	}
	var h slog.Handler = slog.NewTextHandler(text, nil)
	if console != nil {
		h = slog.NewMultiHandler(h, slog.NewTextHandler(console, nil))
	}
	logs := nodeLogs{
		log:    slog.New(h),
		events: slog.New(oplog.Handler(slog.NewJSONHandler(trace, nil))),
	}
	return logs, func() error { return errors.Join(trace.Close(), text.Close()) }, nil
}

// printRunning tells the person where the node is and what to do next.
func (c *cli) printRunning(cfg app.Config, info app.NodeInfo, home app.Home) {
	w := c.stdout
	fmt.Fprintf(w, "\nFileNest is running on network %q.\n\n", cfg.Network.Name)
	fmt.Fprintf(w, "  Web UI     %s\n", info.UIURL)
	if cfg.Node.ServeLAN {
		for _, host := range lanHosts(cfg.Node.PublicIP, info.P2PAddresses) {
			fmt.Fprintf(w, "             http://%s  (other machines; they need an access token)\n",
				net.JoinHostPort(host, strconv.Itoa(cfg.Node.UIPort)))
		}
	}
	fmt.Fprintf(w, "  Peer ID    %s\n", info.PeerID)
	fmt.Fprintln(w, "  Addresses")
	for _, a := range info.P2PAddresses {
		fmt.Fprintf(w, "    %s\n", a)
	}
	fmt.Fprintf(w, "  Logs       %s\n\n", home.LogPath())
	fmt.Fprintln(w, "Next steps (in another terminal):")
	fmt.Fprintln(w, "  filenest add <files or folders>          add files (or drop them on the web UI)")
	fmt.Fprintln(w, `  filenest search "<text>"                 search the network`)
	fmt.Fprintf(w, "  filenest network invite --out %-10s invite others to join through this node\n",
		cfg.Network.Name+"-invite.fnet")
	if cfg.Node.ServeLAN {
		fmt.Fprintln(w, "  filenest token create --name NAME        let someone use this node from their machine")
	}
	fmt.Fprintln(w, "\nPress Ctrl+C to stop.")
}

// lanHosts are the hosts other machines may use to reach the web UI: the
// public IP if set, else the node's reachable IPv4 addresses.
func lanHosts(publicIP string, p2pAddrs []string) []string {
	if publicIP != "" {
		return []string{publicIP}
	}
	var hosts []string
	for _, s := range p2pAddrs {
		m, err := ma.NewMultiaddr(s)
		if err != nil || manet.IsIPLoopback(m) {
			continue
		}
		if ip, err := m.ValueForProtocol(ma.P_IP4); err == nil && !slices.Contains(hosts, ip) {
			if _, err := m.ValueForProtocol(ma.P_CIRCUIT); err != nil { // not relayed
				hosts = append(hosts, ip)
			}
		}
	}
	return hosts
}
