// Package kubo runs a private IPFS node (Kubo) for a FileNest node: the
// content-addressed storage layer of the paper (Section 4.1), managed so that
// users install nothing besides filenest.
//
// Start runs Config.Binary when set (FileNest's release archives and
// desktop app ship ipfs next to filenest). Otherwise the first Start
// downloads the official Kubo release for the running platform from
// GitHub, verifies its published SHA-512 checksum and keeps it in
// Config.Home/bin. The repository lives in Config.Home/ipfs and is
// configured for a private network: the network bundle's swarm key, only the
// given bootstrap peers, no public bootstrap, mDNS, delegated routing,
// AutoConf, QUIC or relays, and the RPC API on loopback only, so content is
// never announced outside the FileNest network. The daemon's output goes to
// Config.Home/logs/ipfs.log.
package kubo

import (
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	ma "github.com/multiformats/go-multiaddr"
	manet "github.com/multiformats/go-multiaddr/net"
)

// Version is the Kubo release FileNest downloads and runs.
const Version = "v0.43.1"

const (
	// startTimeout bounds how long Start waits for the RPC API to answer.
	startTimeout = 2 * time.Minute
	// readyPoll is how often Start probes the RPC API, and probeTimeout
	// bounds one probe.
	readyPoll    = 100 * time.Millisecond
	probeTimeout = 2 * time.Second
	// requestTimeout bounds one RPC call made by this package.
	requestTimeout = 10 * time.Second
	// stopTimeout is how long Stop waits after asking the daemon to shut
	// down before killing it.
	stopTimeout = 30 * time.Second
	// restartDelay is how long a daemon that exited on its own waits before
	// it is started again; it doubles while restarts keep failing or the
	// daemon keeps exiting soon after, up to restartMaxDelay.
	restartDelay    = time.Second
	restartMaxDelay = time.Minute
	// logTailSize is how much of the end of the daemon's log goes into
	// errors.
	logTailSize = 2 << 10
)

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

// validate checks what Kubo would otherwise reject with a less clear error.
func (cfg Config) validate() error {
	if cfg.Home == "" {
		return errors.New("kubo: Home is required")
	}
	if k, err := hex.DecodeString(cfg.SwarmKey); err != nil || len(k) != 32 {
		return errors.New("kubo: SwarmKey must be 64 hexadecimal characters")
	}
	if _, err := ma.NewMultiaddr(cfg.SwarmListen); err != nil {
		return fmt.Errorf("kubo: SwarmListen %q: %w", cfg.SwarmListen, err)
	}
	if cfg.APIPort <= 0 || cfg.APIPort > 65535 {
		return fmt.Errorf("kubo: APIPort %d out of range", cfg.APIPort)
	}
	return nil
}

// Process is a running managed Kubo daemon. If the daemon exits on its own
// (it crashed, or something killed it), it is started again, so IPFS comes
// back without FileNest being restarted.
type Process struct {
	apiURL  string
	logPath string
	client  *http.Client
	log     *slog.Logger
	// launch starts one daemon, replacing the log if truncate, appending
	// to it otherwise.
	launch func(truncate bool) (*daemon, error)

	mu      sync.Mutex
	current *daemon // the daemon started last

	ctx      context.Context // ends when Stop is called
	cancel   context.CancelFunc
	stopping atomic.Bool   // set by Stop: the daemon's exit is expected
	done     chan struct{} // closed once supervision ended and no daemon runs
	stopOnce sync.Once
	stopErr  error // set by supervise before done is closed
}

// daemon is one run of `ipfs daemon`.
type daemon struct {
	cmd     *exec.Cmd
	started time.Time
	exited  chan struct{} // closed once it has exited
	err     error         // its exit status; read after exited
}

// Start makes sure the binary and the private repository exist, applies cfg
// to the repository's configuration, starts the daemon and returns once its
// RPC API answers.
func Start(ctx context.Context, cfg Config) (*Process, error) {
	log := cfg.Logger
	if log == nil {
		log = slog.Default()
	}
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	binary, err := ensureBinary(ctx, cfg, log)
	if err != nil {
		return nil, err
	}
	repo := filepath.Join(cfg.Home, "ipfs")
	if err := prepareRepo(ctx, binary, repo, cfg); err != nil {
		return nil, err
	}

	logDir := filepath.Join(cfg.Home, "logs")
	if err := os.MkdirAll(logDir, 0o755); err != nil {
		return nil, err
	}
	logPath := filepath.Join(logDir, "ipfs.log")
	runCtx, cancel := context.WithCancel(context.Background())
	p := &Process{
		apiURL:  "http://127.0.0.1:" + strconv.Itoa(cfg.APIPort),
		logPath: logPath,
		client:  &http.Client{Timeout: requestTimeout},
		log:     log,
		launch: func(truncate bool) (*daemon, error) {
			return startDaemon(binary, repo, logPath, truncate)
		},
		ctx:    runCtx,
		cancel: cancel,
		done:   make(chan struct{}),
	}
	d, err := p.launch(true)
	if err != nil {
		cancel()
		return nil, err
	}
	if err := p.awaitReady(ctx, d); err != nil {
		cancel()
		_ = d.cmd.Process.Kill()
		<-d.exited
		return nil, fmt.Errorf("kubo: daemon did not start: %w; end of %s:\n%s", err, logPath, p.logTail())
	}
	p.current = d
	log.Info("kubo: daemon running", "api", p.apiURL, "log", logPath)
	go p.supervise(d)
	return p, nil
}

// startDaemon starts `ipfs daemon` on repo, bound to this process
// (bindToParent) and without a console window of its own (hideConsole). Its
// output goes to logPath, replaced if truncate and appended to otherwise.
func startDaemon(binary, repo, logPath string, truncate bool) (*daemon, error) {
	flags := os.O_CREATE | os.O_WRONLY | os.O_APPEND
	if truncate {
		flags = os.O_CREATE | os.O_WRONLY | os.O_TRUNC
	}
	logFile, err := os.OpenFile(logPath, flags, 0o644)
	if err != nil {
		return nil, err
	}
	// --migrate upgrades a repository created by an older Kubo when Version
	// changes, instead of failing on a question nobody can answer.
	cmd := exec.Command(binary, "daemon", "--migrate")
	cmd.Env = environ(repo)
	cmd.Stdout = logFile
	cmd.Stderr = logFile
	hideConsole(cmd)
	err = cmd.Start()
	// The child has its own handle on the log file now.
	_ = logFile.Close()
	if err != nil {
		return nil, fmt.Errorf("kubo: start daemon: %w", err)
	}
	release, err := bindToParent(cmd.Process)
	if err != nil {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return nil, fmt.Errorf("kubo: %w", err)
	}
	d := &daemon{cmd: cmd, started: time.Now(), exited: make(chan struct{})}
	go func() {
		d.err = cmd.Wait()
		release()
		close(d.exited)
	}()
	return d, nil
}

// supervise watches the running daemon d until Stop. When a daemon exits
// on its own it is started again after restartDelay, doubled while
// attempts fail or the daemon keeps exiting within restartMaxDelay of its
// start. On Stop it shuts the daemon down.
func (p *Process) supervise(d *daemon) {
	defer close(p.done)
	delay := restartDelay
	for {
		select {
		case <-p.ctx.Done():
			p.stopErr = p.shutdown(d)
			return
		case <-d.exited:
		}
		if time.Since(d.started) >= restartMaxDelay {
			delay = restartDelay
		}
		p.log.Error("kubo: daemon exited unexpectedly; starting it again",
			"err", d.err, "in", delay, "log", p.logPath, "tail", p.logTail())
		var next *daemon
		for next == nil {
			select {
			case <-p.ctx.Done():
				return // no daemon runs
			case <-time.After(delay):
			}
			delay = min(2*delay, restartMaxDelay)
			var err error
			if next, err = p.restart(); err != nil {
				p.log.Warn("kubo: daemon did not start again", "err", err, "retry_in", delay)
			}
		}
		d = next
		p.mu.Lock()
		p.current = d
		p.mu.Unlock()
		p.log.Info("kubo: daemon running again", "api", p.apiURL)
	}
}

// restart starts a daemon and waits until its RPC API answers; Stop ends
// the wait, and the daemon is killed if it does not get ready.
func (p *Process) restart() (*daemon, error) {
	d, err := p.launch(false)
	if err != nil {
		return nil, err
	}
	if err := p.awaitReady(p.ctx, d); err != nil {
		_ = d.cmd.Process.Kill()
		<-d.exited
		return nil, err
	}
	return d, nil
}

// ensureBinary returns the ipfs executable to run: cfg.Binary, or
// Home/bin/ipfs(.exe), downloaded first if it does not exist.
func ensureBinary(ctx context.Context, cfg Config, log *slog.Logger) (string, error) {
	if cfg.Binary != "" {
		if _, err := os.Stat(cfg.Binary); err != nil {
			return "", fmt.Errorf("kubo: Binary: %w", err)
		}
		return cfg.Binary, nil
	}
	path := filepath.Join(cfg.Home, "bin", BinaryName(runtime.GOOS))
	if _, err := os.Stat(path); err == nil {
		return path, nil
	} else if !errors.Is(err, os.ErrNotExist) {
		return "", fmt.Errorf("kubo: %w", err)
	}
	log.Info("kubo: downloading IPFS (Kubo), once", "version", Version, "to", path)
	if err := Install(ctx, path, runtime.GOOS, runtime.GOARCH); err != nil {
		return "", fmt.Errorf("kubo: no ipfs executable at %s, and downloading Kubo %s failed: %w "+
			"(without internet access, place the ipfs executable of Kubo %s for %s/%s at that path)",
			path, Version, err, Version, runtime.GOOS, runtime.GOARCH)
	}
	return path, nil
}

// awaitReady polls the RPC API until it answers, the daemon d exits, ctx
// ends or startTimeout passes.
func (p *Process) awaitReady(ctx context.Context, d *daemon) error {
	ctx, cancel := context.WithTimeout(ctx, startTimeout)
	defer cancel()
	tick := time.NewTicker(readyPoll)
	defer tick.Stop()
	for {
		probe, cancelProbe := context.WithTimeout(ctx, probeTimeout)
		err := p.call(probe, "id", nil)
		cancelProbe()
		if err == nil {
			return nil
		}
		select {
		case <-d.exited:
			return fmt.Errorf("ipfs daemon exited: %v", d.err)
		case <-ctx.Done():
			return fmt.Errorf("RPC API at %s not answering: %w", p.apiURL, ctx.Err())
		case <-tick.C:
		}
	}
}

// call POSTs to the RPC command /api/v0/<command> and decodes the JSON
// answer into out unless out is nil; each call is bounded by requestTimeout.
func (p *Process) call(ctx context.Context, command string, out any) error {
	return p.do(ctx, p.client, command, out)
}

// Pin keeps cid in the repository, fetching its blocks from connected peers
// first. It is bounded only by ctx, since fetching a large file takes long.
// Anchor nodes (internal/anchor) use it to keep copies of content added by
// peers that cannot be dialled directly.
func (p *Process) Pin(ctx context.Context, cid string) error {
	return p.do(ctx, http.DefaultClient, "pin/add?arg="+url.QueryEscape(cid), nil)
}

func (p *Process) do(ctx context.Context, client *http.Client, command string, out any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, p.apiURL+"/api/v0/"+command, nil)
	if err != nil {
		return err
	}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<10))
		return fmt.Errorf("%s: %s: %s", command, resp.Status, bytes.TrimSpace(body))
	}
	if out == nil {
		return nil
	}
	return json.NewDecoder(resp.Body).Decode(out)
}

// logTail returns the end of the daemon's log.
func (p *Process) logTail() string {
	f, err := os.Open(p.logPath)
	if err != nil {
		return ""
	}
	defer func() { _ = f.Close() }()
	if info, err := f.Stat(); err == nil && info.Size() > logTailSize {
		_, _ = f.Seek(-logTailSize, io.SeekEnd)
	}
	b, _ := io.ReadAll(f)
	return string(bytes.TrimSpace(b))
}

// APIURL is the RPC base URL, e.g. http://127.0.0.1:5001.
func (p *Process) APIURL() string { return p.apiURL }

// Addresses are the daemon's full swarm multiaddrs (with /p2p/<id>), for
// other nodes' Config.Bootstrap (network invites).
//
// Loopback addresses are left out unless the daemon has no other, and
// IPv6 link-local ones always are, since other machines cannot dial them.
// Addresses returns nil if the daemon does not answer.
func (p *Process) Addresses() []string {
	ctx, cancel := context.WithTimeout(context.Background(), requestTimeout)
	defer cancel()
	var id struct{ Addresses []string }
	if err := p.call(ctx, "id", &id); err != nil {
		p.log.Warn("kubo: cannot read the daemon's addresses", "err", err)
		return nil
	}
	return dialable(id.Addresses)
}

// dialable selects the full multiaddrs (with /p2p/) other machines can
// dial; loopback ones only if there are no others.
func dialable(addrs []string) []string {
	var remote, loopback []string
	for _, s := range addrs {
		a, err := ma.NewMultiaddr(s)
		if err != nil {
			continue
		}
		if _, err := a.ValueForProtocol(ma.P_P2P); err != nil {
			continue
		}
		switch {
		case manet.IsIP6LinkLocal(a):
		case manet.IsIPLoopback(a):
			loopback = append(loopback, s)
		default:
			remote = append(remote, s)
		}
	}
	if len(remote) == 0 {
		return loopback
	}
	return remote
}

// Stop shuts the daemon down gracefully, killing it after a timeout, and
// ends its supervision.
//
// Stop is idempotent. It reports an error if the daemon had to be killed.
func (p *Process) Stop() error {
	p.stopOnce.Do(func() {
		p.stopping.Store(true)
		p.cancel()
	})
	<-p.done
	return p.stopErr
}

// shutdown asks the running daemon d to shut down and waits for it to exit,
// killing it after stopTimeout.
func (p *Process) shutdown(d *daemon) error {
	select {
	case <-d.exited:
		return nil
	default:
	}
	ctx, cancel := context.WithTimeout(context.Background(), requestTimeout)
	err := p.call(ctx, "shutdown", nil)
	cancel()
	if err != nil {
		// The daemon may already be going down; wait for it as usual.
		p.log.Debug("kubo: shutdown request failed", "err", err)
	}
	select {
	case <-d.exited:
		return nil
	case <-time.After(stopTimeout):
	}
	p.log.Warn("kubo: daemon did not shut down; killing it", "after", stopTimeout)
	if err := d.cmd.Process.Kill(); err != nil && !errors.Is(err, os.ErrProcessDone) {
		return fmt.Errorf("kubo: kill daemon: %w", err)
	}
	<-d.exited
	return fmt.Errorf("kubo: daemon did not shut down within %v and was killed", stopTimeout)
}
