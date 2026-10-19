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

// Process is a running managed Kubo daemon.
type Process struct {
	cmd     *exec.Cmd
	apiURL  string
	logPath string
	client  *http.Client
	log     *slog.Logger
	release func() // ends bindToParent's hold on the daemon

	done     chan struct{} // closed once the daemon has exited
	waitErr  error         // the daemon's exit status; read after done
	ready    atomic.Bool   // set once Start succeeds
	stopping atomic.Bool   // set by Stop: the exit is expected

	stopOnce sync.Once
	stopErr  error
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
	logFile, err := os.Create(logPath)
	if err != nil {
		return nil, err
	}
	// --migrate upgrades a repository created by an older Kubo when Version
	// changes, instead of failing on a question nobody can answer.
	cmd := exec.Command(binary, "daemon", "--migrate")
	cmd.Env = environ(repo)
	cmd.Stdout = logFile
	cmd.Stderr = logFile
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

	p := &Process{
		cmd:     cmd,
		apiURL:  "http://127.0.0.1:" + strconv.Itoa(cfg.APIPort),
		logPath: logPath,
		client:  &http.Client{Timeout: requestTimeout},
		log:     log,
		release: release,
		done:    make(chan struct{}),
	}
	go p.wait()
	if err := p.awaitReady(ctx); err != nil {
		_ = cmd.Process.Kill()
		<-p.done
		return nil, fmt.Errorf("kubo: daemon did not start: %w; end of %s:\n%s", err, logPath, p.logTail())
	}
	p.ready.Store(true)
	log.Info("kubo: daemon running", "api", p.apiURL, "log", logPath)
	return p, nil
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

// wait records the daemon's exit and reports an unexpected one.
func (p *Process) wait() {
	p.waitErr = p.cmd.Wait()
	p.release()
	close(p.done)
	if p.ready.Load() && !p.stopping.Load() {
		p.log.Error("kubo: daemon exited unexpectedly", "err", p.waitErr, "log", p.logPath, "tail", p.logTail())
	}
}

// awaitReady polls the RPC API until it answers, the daemon exits, ctx ends
// or startTimeout passes.
func (p *Process) awaitReady(ctx context.Context) error {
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
		case <-p.done:
			return fmt.Errorf("ipfs daemon exited: %v", p.waitErr)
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

// Stop shuts the daemon down gracefully, killing it after a timeout.
//
// Stop is idempotent. It reports an error if the daemon had already exited
// on its own with an error, or had to be killed.
func (p *Process) Stop() error {
	p.stopOnce.Do(func() { p.stopErr = p.stop() })
	return p.stopErr
}

func (p *Process) stop() error {
	p.stopping.Store(true)
	select {
	case <-p.done:
		if p.waitErr != nil {
			return fmt.Errorf("kubo: daemon had exited: %w", p.waitErr)
		}
		return nil
	default:
	}
	ctx, cancel := context.WithTimeout(context.Background(), requestTimeout)
	err := p.call(ctx, "shutdown", nil)
	cancel()
	if err != nil {
		// The daemon may already be going down, e.g. after the console's
		// Ctrl+C reached it too; wait for it as usual.
		p.log.Debug("kubo: shutdown request failed", "err", err)
	}
	select {
	case <-p.done:
		return nil
	case <-time.After(stopTimeout):
	}
	p.log.Warn("kubo: daemon did not shut down; killing it", "after", stopTimeout)
	if err := p.cmd.Process.Kill(); err != nil && !errors.Is(err, os.ErrProcessDone) {
		return fmt.Errorf("kubo: kill daemon: %w", err)
	}
	<-p.done
	return fmt.Errorf("kubo: daemon did not shut down within %v and was killed", stopTimeout)
}
