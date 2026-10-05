// Command filenestd runs a FileNest peer: it joins the peer-to-peer network
// over libp2p, runs the overlay engine with the parameters of the network's
// genesis file, and serves the local gRPC API (node.v1) used by the Python
// SDK and CLI. The experiment harness runs it; the peer itself is composed
// by internal/daemon, which `filenest start` shares.
//
// On start it prints one "p2p address: <multiaddr>" line per address other
// peers can bootstrap from, then "api address: <host:port>" once the API
// accepts calls. SIGINT or SIGTERM shuts it down gracefully; a second signal
// terminates it immediately.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/signal"
	"syscall"

	"github.com/lakshyajain-0291/FileNest/node/internal/config"
	"github.com/lakshyajain-0291/FileNest/node/internal/daemon"
	"github.com/lakshyajain-0291/FileNest/node/internal/network/p2p"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	// Once shutdown has begun, restore the default signal handling so that a
	// second signal ends a shutdown that hangs.
	context.AfterFunc(ctx, stop)
	err := run(ctx, os.Args[1:], os.Stdout)
	stop()
	if err != nil {
		fmt.Fprintln(os.Stderr, "filenestd:", err)
		os.Exit(1)
	}
}

// run parses args, starts the peer (internal/daemon) and serves the API
// until ctx is done, then shuts down the API server, the overlay node and
// the p2p host, in that order. Status lines, usage and logs go to stdout,
// which must be safe for concurrent writes: components log from their own
// goroutines.
func run(ctx context.Context, args []string, stdout io.Writer) (err error) {
	opts, err := parseFlags(args, stdout)
	if errors.Is(err, flag.ErrHelp) {
		return nil
	}
	if err != nil {
		return err
	}
	logger := slog.New(slog.NewTextHandler(stdout, &slog.HandlerOptions{Level: opts.logLevel}))
	var trace *slog.Logger
	if opts.trace != "" {
		f, openErr := os.OpenFile(opts.trace, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
		if openErr != nil {
			return fmt.Errorf("trace: %w", openErr)
		}
		defer closeInto(&err, "trace file", f.Close)
		trace = slog.New(slog.NewJSONHandler(f, nil))
	}

	cfg, err := config.Load(opts.genesis, config.Local{
		AckTimeout:          opts.ackTimeout,
		ReadWeights:         opts.readWeights,
		Shrink:              opts.shrink,
		RootPublishInterval: opts.rootPublishInterval,
		Logger:              logger,
		Trace:               trace,
	})
	if err != nil {
		return err
	}
	d, err := daemon.Start(ctx, daemon.Options{
		Overlay: cfg,
		P2P: p2p.Config{
			ListenAddrs:  opts.listen,
			Bootstrap:    opts.bootstrap,
			IdentityPath: opts.identity,
			RelayService: opts.relayService,
			Relays:       opts.relays,
			Logger:       logger,
		},
		APIAddr:       opts.api,
		SearchTimeout: opts.searchTimeout,
	})
	if err != nil {
		return err
	}
	// Close names the component that failed to close in its error.
	defer func() { err = errors.Join(err, d.Close()) }()

	for _, addr := range d.Addrs() {
		fmt.Fprintf(stdout, "p2p address: %s\n", addr)
	}
	fmt.Fprintf(stdout, "api address: %s\n", d.APIAddr())

	select {
	case <-ctx.Done():
		logger.Info("shutting down")
		return nil
	case serveErr := <-d.Failed():
		return fmt.Errorf("api: serve: %w", serveErr)
	}
}

// closeInto calls closeFn and joins its error, if any, into *err. It is
// deferred so that resources close in reverse order of creation.
func closeInto(err *error, what string, closeFn func() error) {
	if closeErr := closeFn(); closeErr != nil {
		*err = errors.Join(*err, fmt.Errorf("close %s: %w", what, closeErr))
	}
}
