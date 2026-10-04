// Command filenestd runs a FileNest peer: it joins the peer-to-peer network
// over libp2p, runs the overlay engine with the parameters of the network's
// genesis file, and serves the local gRPC API (node.v1) used by the filenest
// CLI. It is the composition root, the only place that chooses the network
// implementation.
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
	"net"
	"os"
	"os/signal"
	"syscall"
	"time"

	"google.golang.org/grpc"

	nodev1 "github.com/lakshyajain-0291/FileNest/node/gen/filenest/api/node/v1"
	"github.com/lakshyajain-0291/FileNest/node/internal/api"
	"github.com/lakshyajain-0291/FileNest/node/internal/config"
	"github.com/lakshyajain-0291/FileNest/node/internal/network/p2p"
	"github.com/lakshyajain-0291/FileNest/node/internal/overlay"
)

// shutdownGrace bounds how long shutdown waits for in-flight API calls before
// cancelling them; an Index call without a deadline could otherwise delay
// shutdown indefinitely.
const shutdownGrace = 5 * time.Second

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

// run parses args, starts the peer and serves the API until ctx is done,
// then shuts down the API server, the overlay node and the p2p host, in that
// order. Status lines, usage and logs go to stdout, which must be safe for
// concurrent writes: components log from their own goroutines.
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
	// The API address is bound before joining the network so that a port
	// conflict fails start-up without touching the network.
	lis, err := net.Listen("tcp", opts.api)
	if err != nil {
		return fmt.Errorf("api: %w", err)
	}
	defer lis.Close() // already closed by the server if it served

	host, err := p2p.New(ctx, p2p.Config{
		ListenAddrs:  opts.listen,
		Bootstrap:    opts.bootstrap,
		IdentityPath: opts.identity,
		RelayService: opts.relayService,
		Relays:       opts.relays,
		Logger:       logger,
	})
	if err != nil {
		return fmt.Errorf("start p2p host: %w", err)
	}
	defer closeInto(&err, "p2p host", host.Close)

	node, err := overlay.New(host, cfg)
	if err != nil {
		return fmt.Errorf("create overlay node: %w", err)
	}
	if err = node.Start(ctx); err != nil {
		return fmt.Errorf("start overlay node: %w", err)
	}
	defer closeInto(&err, "overlay node", node.Close)

	srv := grpc.NewServer()
	nodev1.RegisterNodeServiceServer(srv, api.NewServer(node, api.Options{SearchTimeout: opts.searchTimeout}))
	served := make(chan error, 1)
	go func() { served <- srv.Serve(lis) }()

	for _, addr := range host.Addrs() {
		fmt.Fprintf(stdout, "p2p address: %s\n", addr)
	}
	fmt.Fprintf(stdout, "api address: %s\n", lis.Addr())

	var serveErr error
	select {
	case <-ctx.Done():
		logger.Info("shutting down")
	case serveErr = <-served:
		serveErr = fmt.Errorf("api: serve: %w", serveErr)
	}
	stopServer(srv)
	return serveErr
}

// stopServer stops srv, letting in-flight calls finish for at most
// shutdownGrace before cancelling them.
func stopServer(srv *grpc.Server) {
	done := make(chan struct{})
	go func() {
		srv.GracefulStop()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(shutdownGrace):
		srv.Stop()
		<-done
	}
}

// closeInto calls closeFn and joins its error, if any, into *err. It is
// deferred so that components close in reverse order of creation.
func closeInto(err *error, what string, closeFn func() error) {
	if closeErr := closeFn(); closeErr != nil {
		*err = errors.Join(*err, fmt.Errorf("close %s: %w", what, closeErr))
	}
}
