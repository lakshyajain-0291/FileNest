// Command filenest is the FileNest application: it creates and joins
// networks, runs a node (managed IPFS, the peer-to-peer node, the web UI and
// HTTP API) and, as a client of a node's HTTP API, adds, searches and
// fetches files. Run `filenest help` for the commands.
package main

import (
	"context"
	"os"
	"os/signal"
	"syscall"
)

// version is the release, set at build time with
// -ldflags "-X main.version=v1.2.3".
var version = "dev"

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	// Once shutdown has begun, restore the default signal handling so that a
	// second Ctrl+C ends a shutdown that hangs.
	context.AfterFunc(ctx, stop)
	code := run(ctx, os.Args[1:], &env{
		stdout:      os.Stdout,
		stderr:      os.Stderr,
		getenv:      os.Getenv,
		openBrowser: openBrowser,
		deps:        defaultDependencies(),
		version:     version,
		executable:  os.Executable,
	})
	stop()
	os.Exit(code)
}
