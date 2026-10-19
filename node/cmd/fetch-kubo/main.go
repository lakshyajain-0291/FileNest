// Command fetch-kubo puts the ipfs executable of the Kubo version FileNest
// runs (internal/kubo) into a directory, for packaging: the release archives
// (scripts/release.sh) and the desktop app (desktop/) ship it next to
// filenest, so that people install nothing besides FileNest. The download is
// checked against Kubo's published SHA-512 checksum, and an existing
// executable is replaced, so a stale version never ships.
//
//	go run ./cmd/fetch-kubo [-os GOOS] [-arch GOARCH] -out DIR
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"

	"github.com/lakshyajain-0291/FileNest/node/internal/kubo"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	err := run(ctx, os.Args[1:], os.Stdout, kubo.Install)
	stop()
	if err != nil && !errors.Is(err, flag.ErrHelp) {
		fmt.Fprintln(os.Stderr, "fetch-kubo:", err)
		os.Exit(1)
	}
}

// installFunc is kubo.Install; tests replace it.
type installFunc func(ctx context.Context, dest, goos, goarch string) error

func run(ctx context.Context, args []string, stdout io.Writer, install installFunc) error {
	fs := flag.NewFlagSet("fetch-kubo", flag.ContinueOnError)
	goos := fs.String("os", runtime.GOOS, "operating system the executable is for")
	goarch := fs.String("arch", runtime.GOARCH, "architecture the executable is for")
	out := fs.String("out", "", "`directory` to put the executable in (required)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *out == "" || fs.NArg() > 0 {
		fs.Usage()
		return errors.New("usage: fetch-kubo [-os GOOS] [-arch GOARCH] -out DIR")
	}
	if err := os.MkdirAll(*out, 0o755); err != nil {
		return err
	}
	dest := filepath.Join(*out, kubo.BinaryName(*goos))
	if err := install(ctx, dest, *goos, *goarch); err != nil {
		return err
	}
	fmt.Fprintf(stdout, "Kubo %s for %s/%s: %s\n", kubo.Version, *goos, *goarch, dest)
	return nil
}
