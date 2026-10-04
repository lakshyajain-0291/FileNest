package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"strconv"
	"strings"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/api"
)

// defaultListen is the p2p listen address used when no -listen is given.
const defaultListen = "/ip4/0.0.0.0/tcp/4001"

// options are the daemon's command-line settings.
type options struct {
	genesis             string
	identity            string
	listen              []string
	bootstrap           []string
	relayService        bool
	relays              []string
	api                 string
	ackTimeout          time.Duration
	shrink              []float64
	readWeights         []float64
	rootPublishInterval time.Duration
	searchTimeout       time.Duration
	logLevel            slog.Level
	trace               string
}

// parseFlags parses the command line. Usage and flag syntax errors are
// written to output; -h yields flag.ErrHelp. The values of -shrink and
// -read-weights are only parsed here: overlay.New, the authority on
// overlay.Config, validates them against the genesis parameters.
func parseFlags(args []string, output io.Writer) (options, error) {
	var o options
	fs := flag.NewFlagSet("filenestd", flag.ContinueOnError)
	fs.SetOutput(output)
	fs.StringVar(&o.genesis, "genesis", "", "path of the network's genesis JSON file (required)")
	fs.StringVar(&o.identity, "identity", "filenest.key",
		"file holding the peer's private key, created on first start; empty for an ephemeral identity")
	fs.Func("listen", "p2p listen multiaddr; repeatable (default "+defaultListen+")", appendTo(&o.listen))
	fs.Func("bootstrap", "multiaddr ending in /p2p/<peer-id> of a peer to join through; repeatable; "+
		"none starts a new network", appendTo(&o.bootstrap))
	fs.BoolVar(&o.relayService, "relay-service", false,
		"relay connections for peers that cannot be dialled directly; for directly reachable peers only")
	fs.Func("relay", "multiaddr ending in /p2p/<peer-id> of a relay peer to be reached through, "+
		"for a peer that cannot be dialled directly (e.g. behind a firewall); repeatable", appendTo(&o.relays))
	fs.StringVar(&o.api, "api", "127.0.0.1:7070", "TCP address of the local gRPC API")
	fs.DurationVar(&o.ackTimeout, "ack-timeout", 2*time.Second,
		"time to wait for a replica's acknowledgment before trying the next (tau)")
	fs.Func("shrink", "default shrink factors lambda_1..lambda_D in [0, 1], comma-separated; "+
		"empty for exact search", floatList(&o.shrink))
	fs.Func("read-weights", "weights of the distribution pi over replica positions used to pick "+
		"the first replica of a query, comma-separated, one per replica; empty for uniform",
		floatList(&o.readWeights))
	fs.DurationVar(&o.rootPublishInterval, "root-publish-interval", 2*time.Second,
		"interval between gossips of the depth-1 vectors this peer applied writes to")
	fs.DurationVar(&o.searchTimeout, "search-timeout", api.DefaultSearchTimeout,
		"time limit of a search whose caller set no deadline")
	fs.TextVar(&o.logLevel, "log-level", slog.LevelInfo, "minimum log level: debug, info, warn or error")
	fs.StringVar(&o.trace, "trace", "",
		"file to append protocol trace records to (JSON lines, see docs/TRACING.md); empty disables tracing")
	if err := fs.Parse(args); err != nil {
		return options{}, err
	}

	switch {
	case fs.NArg() > 0:
		return options{}, fmt.Errorf("unexpected argument %q", fs.Arg(0))
	case o.genesis == "":
		return options{}, errors.New("-genesis is required")
	}
	for _, d := range []struct {
		name  string
		value time.Duration
	}{
		{"ack-timeout", o.ackTimeout},
		{"root-publish-interval", o.rootPublishInterval},
		{"search-timeout", o.searchTimeout},
	} {
		if d.value <= 0 {
			return options{}, fmt.Errorf("-%s must be positive, got %v", d.name, d.value)
		}
	}
	if len(o.listen) == 0 {
		o.listen = []string{defaultListen}
	}
	return o, nil
}

// appendTo returns a flag.Func handler for a repeatable string flag.
func appendTo(dst *[]string) func(string) error {
	return func(s string) error {
		*dst = append(*dst, s)
		return nil
	}
}

// floatList returns a flag.Func handler that parses a comma-separated list
// of numbers into dst. The empty string is the empty list; a repeated flag
// replaces the earlier list.
func floatList(dst *[]float64) func(string) error {
	return func(s string) error {
		if s == "" {
			*dst = nil
			return nil
		}
		fields := strings.Split(s, ",")
		values := make([]float64, len(fields))
		for i, field := range fields {
			v, err := strconv.ParseFloat(strings.TrimSpace(field), 64)
			if err != nil {
				return fmt.Errorf("element %d: %w", i+1, err)
			}
			values[i] = v
		}
		*dst = values
		return nil
	}
}
