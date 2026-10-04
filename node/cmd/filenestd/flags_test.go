package main

import (
	"io"
	"log/slog"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/api"
)

func TestParseFlagsDefaults(t *testing.T) {
	got, err := parseFlags([]string{"-genesis", "genesis.json"}, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	want := options{
		genesis:             "genesis.json",
		identity:            "filenest.key",
		listen:              []string{"/ip4/0.0.0.0/tcp/4001"},
		api:                 "127.0.0.1:7070",
		ackTimeout:          2 * time.Second,
		rootPublishInterval: 2 * time.Second,
		searchTimeout:       api.DefaultSearchTimeout,
		logLevel:            slog.LevelInfo,
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("options =\n%+v\nwant\n%+v", got, want)
	}
}

func TestParseFlags(t *testing.T) {
	got, err := parseFlags([]string{
		"-genesis", "net/genesis.json",
		"-identity", "",
		"-listen", "/ip4/127.0.0.1/tcp/4001",
		"-listen", "/ip4/127.0.0.1/udp/4001/quic-v1",
		"-bootstrap", "/ip4/10.0.0.1/tcp/4001/p2p/peer-a",
		"-bootstrap", "/ip4/10.0.0.2/tcp/4001/p2p/peer-b",
		"-api", "127.0.0.1:0",
		"-ack-timeout", "500ms",
		"-shrink", "1, 0.5,0",
		"-read-weights", "2,1,1",
		"-root-publish-interval", "1m",
		"-search-timeout", "30s",
		"-log-level", "debug",
	}, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	want := options{
		genesis:             "net/genesis.json",
		listen:              []string{"/ip4/127.0.0.1/tcp/4001", "/ip4/127.0.0.1/udp/4001/quic-v1"},
		bootstrap:           []string{"/ip4/10.0.0.1/tcp/4001/p2p/peer-a", "/ip4/10.0.0.2/tcp/4001/p2p/peer-b"},
		api:                 "127.0.0.1:0",
		ackTimeout:          500 * time.Millisecond,
		shrink:              []float64{1, 0.5, 0},
		readWeights:         []float64{2, 1, 1},
		rootPublishInterval: time.Minute,
		searchTimeout:       30 * time.Second,
		logLevel:            slog.LevelDebug,
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("options =\n%+v\nwant\n%+v", got, want)
	}
}

func TestParseFlagsLists(t *testing.T) {
	cases := []struct {
		name string
		args []string
		want []float64
	}{
		{"empty list", []string{"-shrink", ""}, nil},
		{"last occurrence wins", []string{"-shrink", "0.1,0.2", "-shrink", "0.3"}, []float64{0.3}},
		{"bounds included", []string{"-shrink", "0,1"}, []float64{0, 1}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			o, err := parseFlags(append([]string{"-genesis", "g.json"}, c.args...), io.Discard)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(o.shrink, c.want) {
				t.Errorf("shrink = %v, want %v", o.shrink, c.want)
			}
		})
	}
}

func TestParseFlagsInvalid(t *testing.T) {
	cases := []struct {
		name string
		args []string
		want string // substring of the error
	}{
		{"missing genesis", nil, "-genesis is required"},
		{"positional argument", []string{"-genesis", "g.json", "extra"}, `unexpected argument "extra"`},
		{"unknown flag", []string{"-genesis", "g.json", "-port", "1"}, "-port"},
		{"shrink above 1", []string{"-genesis", "g.json", "-shrink", "1,1.5"}, "element 2"},
		{"negative shrink", []string{"-genesis", "g.json", "-shrink", "-0.1"}, "outside [0, 1]"},
		{"NaN shrink", []string{"-genesis", "g.json", "-shrink", "NaN"}, "outside [0, 1]"},
		{"malformed shrink", []string{"-genesis", "g.json", "-shrink", "1,x"}, "invalid syntax"},
		{"empty shrink element", []string{"-genesis", "g.json", "-shrink", "1,,1"}, "element 2"},
		{"negative read weight", []string{"-genesis", "g.json", "-read-weights", "1,-1"}, "non-negative"},
		{"infinite read weight", []string{"-genesis", "g.json", "-read-weights", "Inf"}, "finite"},
		{"NaN read weight", []string{"-genesis", "g.json", "-read-weights", "NaN"}, "finite"},
		{"zero ack timeout", []string{"-genesis", "g.json", "-ack-timeout", "0s"}, "-ack-timeout must be positive"},
		{"negative root publish interval", []string{"-genesis", "g.json", "-root-publish-interval", "-1s"},
			"-root-publish-interval must be positive"},
		{"zero search timeout", []string{"-genesis", "g.json", "-search-timeout", "0s"},
			"-search-timeout must be positive"},
		{"malformed duration", []string{"-genesis", "g.json", "-ack-timeout", "soon"}, "-ack-timeout"},
		{"unknown log level", []string{"-genesis", "g.json", "-log-level", "loud"}, "-log-level"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, err := parseFlags(c.args, io.Discard)
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Errorf("error = %v, want one mentioning %q", err, c.want)
			}
		})
	}
}
