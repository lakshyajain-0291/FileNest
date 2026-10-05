package main

import (
	"context"
	"flag"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"

	"github.com/lakshyajain-0291/FileNest/node/internal/app"
)

// syncBuffer is an io.Writer safe for concurrent use.
type syncBuffer struct {
	mu sync.Mutex
	b  strings.Builder
}

func (s *syncBuffer) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.Write(p)
}

func (s *syncBuffer) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.String()
}

// testEnv is an environment with its own home directory and no other
// environment variables.
type testEnv struct {
	env
	out, err *syncBuffer
	vars     map[string]string
	home     app.Home
	browsed  []string
}

func newTestEnv(t *testing.T) *testEnv {
	t.Helper()
	te := &testEnv{out: &syncBuffer{}, err: &syncBuffer{}, vars: map[string]string{}}
	te.home = app.Home{Dir: filepath.Join(t.TempDir(), "home")}
	te.vars[app.HomeEnv] = te.home.Dir
	te.env = env{
		stdout:  te.out,
		stderr:  te.err,
		getenv:  func(k string) string { return te.vars[k] },
		version: "test",
		openBrowser: func(url string) error {
			te.browsed = append(te.browsed, url)
			return nil
		},
	}
	return te
}

// run runs the CLI and returns its exit code.
func (te *testEnv) run(ctx context.Context, args ...string) int {
	return run(ctx, args, &te.env)
}

// mustRun runs the CLI and fails the test unless it succeeds.
func (te *testEnv) mustRun(t *testing.T, args ...string) string {
	t.Helper()
	before := len(te.out.String())
	if code := te.run(t.Context(), args...); code != 0 {
		t.Fatalf("filenest %s: exit %d\nstdout:\n%s\nstderr:\n%s", strings.Join(args, " "), code, te.out, te.err)
	}
	return te.out.String()[before:]
}

func TestHelp(t *testing.T) {
	for _, args := range [][]string{nil, {"help"}, {"-h"}, {"--help"}} {
		te := newTestEnv(t)
		if code := te.run(t.Context(), args...); code != 0 {
			t.Errorf("%q: exit %d", args, code)
		}
		for _, cmd := range commands {
			if !strings.Contains(te.out.String(), cmd.name) {
				t.Errorf("%q: help does not list %q", args, cmd.name)
			}
		}
	}
}

func TestCommandHelp(t *testing.T) {
	for _, args := range [][]string{{"help", "network", "create"}, {"network", "create", "-h"}} {
		te := newTestEnv(t)
		if code := te.run(t.Context(), args...); code != 0 {
			t.Fatalf("%q: exit %d, stderr %s", args, code, te.err)
		}
		out := te.out.String()
		for _, want := range []string{"Usage: filenest network create", "--genesis FILE", "--default-threshold THRESHOLD",
			"(default 0.4)", "--home DIR"} {
			if !strings.Contains(out, want) {
				t.Errorf("%q: help lacks %q:\n%s", args, want, out)
			}
		}
	}
}

func TestUsageErrors(t *testing.T) {
	cases := []struct {
		args []string
		want string // substring of stderr
	}{
		{[]string{"frobnicate"}, `unknown command "frobnicate"`},
		{[]string{"token"}, "token needs one of: create, list, revoke"},
		{[]string{"--bogus"}, "flag provided but not defined: -bogus"},
		{[]string{"search"}, "missing the text to search for"},
		{[]string{"search", "x", "--limit", "-1"}, "--limit must not be negative"},
		{[]string{"search", "x", "--threshold", "2"}, "want a number in [-1, 1]"},
		{[]string{"join"}, "missing the network bundle"},
		{[]string{"join", "a.fnet", "b.fnet"}, `unexpected argument "b.fnet"`},
		{[]string{"network", "create", "--name", "lab"}, "--genesis is required"},
		{[]string{"token", "create"}, "--name is required"},
		{[]string{"start", "--ui-port", "x"}, "invalid value"},
	}
	for _, c := range cases {
		te := newTestEnv(t)
		if code := te.run(t.Context(), c.args...); code != 2 {
			t.Errorf("%q: exit %d, want 2", c.args, code)
		}
		if !strings.Contains(te.err.String(), c.want) || !strings.Contains(te.err.String(), "filenest help") {
			t.Errorf("%q: stderr %q, want %q and a pointer to help", c.args, te.err, c.want)
		}
	}
}

func TestParseInterspersed(t *testing.T) {
	search, _ := lookup([]string{"search"})
	c := &cli{env: &newTestEnv(t).env, cmd: search}
	fs := c.flagSet("search")
	limit := fs.Int("limit", 10, "")
	got, err := c.parse(fs, []string{"space", "--limit", "5", "shuttle", "--home", "h", "--", "--not-a-flag"})
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"space", "shuttle", "--not-a-flag"}; !reflect.DeepEqual(got, want) || *limit != 5 || c.home != "h" {
		t.Errorf("positional %q, limit %d, home %q; want %q, 5, h", got, *limit, c.home, want)
	}
	if _, err := c.parse(c.flagSet("x"), []string{"-h"}); err != flag.ErrHelp {
		t.Errorf("parse -h = %v, want flag.ErrHelp", err)
	}
}

func TestGlobalFlagsBeforeAndAfterCommand(t *testing.T) {
	te := newTestEnv(t)
	other := filepath.Join(t.TempDir(), "other")
	te.run(t.Context(), "--home", other, "token", "list")
	if !strings.Contains(te.err.String(), "not joined") {
		t.Errorf("--home before the command was not used: %s", te.err)
	}
	te = newTestEnv(t)
	te.run(t.Context(), "status", "--node", "ftp://x")
	if !strings.Contains(te.err.String(), `node address "ftp://x"`) {
		t.Errorf("--node after the command was not used: %s", te.err)
	}
}

func TestVersion(t *testing.T) {
	te := newTestEnv(t)
	if out := te.mustRun(t, "version"); !strings.HasPrefix(out, "filenest test (") {
		t.Errorf("version = %q", out)
	}
}

func TestNotJoined(t *testing.T) {
	for _, args := range [][]string{{"start"}, {"network", "invite"}, {"token", "list"}, {"status"}} {
		te := newTestEnv(t)
		if code := te.run(t.Context(), args...); code != 1 {
			t.Errorf("%q: exit %d, want 1", args, code)
		}
		if !strings.Contains(te.err.String(), "filenest join <file.fnet>") {
			t.Errorf("%q: stderr %q, want the join hint", args, te.err)
		}
	}
}
