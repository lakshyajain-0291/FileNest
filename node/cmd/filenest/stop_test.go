package main

import (
	"context"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/app"
)

// `filenest stop` ends a running node as Ctrl+C does: start returns
// cleanly, every component stops, and the event log ends with node.stop
// without an error.
func TestStopCommand(t *testing.T) {
	te := newTestEnv(t)
	te.mustRun(t, "join", createNetwork(t, te))
	ev := &events{}
	te.deps, _ = fakeDeps(ev, "")
	running := make(chan struct{})
	te.openBrowser = func(string) error {
		close(running)
		return nil
	}
	args := []string{"start", "--public", "127.0.0.1", "--ui-port", freePort(t), "--p2p-port", freePort(t),
		"--ipfs-port", freePort(t), "--ipfs-api-port", freePort(t), "--grpc-port", freePort(t)}
	done := make(chan int, 1)
	go func() { done <- te.run(t.Context(), args...) }()
	select {
	case <-running:
	case code := <-done:
		t.Fatalf("start ended with exit %d\nstderr:\n%s", code, te.err)
	}

	// As from another terminal on the same machine.
	other := newTestEnv(t)
	other.home = te.home
	other.vars[app.HomeEnv] = te.home.Dir
	if out := other.mustRun(t, "stop"); !strings.Contains(out, "Stopped.") {
		t.Errorf("stop output:\n%s", out)
	}
	select {
	case code := <-done:
		if code != 0 {
			t.Fatalf("start: exit %d\nstderr:\n%s", code, te.err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("start still runs after `filenest stop` returned")
	}
	want := []string{"start ipfs", "start peer", "start service", "close service", "close peer", "stop ipfs"}
	if got := ev.list(); !reflect.DeepEqual(got, want) {
		t.Errorf("events = %q, want %q", got, want)
	}

	records := eventRecords(t, te.home.TracePath())
	if last := records[len(records)-1]; last["msg"] != "node.stop" || last["err"] != "" {
		t.Errorf("last event = %v, want node.stop without an error", last)
	}
	requested := false
	for _, r := range records {
		requested = requested || (r["msg"] == "http.request" && r["route"] == "POST /api/v1/node/stop" &&
			r["status"] == 202.0 && r["client"] == "local")
	}
	if !requested {
		t.Errorf("no http.request event for the stop request in %v", records)
	}
	if out := other.mustRun(t, "stop"); !strings.Contains(out, "not running") {
		t.Errorf("stop of a stopped node:\n%s", out)
	}
}

func TestStopNotJoined(t *testing.T) {
	te := newTestEnv(t)
	if code := te.run(t.Context(), "stop"); code != 1 || !strings.Contains(te.err.String(), "filenest join") {
		t.Errorf("exit %d, stderr %s", code, te.err)
	}
}

// --node names another machine's node, which stop cannot reach; it must
// not stop this machine's node instead.
func TestStopRejectsNode(t *testing.T) {
	te := newTestEnv(t)
	if code := te.run(t.Context(), "stop", "--node", "http://192.0.2.10:7080"); code != 2 ||
		!strings.Contains(te.err.String(), "this machine's node only") {
		t.Errorf("exit %d, stderr %s", code, te.err)
	}
}

func TestStopRefused(t *testing.T) {
	te := newTestEnv(t)
	te.mustRun(t, "join", createNetwork(t, te))
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/v1/files":
			apiJSON(w, map[string]any{"files": []any{}})
		case "/api/v1/node/stop":
			apiError(w, http.StatusForbidden, "forbidden", "a node can only be stopped from its own machine")
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	setUIPort(t, te, srv.Listener.Addr().(*net.TCPAddr).Port)
	if code := te.run(t.Context(), "stop"); code != 1 || !strings.Contains(te.err.String(), "own machine") {
		t.Errorf("exit %d, stderr %s", code, te.err)
	}
}

func TestWaitStopped(t *testing.T) {
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer lis.Close()
	gone := "http://127.0.0.1:" + freePort(t) // nothing answers there
	ports := []portUse{{lis.Addr().String(), "--ipfs-port"}}

	if err := waitStopped(t.Context(), gone, ports, 300*time.Millisecond); err == nil ||
		!strings.Contains(err.Error(), "did not stop") {
		t.Errorf("waitStopped with a port in use = %v, want a timeout", err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := waitStopped(ctx, gone, ports, time.Minute); !errors.Is(err, context.Canceled) {
		t.Errorf("waitStopped, cancelled = %v", err)
	}
	lis.Close()
	if err := waitStopped(t.Context(), gone, ports, time.Second); err != nil {
		t.Errorf("waitStopped once the port is free = %v", err)
	}
}

func TestStopNotRunning(t *testing.T) {
	te := newTestEnv(t)
	te.mustRun(t, "join", createNetwork(t, te))
	port, err := strconv.Atoi(freePort(t))
	if err != nil {
		t.Fatal(err)
	}
	setUIPort(t, te, port)
	if out := te.mustRun(t, "stop"); !strings.Contains(out, "FileNest is not running.") {
		t.Errorf("stop output:\n%s", out)
	}
}
