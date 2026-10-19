package main

import (
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/lakshyajain-0291/FileNest/node/internal/app"
)

func infoJSON(t *testing.T, te *testEnv) setupInfo {
	t.Helper()
	var got setupInfo
	if err := json.Unmarshal([]byte(te.mustRun(t, "info", "--json")), &got); err != nil {
		t.Fatal(err)
	}
	return got
}

// setUIPort makes the joined node of te use the web UI port.
func setUIPort(t *testing.T, te *testEnv, port int) {
	t.Helper()
	cfg, err := te.home.LoadConfig()
	if err != nil {
		t.Fatal(err)
	}
	cfg.Node.UIPort = port
	if err := te.home.SaveConfig(cfg); err != nil {
		t.Fatal(err)
	}
}

func TestInfoNotJoined(t *testing.T) {
	te := newTestEnv(t)
	got := infoJSON(t, te)
	want := setupInfo{Version: te.version, Home: te.home.Dir, LogFile: te.home.LogPath(), EventLog: te.home.TracePath()}
	if got != want {
		t.Errorf("info = %+v, want %+v", got, want)
	}
	if out := te.mustRun(t, "info"); !strings.Contains(out, "filenest join") {
		t.Errorf("info output does not say how to join:\n%s", out)
	}
}

func TestInfoRunningAndStopped(t *testing.T) {
	te := newTestEnv(t)
	te.mustRun(t, "join", createNetwork(t, te))
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/v1/files" {
			http.NotFound(w, r)
			return
		}
		apiJSON(w, map[string]any{"files": []any{}})
	}))
	t.Cleanup(srv.Close)
	setUIPort(t, te, srv.Listener.Addr().(*net.TCPAddr).Port)
	if err := te.home.SaveNodeInfo(app.NodeInfo{Network: "lab", PID: 4242}); err != nil {
		t.Fatal(err)
	}

	got := infoJSON(t, te)
	if !got.Joined || got.Network != "lab" || got.UIURL != srv.URL || !got.Running || got.PID != 4242 {
		t.Errorf("info of a running node = %+v", got)
	}
	if out := te.mustRun(t, "info"); !strings.Contains(out, "running (process 4242)") {
		t.Errorf("info output:\n%s", out)
	}

	srv.Close()
	got = infoJSON(t, te)
	if got.Running || got.PID != 0 || got.UIURL != srv.URL {
		t.Errorf("info of a stopped node = %+v", got)
	}
	if out := te.mustRun(t, "info"); !strings.Contains(out, "not running") {
		t.Errorf("info output:\n%s", out)
	}
}
