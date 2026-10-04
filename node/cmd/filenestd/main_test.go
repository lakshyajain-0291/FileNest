package main

import (
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The tests of run stop before the network is joined: starting a peer needs
// a working p2p host and overlay node and is covered by integration tests.

const testGenesis = `{
  "model": {"name": "test-model", "dimension": 2},
  "hierarchy": {"maxDepth": 2, "alpha1": 1.0, "beta0": 0.5},
  "replication": 1,
  "roots": [{"vector": [1, 0], "count": "1"}]
}`

func TestRunHelp(t *testing.T) {
	var out strings.Builder
	if err := run(t.Context(), []string{"-h"}, &out); err != nil {
		t.Fatalf("run -h = %v, want nil", err)
	}
	if !strings.Contains(out.String(), "-genesis") {
		t.Errorf("usage does not describe -genesis:\n%s", out.String())
	}
}

func TestRunRejectsFlags(t *testing.T) {
	if err := run(t.Context(), nil, &strings.Builder{}); err == nil {
		t.Error("run without -genesis succeeded")
	}
}

// heldAddress returns the address of a TCP listener held for the test, so
// that binding the API there fails.
func heldAddress(t *testing.T) string {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { lis.Close() })
	return lis.Addr().String()
}

func TestRunValidatesGenesisFirst(t *testing.T) {
	path := filepath.Join(t.TempDir(), "genesis.json")
	if err := os.WriteFile(path, []byte(`{"replication": 1}`), 0o600); err != nil {
		t.Fatal(err)
	}
	var out strings.Builder
	err := run(t.Context(), []string{"-genesis", path, "-api", heldAddress(t)}, &out)
	if err == nil || !strings.Contains(err.Error(), "genesis") {
		t.Errorf("run = %v, want a genesis error before the API is bound", err)
	}
	if strings.Contains(out.String(), "address:") {
		t.Errorf("run announced addresses despite failing:\n%s", out.String())
	}
}

func TestRunBindsAPIBeforeJoining(t *testing.T) {
	path := filepath.Join(t.TempDir(), "genesis.json")
	if err := os.WriteFile(path, []byte(testGenesis), 0o600); err != nil {
		t.Fatal(err)
	}
	err := run(t.Context(), []string{"-genesis", path, "-api", heldAddress(t)}, &strings.Builder{})
	if err == nil || !strings.HasPrefix(err.Error(), "api:") {
		t.Errorf("run = %v, want an api error before the p2p host starts", err)
	}
}
