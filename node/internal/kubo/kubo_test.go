package kubo

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

// testBinary returns the Kubo executable the integration tests run: the one
// kept in the repository's var/kubo/kubo (not under version control), or
// $FILENEST_TEST_IPFS.
func testBinary(t *testing.T) string {
	t.Helper()
	if testing.Short() {
		t.Skip("starts Kubo daemons")
	}
	path := os.Getenv("FILENEST_TEST_IPFS")
	if path == "" {
		path = filepath.Join("..", "..", "..", "var", "kubo", "kubo", BinaryName(runtime.GOOS))
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no Kubo executable to test with (%v); set FILENEST_TEST_IPFS", err)
	}
	abs, err := filepath.Abs(path)
	if err != nil {
		t.Fatal(err)
	}
	return abs
}

// freePort returns a loopback TCP port nothing listens on.
func freePort(t *testing.T) int {
	t.Helper()
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = l.Close() }()
	return l.Addr().(*net.TCPAddr).Port
}

// startNode starts a managed node in a fresh home and stops it when the
// test ends.
func startNode(t *testing.T, binary, key string, bootstrap []string) *Process {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	p, err := Start(ctx, Config{
		Home:        t.TempDir(),
		Binary:      binary,
		SwarmKey:    key,
		Bootstrap:   bootstrap,
		SwarmListen: fmt.Sprintf("/ip4/127.0.0.1/tcp/%d", freePort(t)),
		APIPort:     freePort(t),
	})
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	t.Cleanup(func() { _ = p.Stop() })
	return p
}

// add stores data on the node through the RPC API and returns its CID.
func add(t *testing.T, p *Process, data []byte) string {
	t.Helper()
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	fw, err := mw.CreateFormFile("file", "data")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := fw.Write(data); err != nil {
		t.Fatal(err)
	}
	if err := mw.Close(); err != nil {
		t.Fatal(err)
	}
	resp, err := http.Post(p.APIURL()+"/api/v0/add", mw.FormDataContentType(), &body)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	var out struct{ Hash string }
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil || out.Hash == "" {
		t.Fatalf("add: %s: %v", resp.Status, err)
	}
	return out.Hash
}

// cat fetches a CID through the node's RPC API.
func cat(ctx context.Context, p *Process, cid string) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, p.APIURL()+"/api/v0/cat?arg="+url.QueryEscape(cid), nil)
	if err != nil {
		return nil, err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	b, err := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("cat: %s: %s", resp.Status, b)
	}
	return b, err
}

// TestPrivateNetwork runs two managed nodes with the same swarm key, B
// bootstrapping from A, fetches on B what was added on A, and pins it on B.
func TestPrivateNetwork(t *testing.T) {
	binary := testBinary(t)
	key := make([]byte, 32)
	_, _ = rand.Read(key)
	swarmKey := hex.EncodeToString(key)

	a := startNode(t, binary, swarmKey, nil)
	addrs := a.Addresses()
	if len(addrs) == 0 {
		t.Fatal("A has no addresses")
	}
	b := startNode(t, binary, swarmKey, addrs)

	data := []byte("FileNest private IPFS " + time.Now().String())
	cid := add(t, a, data)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	got, err := cat(ctx, b, cid)
	if err != nil {
		t.Fatalf("cat on B: %v", err)
	}
	if !bytes.Equal(got, data) {
		t.Fatalf("cat on B = %q, want %q", got, data)
	}
	if err := b.Pin(ctx, cid); err != nil {
		t.Fatalf("Pin on B: %v", err)
	}
	if err := b.do(ctx, http.DefaultClient, "pin/ls?type=recursive&arg="+url.QueryEscape(cid), nil); err != nil {
		t.Fatalf("B did not pin %s: %v", cid, err)
	}

	for name, p := range map[string]*Process{"A": a, "B": b} {
		if err := p.Stop(); err != nil {
			t.Errorf("Stop %s: %v", name, err)
		}
		select {
		case <-p.done:
		default:
			t.Errorf("%s: daemon still running after Stop", name)
		}
		if err := p.Stop(); err != nil {
			t.Errorf("second Stop %s: %v", name, err)
		}
		log, err := os.ReadFile(p.logPath)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Contains(log, []byte("Swarm is limited to private network")) {
			t.Errorf("%s: Kubo did not run a private network:\n%s", name, log)
		}
		if bytes.Contains(log, []byte("Gateway server listening")) {
			t.Errorf("%s: Kubo served a gateway:\n%s", name, log)
		}
	}
}

// TestOtherNetworkIsInvisible checks that a node with another swarm key
// cannot fetch the content of a private network.
func TestOtherNetworkIsInvisible(t *testing.T) {
	binary := testBinary(t)
	a := startNode(t, binary, hex.EncodeToString(bytes.Repeat([]byte{1}, 32)), nil)
	c := startNode(t, binary, hex.EncodeToString(bytes.Repeat([]byte{2}, 32)), a.Addresses())

	cid := add(t, a, []byte("only for network one"))
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if got, err := cat(ctx, c, cid); err == nil {
		t.Fatalf("a node of another network fetched %q", got)
	}
}

// TestStartReportsDaemonFailure checks that a daemon that cannot start
// fails Start with the end of its log.
func TestStartReportsDaemonFailure(t *testing.T) {
	binary := testBinary(t)
	busy, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = busy.Close() }()

	_, err = Start(context.Background(), Config{
		Home:        t.TempDir(),
		Binary:      binary,
		SwarmKey:    hex.EncodeToString(bytes.Repeat([]byte{3}, 32)),
		SwarmListen: fmt.Sprintf("/ip4/127.0.0.1/tcp/%d", freePort(t)),
		APIPort:     busy.Addr().(*net.TCPAddr).Port,
	})
	if err == nil {
		t.Fatal("Start succeeded with the API port taken")
	}
	t.Logf("Start: %v", err)
}

// helperHomeEnv makes TestHelperKubo run: it starts a managed node in the
// home it names, prints "API <url>" and waits to be killed.
const helperHomeEnv = "FILENEST_TEST_KUBO_HELPER_HOME"

func TestHelperKubo(t *testing.T) {
	home := os.Getenv(helperHomeEnv)
	if home == "" {
		t.Skip("helper process of TestDaemonDiesWithParent")
	}
	p, err := Start(context.Background(), Config{
		Home:        home,
		Binary:      os.Getenv("FILENEST_TEST_IPFS"),
		SwarmKey:    hex.EncodeToString(bytes.Repeat([]byte{4}, 32)),
		SwarmListen: fmt.Sprintf("/ip4/127.0.0.1/tcp/%d", freePort(t)),
		APIPort:     freePort(t),
	})
	if err != nil {
		t.Fatal(err)
	}
	fmt.Println("API", p.APIURL())
	select {}
}

// TestDaemonDiesWithParent kills a process running a managed node outright,
// as Task Scheduler or a crash would, and checks that the daemon goes too.
func TestDaemonDiesWithParent(t *testing.T) {
	binary := testBinary(t)
	if runtime.GOOS != "windows" {
		t.Skip("elsewhere the daemon is stopped through signals (see bindToParent)")
	}
	helper := exec.Command(os.Args[0], "-test.run=^TestHelperKubo$")
	helper.Env = append(os.Environ(), helperHomeEnv+"="+t.TempDir(), "FILENEST_TEST_IPFS="+binary)
	out, err := helper.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := helper.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = helper.Process.Kill(); _ = helper.Wait() })

	var api string
	sc := bufio.NewScanner(out)
	for sc.Scan() {
		if u, ok := strings.CutPrefix(sc.Text(), "API "); ok {
			api = u
			break
		}
	}
	if api == "" {
		t.Fatalf("helper did not start a node: %v", sc.Err())
	}
	if err := helper.Process.Kill(); err != nil {
		t.Fatal(err)
	}
	_ = helper.Wait()

	probe := &Process{apiURL: api, client: &http.Client{Timeout: time.Second}}
	deadline := time.Now().Add(15 * time.Second)
	for probe.call(context.Background(), "id", nil) == nil {
		if time.Now().After(deadline) {
			t.Fatal("the daemon outlived the process that started it")
		}
		time.Sleep(100 * time.Millisecond)
	}
}

// running returns the daemon p started last.
func running(p *Process) *daemon {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.current
}

// TestDaemonComesBack kills the daemon behind the node's back, as an
// antivirus or a closed console window would, and checks that it is started
// again on the same repository.
func TestDaemonComesBack(t *testing.T) {
	binary := testBinary(t)
	p := startNode(t, binary, hex.EncodeToString(bytes.Repeat([]byte{5}, 32)), nil)
	data := []byte("still here after a restart " + time.Now().String())
	cid := add(t, p, data)

	first := running(p)
	if err := first.cmd.Process.Kill(); err != nil {
		t.Fatal(err)
	}
	<-first.exited
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	for running(p) == first || p.call(ctx, "id", nil) != nil {
		if ctx.Err() != nil {
			t.Fatal("the daemon was not started again")
		}
		time.Sleep(100 * time.Millisecond)
	}
	got, err := cat(ctx, p, cid)
	if err != nil || !bytes.Equal(got, data) {
		t.Fatalf("after the restart cat = %q, %v; want the content added before", got, err)
	}
	if err := p.Stop(); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	select {
	case <-running(p).exited:
	default:
		t.Error("the restarted daemon still runs after Stop")
	}
}

// TestStopWhileRestarting stops a node whose daemon has just died: Stop
// returns at once, with nothing left running.
func TestStopWhileRestarting(t *testing.T) {
	binary := testBinary(t)
	p := startNode(t, binary, hex.EncodeToString(bytes.Repeat([]byte{6}, 32)), nil)
	first := running(p)
	if err := first.cmd.Process.Kill(); err != nil {
		t.Fatal(err)
	}
	<-first.exited
	start := time.Now()
	if err := p.Stop(); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	if took := time.Since(start); took > 5*time.Second {
		t.Errorf("Stop took %v while the daemon was down", took)
	}
	select {
	case <-running(p).exited:
	default:
		t.Error("a daemon still runs after Stop")
	}
}
