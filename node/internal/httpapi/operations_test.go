package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"log/slog"
	"net/http"
	"regexp"
	"strings"
	"sync"
	"testing"

	"github.com/lakshyajain-0291/FileNest/node/internal/oplog"
	"github.com/lakshyajain-0291/FileNest/node/internal/service"
)

// opService records the operation ID each Search ran under.
type opService struct {
	*fakeService
	mu  sync.Mutex
	ops []string
}

func (s *opService) Search(ctx context.Context, req service.SearchRequest) (service.SearchResult, error) {
	s.mu.Lock()
	s.ops = append(s.ops, oplog.From(ctx))
	s.mu.Unlock()
	return s.fakeService.Search(ctx, req)
}

// requestEvents decodes the http.request events in buf.
func requestEvents(t *testing.T, buf *bytes.Buffer) []map[string]any {
	t.Helper()
	var out []map[string]any
	for line := range strings.Lines(buf.String()) {
		var m map[string]any
		if err := json.Unmarshal([]byte(line), &m); err != nil {
			t.Fatalf("event %q: %v", line, err)
		}
		if m["msg"] != "http.request" {
			t.Fatalf("unexpected event %v", m)
		}
		out = append(out, m)
	}
	return out
}

func TestOperations(t *testing.T) {
	var buf bytes.Buffer
	svc := &opService{fakeService: &fakeService{}}
	h := New(svc, Options{Events: slog.New(oplog.Handler(slog.NewJSONHandler(&buf, nil)))})

	search := serve(h, local("GET", "/api/v1/search?q=shuttle", nil))
	unauthorized := serve(h, remote(local("GET", "/api/v1/status", nil)))
	unknown := serve(h, local("GET", "/api/v1/nope", nil))
	ui := serve(h, local("GET", "/library", nil))

	id := search.Header().Get(oplog.Header)
	if !regexp.MustCompile(`^[0-9a-f]{16}$`).MatchString(id) {
		t.Fatalf("%s = %q", oplog.Header, id)
	}
	if len(svc.ops) != 1 || svc.ops[0] != id {
		t.Errorf("the service ran under operations %q, want [%s]", svc.ops, id)
	}
	if ui.Header().Get(oplog.Header) != "" {
		t.Error("a web UI file got an operation ID")
	}

	events := requestEvents(t, &buf)
	if len(events) != 3 {
		t.Fatalf("got %d events, want one per API request: %v", len(events), events)
	}
	want := []struct {
		route  string
		status int
		client string
		op     string
	}{
		{"GET /api/v1/search", http.StatusOK, "local", id},
		{"GET /api/v1/status", http.StatusUnauthorized, "lan", unauthorized.Header().Get(oplog.Header)},
		{"/api/", http.StatusNotFound, "local", unknown.Header().Get(oplog.Header)},
	}
	for i, w := range want {
		e := events[i]
		if e["method"] != "GET" || e["route"] != w.route || e["status"] != float64(w.status) || e["client"] != w.client ||
			e["op"] != w.op || e["op"] == "" {
			t.Errorf("event %d = %v, want route %q status %d client %s op %s", i, e, w.route, w.status, w.client, w.op)
		}
		if ms, ok := e["ms"].(float64); !ok || ms < 0 {
			t.Errorf("event %d ms = %v", i, e["ms"])
		}
	}
}
