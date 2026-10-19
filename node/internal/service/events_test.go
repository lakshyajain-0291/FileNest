package service

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"maps"
	"regexp"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/lakshyajain-0291/FileNest/node/internal/oplog"
	"github.com/lakshyajain-0291/FileNest/node/internal/service/embedding"
)

// eventLog captures application events as the node writes them: JSON
// records with operation IDs stamped by oplog.Handler.
type eventLog struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (l *eventLog) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.buf.Write(p)
}

func (l *eventLog) logger() *slog.Logger {
	return slog.New(oplog.Handler(slog.NewJSONHandler(l, nil)))
}

func (l *eventLog) records(t *testing.T) []map[string]any {
	t.Helper()
	l.mu.Lock()
	defer l.mu.Unlock()
	var out []map[string]any
	for line := range strings.Lines(l.buf.String()) {
		var m map[string]any
		if err := json.Unmarshal([]byte(line), &m); err != nil {
			t.Fatalf("event %q: %v", line, err)
		}
		out = append(out, m)
	}
	return out
}

// only returns the one record captured, failing the test otherwise.
func (l *eventLog) only(t *testing.T) map[string]any {
	t.Helper()
	recs := l.records(t)
	if len(recs) != 1 {
		t.Fatalf("got %d events, want 1: %v", len(recs), recs)
	}
	return recs[0]
}

// Attributes of each event as docs/TRACING.md lists them, besides time,
// level and msg.
var eventAttrs = map[string][]string{
	"app.add": {"op", "name", "size", "cid", "status", "stage", "err", "extract_ms", "store_ms", "dedup_ms",
		"embed_ms", "index_ms", "anchor_ms", "ms"},
	"app.search":  {"op", "chars", "threshold", "limit", "hits", "complete", "stage", "err", "embed_ms", "search_ms", "ms"},
	"app.preview": {"op", "cid", "err", "ms"},
	"app.open":    {"op", "cid", "err", "ms"},
}

// checkAttrs verifies that rec is the event msg with exactly its
// documented attributes.
func checkAttrs(t *testing.T, rec map[string]any, msg string) {
	t.Helper()
	if rec["msg"] != msg {
		t.Fatalf("event %v, want %s", rec["msg"], msg)
	}
	want := append([]string{"time", "level", "msg"}, eventAttrs[msg]...)
	got := slices.Sorted(maps.Keys(rec))
	slices.Sort(want)
	if !slices.Equal(got, want) {
		t.Errorf("%s attributes = %v, want %v", msg, got, want)
	}
}

var opPattern = regexp.MustCompile(`^[0-9a-f]{16}$`)

func newEventEnv(t *testing.T, edit func(*Config)) (*env, *eventLog) {
	t.Helper()
	events := &eventLog{}
	e := newEnv(t, func(c *Config) {
		c.Events = events.logger()
		if edit != nil {
			edit(c)
		}
	})
	return e, events
}

func TestAddEventIndexed(t *testing.T) {
	anchored := 0
	e, events := newEventEnv(t, func(c *Config) { c.Anchor = func(context.Context, string) { anchored++ } })
	ctx := oplog.With(context.Background(), "00000000000000a1")
	res := e.svc.Add(ctx, "notes.txt", strings.NewReader("the space shuttle"))

	rec := events.only(t)
	checkAttrs(t, rec, "app.add")
	if rec["op"] != "00000000000000a1" || rec["cid"] != res.CID || rec["status"] != "indexed" ||
		rec["stage"] != "done" || rec["err"] != "" || rec["name"] != "notes.txt" || rec["size"] != float64(17) {
		t.Errorf("app.add = %v", rec)
	}
	for _, k := range []string{"extract_ms", "store_ms", "dedup_ms", "embed_ms", "index_ms", "anchor_ms", "ms"} {
		if v, _ := rec[k].(float64); v < 0 {
			t.Errorf("%s = %v", k, rec[k])
		}
	}
	if anchored != 1 {
		t.Errorf("anchor called %d times", anchored)
	}
}

func TestAddEventDuplicateSkipsEmbedAndIndex(t *testing.T) {
	e, events := newEventEnv(t, nil)
	e.node.duplicate = true
	e.add(t, "copy.txt", "known content")
	rec := events.only(t)
	if rec["status"] != "duplicate" || rec["stage"] != "done" || rec["embed_ms"] != 0.0 || rec["index_ms"] != 0.0 ||
		rec["anchor_ms"] != 0.0 {
		t.Errorf("app.add of a duplicate = %v", rec)
	}
	if !opPattern.MatchString(rec["op"].(string)) {
		t.Errorf("an Add without an operation got op %v, want a new ID", rec["op"])
	}
}

func TestAddEventNamesTheFailedStage(t *testing.T) {
	boom := errors.New("boom")
	tests := []struct {
		stage   string
		file    string
		maxSize int64
		setup   func(*env)
	}{
		{stage: "read", file: "a.txt", maxSize: 3},
		{stage: "extract", file: "paper.pdf"},
		{stage: "model", file: "a.txt", setup: func(e *env) { e.emb.infoErr = boom }},
		{stage: "store", file: "a.txt", setup: func(e *env) { e.store.addErr = boom }},
		{stage: "dedup", file: "a.txt", setup: func(e *env) { e.node.dedupErr = boom }},
		{stage: "embed", file: "a.txt", setup: func(e *env) { e.emb.embedErr = boom }},
		{stage: "index", file: "a.txt", setup: func(e *env) { e.node.indexErr = boom }},
	}
	for _, tt := range tests {
		t.Run(tt.stage, func(t *testing.T) {
			e, events := newEventEnv(t, func(c *Config) { c.MaxFileSize = tt.maxSize })
			if tt.setup != nil {
				tt.setup(e)
			}
			res := e.add(t, tt.file, "some text")
			rec := events.only(t)
			checkAttrs(t, rec, "app.add")
			if rec["status"] != "failed" || rec["stage"] != tt.stage || rec["err"] != res.Error || res.Error == "" {
				t.Errorf("app.add = %v (result %+v)", rec, res)
			}
		})
	}
}

func TestSearchEvent(t *testing.T) {
	e, events := newEventEnv(t, nil)
	e.node.matches = e.node.matches[:0]
	ctx := oplog.With(context.Background(), "00000000000000b2")
	if _, err := e.svc.Search(ctx, SearchRequest{Text: "  héllo wörld ", Limit: 5}); err != nil {
		t.Fatal(err)
	}
	rec := events.only(t)
	checkAttrs(t, rec, "app.search")
	if rec["op"] != "00000000000000b2" || rec["chars"] != 11.0 || rec["threshold"] != 0.4 || rec["limit"] != 5.0 ||
		rec["hits"] != 0.0 || rec["complete"] != true || rec["stage"] != "done" || rec["err"] != "" {
		t.Errorf("app.search = %v", rec)
	}
	if strings.Contains(events.buf.String(), "llo") {
		t.Error("the query text was logged")
	}
}

func TestSearchEventNamesTheFailedStage(t *testing.T) {
	tests := []struct {
		stage string
		text  string
		setup func(*env)
	}{
		{stage: "validate", text: "   "},
		{stage: "model", text: "q", setup: func(e *env) { e.emb.info = embedding.ModelInfo{Model: "other", Dimension: 1} }},
		{stage: "embed", text: "q", setup: func(e *env) { e.emb.embedErr = errors.New("down") }},
		{stage: "search", text: "q", setup: func(e *env) { e.node.searchErr = errors.New("no peers") }},
	}
	for _, tt := range tests {
		t.Run(tt.stage, func(t *testing.T) {
			e, events := newEventEnv(t, nil)
			if tt.setup != nil {
				tt.setup(e)
			}
			_, err := e.svc.Search(context.Background(), SearchRequest{Text: tt.text})
			rec := events.only(t)
			checkAttrs(t, rec, "app.search")
			if err == nil || rec["stage"] != tt.stage || rec["err"] != err.Error() || rec["hits"] != 0.0 {
				t.Errorf("app.search = %v (err %v)", rec, err)
			}
		})
	}
}

func TestPreviewAndOpenEvents(t *testing.T) {
	e, events := newEventEnv(t, nil)
	res := e.add(t, "a.txt", "hello there")
	if _, err := e.svc.Preview(context.Background(), res.CID); err != nil {
		t.Fatal(err)
	}
	c, err := e.svc.Open(context.Background(), res.CID)
	if err != nil {
		t.Fatal(err)
	}
	c.Body.Close()
	missing := cidOf([]byte("never added"))
	if _, err := e.svc.Open(context.Background(), missing); !errors.Is(err, ErrNotFound) {
		t.Fatalf("Open of a missing CID = %v", err)
	}

	recs := events.records(t)[1:] // after the app.add
	if len(recs) != 3 {
		t.Fatalf("got %d events after the add, want 3: %v", len(recs), recs)
	}
	checkAttrs(t, recs[0], "app.preview")
	checkAttrs(t, recs[1], "app.open")
	checkAttrs(t, recs[2], "app.open")
	if recs[0]["cid"] != res.CID || recs[0]["err"] != "" || recs[1]["err"] != "" ||
		recs[2]["cid"] != missing || recs[2]["err"] == "" {
		t.Errorf("events = %v", recs)
	}
}
