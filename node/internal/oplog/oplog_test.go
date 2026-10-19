package oplog

import (
	"bytes"
	"context"
	"encoding/json"
	"log/slog"
	"regexp"
	"testing"
)

func TestNewIsSixteenHexCharacters(t *testing.T) {
	re := regexp.MustCompile(`^[0-9a-f]{16}$`)
	a, b := New(), New()
	if !re.MatchString(a) || !re.MatchString(b) {
		t.Fatalf("IDs %q, %q are not 16 lowercase hex characters", a, b)
	}
	if a == b {
		t.Fatalf("two IDs are both %q", a)
	}
}

func TestWithFromEnsure(t *testing.T) {
	ctx := context.Background()
	if got := From(ctx); got != "" {
		t.Fatalf("From(background) = %q, want empty", got)
	}
	ctx = With(ctx, "0123456789abcdef")
	if got := From(ctx); got != "0123456789abcdef" {
		t.Fatalf("From = %q", got)
	}
	same, id := Ensure(ctx)
	if id != "0123456789abcdef" || same != ctx {
		t.Fatalf("Ensure replaced an existing ID: %q", id)
	}
	fresh, id := Ensure(context.Background())
	if id == "" || From(fresh) != id {
		t.Fatalf("Ensure on a context without ID gave %q, context carries %q", id, From(fresh))
	}
}

// records decodes the JSON lines in buf.
func records(t *testing.T, buf *bytes.Buffer) []map[string]any {
	t.Helper()
	var out []map[string]any
	for _, line := range bytes.Split(bytes.TrimSpace(buf.Bytes()), []byte("\n")) {
		var m map[string]any
		if err := json.Unmarshal(line, &m); err != nil {
			t.Fatalf("record %q: %v", line, err)
		}
		out = append(out, m)
	}
	return out
}

func TestHandlerStampsOperation(t *testing.T) {
	var buf bytes.Buffer
	log := slog.New(Handler(slog.NewJSONHandler(&buf, nil))).With("peer", "p1").WithGroup("g")
	log.InfoContext(With(context.Background(), "00000000000000aa"), "with.op", "k", 1)
	log.Info("without.op", "k", 2)

	recs := records(t, &buf)
	if len(recs) != 2 {
		t.Fatalf("got %d records, want 2", len(recs))
	}
	// Attributes added after WithGroup land in the group, op included; the
	// peer added before it stays at the top level.
	if recs[0]["peer"] != "p1" || recs[0]["g"].(map[string]any)[Key] != "00000000000000aa" {
		t.Errorf("record with an operation = %v", recs[0])
	}
	if _, ok := recs[1]["g"].(map[string]any)[Key]; ok {
		t.Errorf("record without an operation carries one: %v", recs[1])
	}
}

func TestHandlerKeepsLevelFilter(t *testing.T) {
	var buf bytes.Buffer
	log := slog.New(Handler(slog.NewJSONHandler(&buf, &slog.HandlerOptions{Level: slog.LevelWarn})))
	log.InfoContext(With(context.Background(), "00000000000000aa"), "dropped")
	if buf.Len() != 0 {
		t.Fatalf("an INFO record passed a WARN handler: %s", buf.String())
	}
}
