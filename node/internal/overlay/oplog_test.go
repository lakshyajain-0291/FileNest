package overlay

import (
	"context"
	"log/slog"
	"testing"

	"github.com/lakshyajain-0291/FileNest/node/internal/oplog"
)

// TestTraceRecordsCarryOperation checks the rule of
// docs/TRACING.md "Operation IDs": the records an origin emits on behalf
// of an operation carry its op (the context's, stamped by oplog.Handler as
// filenest start sets it up); no other record does.
func TestTraceRecordsCarryOperation(t *testing.T) {
	const peers = 6
	corp := newCorpus(17, peers, 4, 2)
	logs := make([]*traceLog, peers)
	c := newClusterWith(t, peers, testConfig(corp.roots, 2), func(i int, cfg *Config) {
		logs[i] = &traceLog{}
		cfg.Trace = slog.New(oplog.Handler(slog.NewJSONHandler(logs[i], nil)))
	})

	it := corp.add(1, []int{0})[0]
	ctx, cancel := context.WithTimeout(oplog.With(t.Context(), "00000000000000c1"), patience)
	defer cancel()
	if _, err := c.nodes[it.origin].Index(ctx, it.cid, it.vec); err != nil {
		t.Fatal(err)
	}
	c.waitSettled(t)
	if _, err := c.nodes[1].Deduplicate(oplog.With(ctx, "00000000000000c2"), it.cid); err != nil {
		t.Fatal(err)
	}
	theta := 0.0
	if _, err := c.nodes[2].Search(oplog.With(ctx, "00000000000000c3"), Query{Embedding: it.vec, Threshold: &theta}); err != nil {
		t.Fatal(err)
	}

	// Which events each operation's own peer must have stamped.
	want := map[string]struct {
		peer   int
		events []string
	}{
		"00000000000000c1": {it.origin, []string{"index.begin", "index.done"}},
		"00000000000000c2": {1, []string{"dedup.check"}},
		"00000000000000c3": {2, []string{"query.begin", "query.done"}},
	}
	got := map[string]map[string]bool{}
	for i, l := range logs {
		for _, r := range l.records(t) {
			op := r.str(oplog.Key)
			if op == "" {
				continue
			}
			w, ok := want[op]
			if !ok || w.peer != i {
				t.Errorf("peer %d stamped %s with operation %q", i, r.str("msg"), op)
				continue
			}
			if got[op] == nil {
				got[op] = map[string]bool{}
			}
			got[op][r.str("msg")] = true
		}
	}
	for op, w := range want {
		for _, ev := range w.events {
			if !got[op][ev] {
				t.Errorf("operation %s: no %s stamped at peer %d (stamped: %v)", op, ev, w.peer, got[op])
			}
		}
	}
}
