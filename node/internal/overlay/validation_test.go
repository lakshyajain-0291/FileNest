package overlay

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"
	"time"

	"google.golang.org/protobuf/proto"

	wirev1 "github.com/lakshyajain-0291/FileNest/node/gen/filenest/api/wire/v1"
	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
	"github.com/lakshyajain-0291/FileNest/node/internal/network"
	"github.com/lakshyajain-0291/FileNest/node/internal/network/memnet"
)

func TestConfigValidation(t *testing.T) {
	peer := memnet.NewHub().Join()
	t.Cleanup(func() { _ = peer.Close() })
	nan := math.NaN()
	cases := map[string]func(*Config){
		"zero dimension":        func(c *Config) { c.Dimension = 0 },
		"no schedule":           func(c *Config) { c.Schedule = hierarchy.Schedule{} },
		"zero replication":      func(c *Config) { c.Replication = 0 },
		"read weights length":   func(c *Config) { c.ReadWeights = []float64{1} },
		"negative read weight":  func(c *Config) { c.ReadWeights = []float64{1, -1} },
		"NaN read weight":       func(c *Config) { c.ReadWeights = []float64{nan, 1} },
		"zero read weights":     func(c *Config) { c.ReadWeights = []float64{0, 0} },
		"shrink length":         func(c *Config) { c.Shrink = []float64{1, 1} },
		"shrink above 1":        func(c *Config) { c.Shrink = []float64{1, 1.5, 1} },
		"negative shrink":       func(c *Config) { c.Shrink = []float64{1, -0.5, 1} },
		"NaN shrink":            func(c *Config) { c.Shrink = []float64{1, nan, 1} },
		"root dimension":        func(c *Config) { c.Roots[0].Vector = hierarchy.Vector{1, 0} },
		"NaN root":              func(c *Config) { c.Roots[0].Vector[3] = float32(nan) },
		"zero root":             func(c *Config) { c.Roots[0].Vector = make(hierarchy.Vector, testDim) },
		"root radius":           func(c *Config) { c.Roots[0].Radius = 0.1 },
		"duplicate root":        func(c *Config) { c.Roots = append(c.Roots, c.Roots[0]) },
		"negative ack timeout":  func(c *Config) { c.AckTimeout = -time.Second },
		"negative gossip delay": func(c *Config) { c.RootPublishInterval = -time.Second },
	}
	for name, mutate := range cases {
		cfg := testConfig(newCorpus(6, 1, 2, 1).roots, 2)
		mutate(&cfg)
		if _, err := New(peer, cfg); !errors.Is(err, ErrInvalidArgument) {
			t.Errorf("%s: New error = %v, want ErrInvalidArgument", name, err)
		}
	}
	if _, err := New(nil, testConfig(nil, 1)); !errors.Is(err, ErrInvalidArgument) {
		t.Errorf("nil network: New error = %v, want ErrInvalidArgument", err)
	}
}

func TestConfigDefaults(t *testing.T) {
	peer := memnet.NewHub().Join()
	t.Cleanup(func() { _ = peer.Close() })
	cfg := testConfig(newCorpus(6, 1, 2, 1).roots, 2)
	cfg.AckTimeout, cfg.RootPublishInterval, cfg.Logger = 0, 0, nil
	n, err := New(peer, cfg)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if n.cfg.AckTimeout != 2*time.Second || n.cfg.RootPublishInterval != 2*time.Second || n.log == nil {
		t.Errorf("defaults: ack %v, publish %v, logger %v", n.cfg.AckTimeout, n.cfg.RootPublishInterval, n.log)
	}
	if !slices.Equal(n.cfg.ReadWeights, []float64{1, 1}) {
		t.Errorf("default read weights %v, want uniform", n.cfg.ReadWeights)
	}
	st := n.Status()
	want := Parameters{
		Model: "test-model", Dimension: testDim, Alpha: cfg.Schedule.Alphas(), Beta0: testBeta0,
		Replication: 2, Shrink: []float64{1, 1, 1},
	}
	if st.Parameters.Model != want.Model || st.Parameters.Dimension != want.Dimension ||
		!slices.Equal(st.Parameters.Alpha, want.Alpha) || st.Parameters.Beta0 != want.Beta0 ||
		st.Parameters.Replication != want.Replication || !slices.Equal(st.Parameters.Shrink, want.Shrink) {
		t.Errorf("Parameters = %+v, want %+v", st.Parameters, want)
	}
	if st.PeerID != peer.Self() || st.RootVectors != 2 || st.HostedNodes != 0 || st.HostedEntries != 0 {
		t.Errorf("Status = %+v", st)
	}
}

func TestArgumentValidation(t *testing.T) {
	corp := newCorpus(7, 1, 2, 1)
	n := newCluster(t, 1, testConfig(corp.roots, 1)).nodes[0]
	ctx := t.Context()
	good := randomUnit(corp.r, testDim)
	nan := slices.Clone(good)
	nan[0] = float32(math.NaN())
	inf := slices.Clone(good)
	inf[1] = float32(math.Inf(1))
	zero := make(hierarchy.Vector, testDim)
	ptr := func(x float64) *float64 { return &x }

	indexCases := map[string]struct {
		cid string
		e   hierarchy.Vector
	}{
		"empty CID":     {"", good},
		"non-UTF-8 CID": {"\xff", good},
		"dimension":     {"cid", good[:5]},
		"NaN":           {"cid", nan},
		"Inf":           {"cid", inf},
		"zero vector":   {"cid", zero},
	}
	for name, c := range indexCases {
		if _, err := n.Index(ctx, c.cid, c.e); !errors.Is(err, ErrInvalidArgument) {
			t.Errorf("Index %s: error = %v, want ErrInvalidArgument", name, err)
		}
	}

	searchCases := map[string]Query{
		"dimension":       {Embedding: good[:3]},
		"NaN embedding":   {Embedding: nan},
		"zero embedding":  {Embedding: zero},
		"threshold > 1":   {Embedding: good, Threshold: ptr(1.5)},
		"threshold < -1":  {Embedding: good, Threshold: ptr(-1.01)},
		"NaN threshold":   {Embedding: good, Threshold: ptr(math.NaN())},
		"shrink length":   {Embedding: good, Shrink: []float64{1, 1}},
		"shrink below 0":  {Embedding: good, Shrink: []float64{1, -0.1, 1}},
		"shrink above 1":  {Embedding: good, Shrink: []float64{1, 1, 1.1}},
		"NaN shrink":      {Embedding: good, Shrink: []float64{math.NaN(), 1, 1}},
		"negative limit":  {Embedding: good, Limit: -1},
		"no embedding":    {},
		"shrink too long": {Embedding: good, Shrink: []float64{1, 1, 1, 1}},
	}
	for name, q := range searchCases {
		if _, err := n.Search(ctx, q); !errors.Is(err, ErrInvalidArgument) {
			t.Errorf("Search %s: error = %v, want ErrInvalidArgument", name, err)
		}
	}

	for _, cid := range []string{"", "\xff"} {
		if _, err := n.Deduplicate(ctx, cid); !errors.Is(err, ErrInvalidArgument) {
			t.Errorf("Deduplicate(%q): error = %v, want ErrInvalidArgument", cid, err)
		}
	}
}

// TestHandlersRejectMalformedMessages sends hostile requests to a peer: each
// is refused and leaves its state untouched.
func TestHandlersRejectMalformedMessages(t *testing.T) {
	corp := newCorpus(8, 2, 2, 1)
	c := newCluster(t, 2, testConfig(corp.roots, 1))
	target, sender := c.nodes[0], c.peers[1]
	e := randomUnit(corp.r, testDim)
	other := randomUnit(corp.r, testDim)
	key := hierarchy.DeriveKey(e, 1)
	state := func(k hierarchy.Key, d int, v hierarchy.Vector) *wirev1.NodeState {
		return wireState(ref{key: k, depth: d}, hierarchy.NewCentroid(v))
	}
	queryID := make([]byte, 16)

	cases := []struct {
		name  string
		proto network.Protocol
		msg   proto.Message
	}{
		{"create with a forged key", ProtoIndex, &wirev1.IndexRequest{
			Cid: "x", Embedding: e, Origin: "o", Target: state(hierarchy.DeriveKey(other, 1), 1, e), Create: true}},
		{"index embedding of wrong dimension", ProtoIndex, &wirev1.IndexRequest{
			Cid: "x", Embedding: e[:4], Origin: "o", Target: state(key, 1, e), Create: true}},
		{"index at depth 0", ProtoIndex, &wirev1.IndexRequest{
			Cid: "x", Embedding: e, Origin: "o", Target: state(key, 0, e)}},
		{"index without origin", ProtoIndex, &wirev1.IndexRequest{
			Cid: "x", Embedding: e, Target: state(key, 1, e), Create: true}},
		{"query credit above 1", ProtoQuery, &wirev1.QueryRequest{
			QueryId: queryID, Client: "c", Embedding: e, MatchRadius: 0.1, Target: wireRef(ref{key: key, depth: 1}), Credit: "3/2"}},
		{"query radius above pi", ProtoQuery, &wirev1.QueryRequest{
			QueryId: queryID, Client: "c", Embedding: e, MatchRadius: 4, Target: wireRef(ref{key: key, depth: 1}), Credit: "1"}},
		{"query id too short", ProtoQuery, &wirev1.QueryRequest{
			QueryId: queryID[:3], Client: "c", Embedding: e, MatchRadius: 0.1, Target: wireRef(ref{key: key, depth: 1}), Credit: "1"}},
		{"result with malformed credit", ProtoResult, &wirev1.QueryResult{QueryId: queryID, Credit: "abc"}},
		{"result with similarity above 1", ProtoResult, &wirev1.QueryResult{
			QueryId: queryID, Credit: "1", Matches: []*wirev1.Match{{Cid: "x", Similarity: 2}}}},
		{"sync child two depths down", ProtoSync, &wirev1.SyncRequest{
			Node: state(key, 1, e), Change: &wirev1.SyncRequest_Child{Child: state(key, 3, e)}}},
		{"sync entry at a routing node", ProtoSync, &wirev1.SyncRequest{
			Node:   state(key, 1, e),
			Change: &wirev1.SyncRequest_Entry{Entry: &wirev1.Entry{Cid: "x", Embedding: e, Origins: []string{"o"}}}}},
		{"origin at an unknown leaf", ProtoOrigin, &wirev1.AddOriginRequest{
			Leaf: wireRef(ref{key: key, depth: testDepth}), Cid: "x", Origin: "o"}},
		{"dedup record for a routing node", ProtoDedupPut, &wirev1.DedupPutRequest{Record: &wirev1.DedupRecord{
			Cid: "x", Leaf: wireRef(ref{key: key, depth: 1}), FirstOrigin: "o"}}},
		{"indexed notice for a routing node", ProtoIndexed, &wirev1.IndexedNotice{
			Cid: "x", Leaf: wireRef(ref{key: key, depth: 2})}},
	}
	for _, tc := range cases {
		payload, err := proto.Marshal(tc.msg)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		_, err = sender.Request(t.Context(), target.net.Self(), tc.proto, payload)
		var remote *network.RemoteError
		if !errors.As(err, &remote) {
			t.Errorf("%s: error = %v, want a remote error", tc.name, err)
		}
	}
	for p := range target.handlers() {
		if _, err := sender.Request(t.Context(), target.net.Self(), p, []byte{0xff}); err == nil {
			t.Errorf("%s accepted a payload that is not protobuf", p)
		}
	}
	if st := target.Status(); st.HostedNodes != 0 {
		t.Errorf("rejected requests created %d nodes", st.HostedNodes)
	}
}

func TestLifecycle(t *testing.T) {
	corp := newCorpus(9, 2, 2, 1)
	cfg := testConfig(corp.roots, 1)
	hub := memnet.NewHub()
	peer := hub.Join()
	t.Cleanup(func() { _ = peer.Close() })
	n, err := New(peer, cfg)
	if err != nil {
		t.Fatal(err)
	}
	e := randomUnit(corp.r, testDim)
	if _, err := n.Index(t.Context(), "x", e); !errors.Is(err, errNotRunning) {
		t.Errorf("Index before Start: error = %v, want errNotRunning", err)
	}
	if err := n.Start(t.Context()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	if err := n.Start(t.Context()); err == nil {
		t.Error("second Start succeeded")
	}
	ctx, cancel := context.WithTimeout(t.Context(), patience)
	defer cancel()
	if _, err := n.Index(ctx, "x", e); err != nil {
		t.Fatalf("Index: %v", err)
	}
	// Joins only now so that it was in no replica set while indexing.
	other := hub.Join()
	t.Cleanup(func() { _ = other.Close() })
	if err := n.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := n.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if _, err := other.Request(t.Context(), peer.Self(), ProtoRootView, nil); !errors.Is(err, network.ErrNoHandler) {
		t.Errorf("request after Close: error = %v, want ErrNoHandler", err)
	}
	if _, err := n.Search(t.Context(), Query{Embedding: e}); !errors.Is(err, errNotRunning) {
		t.Errorf("Search after Close: error = %v, want errNotRunning", err)
	}
	if st := n.Status(); st.HostedEntries != 1 {
		t.Errorf("HostedEntries = %d, want 1", st.HostedEntries)
	}
}
