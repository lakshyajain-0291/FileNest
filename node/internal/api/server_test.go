package api

import (
	"context"
	"errors"
	"fmt"
	"net"
	"slices"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	"google.golang.org/grpc/test/bufconn"
	"google.golang.org/protobuf/proto"

	nodev1 "github.com/lakshyajain-0291/FileNest/node/gen/filenest/api/node/v1"
	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
	"github.com/lakshyajain-0291/FileNest/node/internal/network"
	"github.com/lakshyajain-0291/FileNest/node/internal/overlay"
)

// fakeService is a Service whose behaviour each test supplies.
type fakeService struct {
	deduplicate func(ctx context.Context, cid string) (bool, error)
	index       func(ctx context.Context, cid string, embedding hierarchy.Vector) (hierarchy.Key, error)
	search      func(ctx context.Context, q overlay.Query) (overlay.SearchResult, error)
	status      overlay.Status
}

func (f *fakeService) Deduplicate(ctx context.Context, cid string) (bool, error) {
	return f.deduplicate(ctx, cid)
}

func (f *fakeService) Index(ctx context.Context, cid string, embedding hierarchy.Vector) (hierarchy.Key, error) {
	return f.index(ctx, cid, embedding)
}

func (f *fakeService) Search(ctx context.Context, q overlay.Query) (overlay.SearchResult, error) {
	return f.search(ctx, q)
}

func (f *fakeService) Status() overlay.Status { return f.status }

// newClient serves svc over an in-memory connection and returns a client.
func newClient(t *testing.T, svc Service, opts Options) nodev1.NodeServiceClient {
	t.Helper()
	lis := bufconn.Listen(1 << 20)
	srv := grpc.NewServer()
	nodev1.RegisterNodeServiceServer(srv, NewServer(svc, opts))
	go srv.Serve(lis)
	t.Cleanup(srv.Stop)

	conn, err := grpc.NewClient("passthrough:///bufconn",
		grpc.WithContextDialer(func(ctx context.Context, _ string) (net.Conn, error) {
			return lis.DialContext(ctx)
		}),
		grpc.WithTransportCredentials(insecure.NewCredentials()),
	)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { conn.Close() })
	return nodev1.NewNodeServiceClient(conn)
}

func TestDeduplicate(t *testing.T) {
	var gotCID string
	client := newClient(t, &fakeService{
		deduplicate: func(_ context.Context, cid string) (bool, error) {
			gotCID = cid
			return true, nil
		},
	}, Options{})

	resp, err := client.Deduplicate(t.Context(), &nodev1.DeduplicateRequest{Cid: "bafy-a"})
	if err != nil {
		t.Fatal(err)
	}
	if !resp.GetDuplicate() || gotCID != "bafy-a" {
		t.Errorf("duplicate = %v for cid %q, want true for %q", resp.GetDuplicate(), gotCID, "bafy-a")
	}
}

func TestIndex(t *testing.T) {
	embedding := []float32{0.6, -0.8, 0}
	leaf := hierarchy.DeriveKey(embedding, 3)
	var gotCID string
	var gotEmbedding hierarchy.Vector
	client := newClient(t, &fakeService{
		index: func(_ context.Context, cid string, e hierarchy.Vector) (hierarchy.Key, error) {
			gotCID, gotEmbedding = cid, e
			return leaf, nil
		},
	}, Options{})

	resp, err := client.Index(t.Context(), &nodev1.IndexRequest{Cid: "bafy-b", Embedding: embedding})
	if err != nil {
		t.Fatal(err)
	}
	if gotCID != "bafy-b" || !slices.Equal(gotEmbedding, hierarchy.Vector(embedding)) {
		t.Errorf("service got (%q, %v), want (%q, %v)", gotCID, gotEmbedding, "bafy-b", embedding)
	}
	if !slices.Equal(resp.GetLeafKey(), leaf[:]) {
		t.Errorf("leaf key = %x, want %x", resp.GetLeafKey(), leaf)
	}
}

func TestSearchConversion(t *testing.T) {
	threshold := 0.75
	cases := []struct {
		name   string
		req    *nodev1.SearchRequest
		want   overlay.Query
		result overlay.SearchResult
		resp   *nodev1.SearchResponse
	}{
		{
			name: "all fields",
			req: &nodev1.SearchRequest{
				Embedding: []float32{1, 0},
				Threshold: &threshold,
				Limit:     5,
				Shrink:    []float64{1, 0.5},
			},
			want: overlay.Query{
				Embedding: hierarchy.Vector{1, 0},
				Threshold: &threshold,
				Limit:     5,
				Shrink:    []float64{1, 0.5},
			},
			result: overlay.SearchResult{
				Matches: []overlay.Match{
					{CID: "bafy-1", Similarity: 0.9, Origins: []network.PeerID{"peer-a", "peer-b"}},
					{CID: "bafy-2", Similarity: 0.8, Origins: []network.PeerID{"peer-c"}},
				},
				Complete: true,
			},
			resp: &nodev1.SearchResponse{
				Results: []*nodev1.SearchResult{
					{Cid: "bafy-1", Similarity: 0.9, Origins: []string{"peer-a", "peer-b"}},
					{Cid: "bafy-2", Similarity: 0.8, Origins: []string{"peer-c"}},
				},
				Complete: true,
			},
		},
		{
			name: "defaults",
			req:  &nodev1.SearchRequest{Embedding: []float32{0, 1}},
			want: overlay.Query{Embedding: hierarchy.Vector{0, 1}},
			result: overlay.SearchResult{
				FailedBranches: 2,
			},
			resp: &nodev1.SearchResponse{FailedBranches: 2},
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			var got overlay.Query
			client := newClient(t, &fakeService{
				search: func(_ context.Context, q overlay.Query) (overlay.SearchResult, error) {
					got = q
					return c.result, nil
				},
			}, Options{})

			resp, err := client.Search(t.Context(), c.req)
			if err != nil {
				t.Fatal(err)
			}
			if !queryEqual(got, c.want) {
				t.Errorf("query = %+v, want %+v", got, c.want)
			}
			if !proto.Equal(resp, c.resp) {
				t.Errorf("response = %v, want %v", resp, c.resp)
			}
		})
	}
}

func queryEqual(a, b overlay.Query) bool {
	thresholdsEqual := (a.Threshold == nil) == (b.Threshold == nil) &&
		(a.Threshold == nil || *a.Threshold == *b.Threshold)
	// nil and empty Shrink differ: nil selects the node's default.
	return thresholdsEqual && slices.Equal(a.Embedding, b.Embedding) && a.Limit == b.Limit &&
		(a.Shrink == nil) == (b.Shrink == nil) && slices.Equal(a.Shrink, b.Shrink)
}

func TestGetStatus(t *testing.T) {
	client := newClient(t, &fakeService{
		status: overlay.Status{
			PeerID:         "peer-self",
			ConnectedPeers: 4,
			Parameters: overlay.Parameters{
				Model:       "test-model",
				Dimension:   384,
				Alpha:       []float64{1.2, 0.8, 0.4},
				Beta0:       0.4,
				Replication: 3,
				Shrink:      []float64{1, 1, 0.5},
			},
			RootVectors:   16,
			HostedNodes:   42,
			HostedEntries: 1000,
		},
	}, Options{})

	resp, err := client.GetStatus(t.Context(), &nodev1.GetStatusRequest{})
	if err != nil {
		t.Fatal(err)
	}
	want := &nodev1.GetStatusResponse{
		PeerId:         "peer-self",
		ConnectedPeers: 4,
		Parameters: &nodev1.Parameters{
			Model:       "test-model",
			Dimension:   384,
			MaxDepth:    3,
			Alpha:       []float64{1.2, 0.8, 0.4},
			Beta0:       0.4,
			Replication: 3,
			Shrink:      []float64{1, 1, 0.5},
		},
		RootVectors:   16,
		HostedNodes:   42,
		HostedEntries: 1000,
	}
	if !proto.Equal(resp, want) {
		t.Errorf("status = %v, want %v", resp, want)
	}
}

func TestErrorMapping(t *testing.T) {
	cases := []struct {
		err  error
		want codes.Code
	}{
		{fmt.Errorf("%w: empty cid", overlay.ErrInvalidArgument), codes.InvalidArgument},
		{fmt.Errorf("waiting for leaf: %w", context.DeadlineExceeded), codes.DeadlineExceeded},
		{context.Canceled, codes.Canceled},
		{errors.New("store corrupted"), codes.Internal},
	}
	for _, c := range cases {
		client := newClient(t, &fakeService{
			deduplicate: func(context.Context, string) (bool, error) { return false, c.err },
			index: func(context.Context, string, hierarchy.Vector) (hierarchy.Key, error) {
				return hierarchy.Key{}, c.err
			},
			search: func(context.Context, overlay.Query) (overlay.SearchResult, error) {
				return overlay.SearchResult{}, c.err
			},
		}, Options{})
		calls := map[string]func() error{
			"Deduplicate": func() error {
				_, err := client.Deduplicate(t.Context(), &nodev1.DeduplicateRequest{})
				return err
			},
			"Index": func() error {
				_, err := client.Index(t.Context(), &nodev1.IndexRequest{})
				return err
			},
			"Search": func() error {
				_, err := client.Search(t.Context(), &nodev1.SearchRequest{})
				return err
			},
		}
		for name, call := range calls {
			st := status.Convert(call())
			if st.Code() != c.want || st.Message() != c.err.Error() {
				t.Errorf("%s with %q: status (%v, %q), want (%v, %q)",
					name, c.err, st.Code(), st.Message(), c.want, c.err.Error())
			}
		}
	}
}

// partialSearch is a Service.Search that, like the engine, waits until its
// context is done and then returns what it has with Complete false and a
// nil error. It reports the deadline it ran under on the channel.
func partialSearch(deadlines chan<- time.Time) func(context.Context, overlay.Query) (overlay.SearchResult, error) {
	return func(ctx context.Context, _ overlay.Query) (overlay.SearchResult, error) {
		deadline, ok := ctx.Deadline()
		if !ok {
			return overlay.SearchResult{}, errors.New("search ran without a deadline")
		}
		deadlines <- deadline
		<-ctx.Done()
		return overlay.SearchResult{Matches: []overlay.Match{{CID: "bafy-partial", Similarity: 0.5}}}, nil
	}
}

var partialResponse = &nodev1.SearchResponse{
	Results: []*nodev1.SearchResult{{Cid: "bafy-partial", Similarity: 0.5}},
}

func TestSearchWithoutDeadlineUsesDefaultTimeout(t *testing.T) {
	const timeout = 100 * time.Millisecond
	deadlines := make(chan time.Time, 1)
	client := newClient(t, &fakeService{search: partialSearch(deadlines)}, Options{SearchTimeout: timeout})

	start := time.Now()
	resp, err := client.Search(t.Context(), &nodev1.SearchRequest{})
	end := time.Now()
	if err != nil {
		t.Fatal(err)
	}
	if !proto.Equal(resp, partialResponse) {
		t.Errorf("response = %v, want partial %v", resp, partialResponse)
	}
	if deadline := <-deadlines; deadline.Before(start.Add(timeout)) || deadline.After(end) {
		t.Errorf("search deadline %v after start, want %v", deadline.Sub(start), timeout)
	}
}

func TestSearchEndsBeforeCallerDeadline(t *testing.T) {
	deadlines := make(chan time.Time, 1)
	// A default timeout far below the caller's deadline shows that the
	// caller's deadline, not the default, bounds the search.
	client := newClient(t, &fakeService{search: partialSearch(deadlines)}, Options{SearchTimeout: time.Millisecond})

	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	callerDeadline, _ := ctx.Deadline()
	resp, err := client.Search(ctx, &nodev1.SearchRequest{})
	if err != nil {
		t.Fatalf("Search failed instead of returning a partial answer: %v", err)
	}
	if !proto.Equal(resp, partialResponse) {
		t.Errorf("response = %v, want partial %v", resp, partialResponse)
	}
	deadline := <-deadlines
	if !deadline.Before(callerDeadline) || deadline.Before(callerDeadline.Add(-maxSearchReserve)) {
		t.Errorf("search deadline %v before the caller's, want within (0, %v]",
			callerDeadline.Sub(deadline), maxSearchReserve)
	}
}

func TestSearchContext(t *testing.T) {
	s := NewServer(&fakeService{}, Options{SearchTimeout: time.Minute})

	t.Run("no caller deadline", func(t *testing.T) {
		before := time.Now()
		ctx, cancel := s.searchContext(t.Context())
		defer cancel()
		after := time.Now()
		deadline, ok := ctx.Deadline()
		if !ok || deadline.Before(before.Add(time.Minute)) || deadline.After(after.Add(time.Minute)) {
			t.Errorf("deadline = %v (set %v), want one minute from now", deadline, ok)
		}
	})

	cases := []struct {
		name             string
		remaining        time.Duration
		minimum, maximum time.Duration // bounds on the reserve
	}{
		// The reserve is a tenth of the remaining time ...
		{"proportional", time.Second, 90 * time.Millisecond, 100 * time.Millisecond},
		// ... capped for long deadlines.
		{"capped", time.Minute, maxSearchReserve, maxSearchReserve},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			parent, cancelParent := context.WithTimeout(t.Context(), c.remaining)
			defer cancelParent()
			callerDeadline, _ := parent.Deadline()
			ctx, cancel := s.searchContext(parent)
			defer cancel()
			deadline, _ := ctx.Deadline()
			if reserve := callerDeadline.Sub(deadline); reserve < c.minimum || reserve > c.maximum {
				t.Errorf("reserve = %v, want in [%v, %v]", reserve, c.minimum, c.maximum)
			}
		})
	}
}

func TestNewServerDefaultTimeout(t *testing.T) {
	if got := NewServer(&fakeService{}, Options{}).searchTimeout; got != DefaultSearchTimeout {
		t.Errorf("search timeout = %v, want %v", got, DefaultSearchTimeout)
	}
}
