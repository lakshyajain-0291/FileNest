package embedding

import (
	"context"
	"net"
	"slices"
	"strings"
	"sync"
	"testing"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/grpc/test/bufconn"

	embedderv1 "github.com/lakshyajain-0291/FileNest/node/gen/filenest/api/embedder/v1"
	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
)

// fakeEmbedder records the kinds and texts it is asked to embed and answers
// with embed's result.
type fakeEmbedder struct {
	embedderv1.UnimplementedEmbedderServiceServer

	mu    sync.Mutex
	kinds []embedderv1.InputKind
	texts []string
	embed func(*embedderv1.EmbedRequest) (*embedderv1.EmbedResponse, error)
}

func (f *fakeEmbedder) Embed(_ context.Context, req *embedderv1.EmbedRequest) (*embedderv1.EmbedResponse, error) {
	f.mu.Lock()
	f.kinds = append(f.kinds, req.GetKind())
	for _, in := range req.GetInputs() {
		f.texts = append(f.texts, in.GetText())
	}
	f.mu.Unlock()
	return f.embed(req)
}

func (f *fakeEmbedder) GetModelInfo(context.Context, *embedderv1.GetModelInfoRequest) (*embedderv1.GetModelInfoResponse, error) {
	return &embedderv1.GetModelInfoResponse{Model: "test/model", Dimension: 3, Modalities: []string{"text"}}, nil
}

// connect serves srv over an in-memory connection and returns a client.
func connect(t *testing.T, srv embedderv1.EmbedderServiceServer) *Client {
	t.Helper()
	lis := bufconn.Listen(1 << 20)
	s := grpc.NewServer()
	embedderv1.RegisterEmbedderServiceServer(s, srv)
	go s.Serve(lis)
	t.Cleanup(s.Stop)
	c, err := dial("passthrough:///bufconn", grpc.WithContextDialer(func(ctx context.Context, _ string) (net.Conn, error) {
		return lis.DialContext(ctx)
	}))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	return c
}

func vector(values ...float32) *embedderv1.EmbedResponse {
	return &embedderv1.EmbedResponse{Embeddings: []*embedderv1.Embedding{{Values: values}}}
}

func TestEmbedKinds(t *testing.T) {
	srv := &fakeEmbedder{embed: func(*embedderv1.EmbedRequest) (*embedderv1.EmbedResponse, error) {
		return vector(1, 0, 0), nil
	}}
	c := connect(t, srv)
	ctx := context.Background()

	doc, err := c.EmbedDocument(ctx, "a document")
	if err != nil || !slices.Equal(doc, hierarchy.Vector{1, 0, 0}) {
		t.Fatalf("EmbedDocument = %v, %v", doc, err)
	}
	if _, err := c.EmbedQuery(ctx, "a query"); err != nil {
		t.Fatalf("EmbedQuery: %v", err)
	}
	wantKinds := []embedderv1.InputKind{embedderv1.InputKind_INPUT_KIND_DOCUMENT, embedderv1.InputKind_INPUT_KIND_QUERY}
	if !slices.Equal(srv.kinds, wantKinds) || !slices.Equal(srv.texts, []string{"a document", "a query"}) {
		t.Fatalf("service received kinds %v texts %q", srv.kinds, srv.texts)
	}
}

func TestModelInfo(t *testing.T) {
	c := connect(t, &fakeEmbedder{})
	info, err := c.ModelInfo(context.Background())
	if err != nil || info != (ModelInfo{Model: "test/model", Dimension: 3}) {
		t.Fatalf("ModelInfo = %+v, %v", info, err)
	}
}

func TestEmbedErrors(t *testing.T) {
	tests := []struct {
		name string
		resp *embedderv1.EmbedResponse
		err  error
		want string
	}{
		{"service error", nil, status.Error(codes.ResourceExhausted, "out of GPU memory"), "out of GPU memory"},
		{"no embedding", &embedderv1.EmbedResponse{}, nil, "malformed response"},
		{"empty embedding", vector(), nil, "malformed response"},
		{"two embeddings", &embedderv1.EmbedResponse{Embeddings: []*embedderv1.Embedding{{Values: []float32{1}}, {Values: []float32{1}}}}, nil, "malformed response"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := connect(t, &fakeEmbedder{embed: func(*embedderv1.EmbedRequest) (*embedderv1.EmbedResponse, error) {
				return tt.resp, tt.err
			}})
			_, err := c.EmbedDocument(context.Background(), "x")
			if err == nil || !strings.Contains(err.Error(), tt.want) || !strings.Contains(err.Error(), "bufconn") {
				t.Fatalf("error = %v, want one naming the service and containing %q", err, tt.want)
			}
		})
	}
}

func TestDialDoesNotConnect(t *testing.T) {
	// Nothing listens on port 1; Dial still succeeds and calls fail.
	c, err := Dial("127.0.0.1:1")
	if err != nil {
		t.Fatalf("Dial: %v", err)
	}
	defer c.Close()
	if _, err := c.ModelInfo(context.Background()); err == nil || !strings.Contains(err.Error(), "127.0.0.1:1") {
		t.Fatalf("ModelInfo error = %v, want unavailable", err)
	}
}
