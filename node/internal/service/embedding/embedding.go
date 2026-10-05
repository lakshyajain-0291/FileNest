// Package embedding is FileNest's client of the embedding service, the
// function E that maps content and queries into the network's vector space
// (paper Section 4.1), served over gRPC (embedder.v1).
package embedding

import (
	"context"
	"fmt"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"

	embedderv1 "github.com/lakshyajain-0291/FileNest/node/gen/filenest/api/embedder/v1"
	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
)

// maxMessageBytes bounds gRPC messages both ways. A document of the largest
// file FileNest accepts (64 MiB) fits; gRPC's default of 4 MiB would not.
const maxMessageBytes = 64 << 20

// ModelInfo describes the model the embedding service serves.
type ModelInfo struct {
	Model     string
	Dimension int
}

// Client is a client of the embedding service. It is safe for concurrent
// use.
type Client struct {
	addr string
	conn *grpc.ClientConn
	rpc  embedderv1.EmbedderServiceClient
}

// Dial returns a client of the embedding service at addr (host:port). It
// does not connect: the connection is made by the first call, and again
// after failures, so a service that starts later is picked up.
func Dial(addr string) (*Client, error) {
	return dial(addr)
}

// dial is Dial with extra options (tests dial in-memory servers).
func dial(target string, opts ...grpc.DialOption) (*Client, error) {
	opts = append([]grpc.DialOption{
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithDefaultCallOptions(
			grpc.MaxCallRecvMsgSize(maxMessageBytes),
			grpc.MaxCallSendMsgSize(maxMessageBytes),
		),
	}, opts...)
	conn, err := grpc.NewClient(target, opts...)
	if err != nil {
		return nil, fmt.Errorf("embedding service at %s: %w", target, err)
	}
	return &Client{addr: target, conn: conn, rpc: embedderv1.NewEmbedderServiceClient(conn)}, nil
}

// Close closes the connection.
func (c *Client) Close() error {
	return c.conn.Close()
}

// ModelInfo describes the served model.
func (c *Client) ModelInfo(ctx context.Context) (ModelInfo, error) {
	resp, err := c.rpc.GetModelInfo(ctx, &embedderv1.GetModelInfoRequest{})
	if err != nil {
		return ModelInfo{}, c.fail(err)
	}
	return ModelInfo{Model: resp.GetModel(), Dimension: int(resp.GetDimension())}, nil
}

// EmbedDocument returns E(f) for the text of content being indexed.
func (c *Client) EmbedDocument(ctx context.Context, text string) (hierarchy.Vector, error) {
	return c.embed(ctx, embedderv1.InputKind_INPUT_KIND_DOCUMENT, text)
}

// EmbedQuery returns E(q) for a search query. Asymmetric retrieval models
// encode queries differently from documents.
func (c *Client) EmbedQuery(ctx context.Context, text string) (hierarchy.Vector, error) {
	return c.embed(ctx, embedderv1.InputKind_INPUT_KIND_QUERY, text)
}

func (c *Client) embed(ctx context.Context, kind embedderv1.InputKind, text string) (hierarchy.Vector, error) {
	resp, err := c.rpc.Embed(ctx, &embedderv1.EmbedRequest{
		Kind:   kind,
		Inputs: []*embedderv1.Content{{Data: &embedderv1.Content_Text{Text: text}}},
	})
	if err != nil {
		return nil, c.fail(err)
	}
	embeddings := resp.GetEmbeddings()
	if len(embeddings) != 1 || len(embeddings[0].GetValues()) == 0 {
		return nil, fmt.Errorf("embedding service at %s: malformed response: %d embeddings, want one non-empty",
			c.addr, len(embeddings))
	}
	return hierarchy.Vector(embeddings[0].GetValues()), nil
}

// fail turns a gRPC error into a message for people.
func (c *Client) fail(err error) error {
	st := status.Convert(err)
	return fmt.Errorf("embedding service at %s: %s (%s)", c.addr, st.Message(), st.Code())
}
