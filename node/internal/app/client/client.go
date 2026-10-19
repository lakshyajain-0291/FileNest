// Package client is a typed client of a FileNest node's HTTP API
// (api/openapi/filenest-v1.yaml), used by the filenest CLI to talk to the
// local node or, as a thin client, to a node on another machine.
package client

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"mime/multipart"
	"net"
	"net/http"
	"net/url"
	"path"
	"strconv"
	"strings"

	"github.com/lakshyajain-0291/FileNest/node/internal/oplog"
)

// Client calls one node's HTTP API.
type Client struct {
	base  *url.URL
	token string
	http  *http.Client
}

// New returns a client of the node at baseURL (e.g. http://127.0.0.1:7080).
// token, if not empty, is sent as a bearer token; nodes require one from
// clients on other machines.
func New(baseURL, token string) (*Client, error) {
	u, err := url.Parse(baseURL)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return nil, fmt.Errorf("node address %q: want a URL like http://127.0.0.1:7080", baseURL)
	}
	u.Path = strings.TrimSuffix(u.Path, "/")
	u.RawQuery, u.Fragment = "", ""
	// No client-wide timeout: uploads and downloads may be large and slow;
	// callers bound calls with their context.
	return &Client{base: u, token: token, http: &http.Client{}}, nil
}

// URL is the node's base URL.
func (c *Client) URL() string { return c.base.String() }

// Error is an error response of the API.
type Error struct {
	StatusCode int
	// Code is the API's error code (invalid_argument, unauthenticated,
	// not_found, unsupported, unavailable, ...), empty if the response did
	// not carry one.
	Code    string
	Message string
	// Op is the request's operation ID in the node's event log
	// (docs/TRACING.md), empty if the node sent none.
	Op string
}

func (e *Error) Error() string {
	msg := e.Message
	if msg == "" {
		msg = http.StatusText(e.StatusCode)
	}
	return fmt.Sprintf("%s (HTTP %d)", msg, e.StatusCode)
}

// UnreachableError reports that no connection to the node could be made:
// it is not running, or the address is wrong.
type UnreachableError struct {
	URL string
	Err error
}

func (e *UnreachableError) Error() string { return fmt.Sprintf("cannot reach %s: %v", e.URL, e.Err) }
func (e *UnreachableError) Unwrap() error { return e.Err }

// Health of the node's dependencies.
type Health struct {
	Embedder string `json:"embedder"` // ok, unavailable or wrong-model
	IPFS     string `json:"ipfs"`     // ok or unavailable
}

// Status is the Status schema.
type Status struct {
	Version          string   `json:"version"`
	PeerID           string   `json:"peerId"`
	Network          string   `json:"network"`
	Addresses        []string `json:"addresses"`
	ConnectedPeers   int      `json:"connectedPeers"`
	Peers            []string `json:"peers"`
	Model            string   `json:"model"`
	Dimension        int      `json:"dimension"`
	MaxDepth         int      `json:"maxDepth"`
	Replication      int      `json:"replication"`
	DefaultThreshold float64  `json:"defaultThreshold"`
	RootVectors      int      `json:"rootVectors"`
	HostedNodes      int      `json:"hostedNodes"`
	HostedEntries    int      `json:"hostedEntries"`
	LibraryFiles     int      `json:"libraryFiles"`
	Health           Health   `json:"health"`
}

// AddResult is the AddResult schema.
type AddResult struct {
	Name   string `json:"name"`
	CID    string `json:"cid"`
	Size   int64  `json:"size"`
	Status string `json:"status"` // indexed, duplicate or failed
	Error  string `json:"error"`
}

// Hit is the Hit schema.
type Hit struct {
	CID        string   `json:"cid"`
	Similarity float64  `json:"similarity"`
	Origins    []string `json:"origins"`
	Name       string   `json:"name"`
}

// SearchResult is the SearchResult schema.
type SearchResult struct {
	Query     string  `json:"query"`
	Threshold float64 `json:"threshold"`
	Complete  bool    `json:"complete"`
	Hits      []Hit   `json:"hits"`
	TookMs    float64 `json:"tookMs"`
}

// Preview is the Preview schema.
type Preview struct {
	CID       string `json:"cid"`
	Name      string `json:"name"`
	Size      int64  `json:"size"`
	MediaType string `json:"mediaType"`
	Snippet   string `json:"snippet"`
}

// Status returns the node's status.
func (c *Client) Status(ctx context.Context) (Status, error) {
	var s Status
	return s, c.getJSON(ctx, "/api/v1/status", nil, &s)
}

// SearchRequest is a search; nil fields take the node's defaults (the
// network's threshold, 20 hits).
type SearchRequest struct {
	Text      string
	Threshold *float64
	Limit     *int
}

// Search runs a semantic search over the network.
func (c *Client) Search(ctx context.Context, req SearchRequest) (SearchResult, error) {
	q := url.Values{"q": {req.Text}}
	if req.Threshold != nil {
		q.Set("threshold", strconv.FormatFloat(*req.Threshold, 'g', -1, 64))
	}
	if req.Limit != nil {
		q.Set("limit", strconv.Itoa(*req.Limit))
	}
	var r SearchResult
	return r, c.getJSON(ctx, "/api/v1/search", q, &r)
}

// Preview describes the file with the given CID.
func (c *Client) Preview(ctx context.Context, cid string) (Preview, error) {
	var p Preview
	return p, c.getJSON(ctx, "/api/v1/files/"+url.PathEscape(cid)+"/preview", nil, &p)
}

// Upload is one file to add.
type Upload struct {
	// Name is the file's name; it decides how text is extracted and is
	// kept in the node's library.
	Name string
	Body io.Reader
}

// Add uploads files in one request and returns one result per file, in
// order. A file that fails is reported in its result; an error means the
// request as a whole failed (e.g. HTTP 413 when it is too large).
func (c *Client) Add(ctx context.Context, files []Upload) ([]AddResult, error) {
	pr, pw := io.Pipe()
	mw := multipart.NewWriter(pw)
	go func() {
		pw.CloseWithError(writeParts(mw, files))
	}()
	req, err := c.newRequest(ctx, http.MethodPost, "/api/v1/files", nil, pr)
	if err != nil {
		pr.Close()
		return nil, err
	}
	req.Header.Set("Content-Type", mw.FormDataContentType())
	resp, err := c.do(req)
	// Unblock the writer if the request ended before reading everything.
	pr.Close()
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	var out struct {
		Files []AddResult `json:"files"`
	}
	if err := decode(resp, &out); err != nil {
		return nil, err
	}
	if len(out.Files) != len(files) {
		return nil, fmt.Errorf("the node answered %d results for %d files", len(out.Files), len(files))
	}
	return out.Files, nil
}

func writeParts(mw *multipart.Writer, files []Upload) error {
	for _, f := range files {
		part, err := mw.CreateFormFile("file", f.Name)
		if err != nil {
			return err
		}
		if _, err := io.Copy(part, f.Body); err != nil {
			return fmt.Errorf("read %s: %w", f.Name, err)
		}
	}
	return mw.Close()
}

// Content is a file's bytes; the caller closes Body.
type Content struct {
	Body io.ReadCloser
	// Name is the file's name if the node knows it, else empty.
	Name string
	// Size is the length in bytes, -1 if unknown.
	Size int64
}

// Get fetches the file with the given CID.
func (c *Client) Get(ctx context.Context, cid string) (Content, error) {
	req, err := c.newRequest(ctx, http.MethodGet, "/api/v1/files/"+url.PathEscape(cid)+"/content",
		url.Values{"download": {"true"}}, nil)
	if err != nil {
		return Content{}, err
	}
	resp, err := c.do(req)
	if err != nil {
		return Content{}, err
	}
	if resp.StatusCode != http.StatusOK {
		defer resp.Body.Close()
		return Content{}, responseError(resp)
	}
	return Content{Body: resp.Body, Name: attachmentName(resp.Header.Get("Content-Disposition")),
		Size: resp.ContentLength}, nil
}

// Stop asks the node to shut down. It returns once the node has accepted,
// before the node has stopped. Only the node's own machine may ask: other
// clients get an *Error with status 401 or 403.
func (c *Client) Stop(ctx context.Context) error {
	req, err := c.newRequest(ctx, http.MethodPost, "/api/v1/node/stop", nil, nil)
	if err != nil {
		return err
	}
	resp, err := c.do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusAccepted {
		return responseError(resp)
	}
	return nil
}

// attachmentName is the file name of a Content-Disposition header reduced
// to its last path element, or "" if there is no safe one.
func attachmentName(header string) string {
	_, params, err := mime.ParseMediaType(header)
	if err != nil {
		return ""
	}
	name := path.Base(strings.ReplaceAll(params["filename"], `\`, "/"))
	if name == "." || name == "/" || name == ".." {
		return ""
	}
	return name
}

func (c *Client) getJSON(ctx context.Context, p string, q url.Values, v any) error {
	req, err := c.newRequest(ctx, http.MethodGet, p, q, nil)
	if err != nil {
		return err
	}
	resp, err := c.do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	return decode(resp, v)
}

func (c *Client) newRequest(ctx context.Context, method, p string, q url.Values, body io.Reader) (*http.Request, error) {
	// p is already escaped (see url.PathEscape at the callers).
	u := c.base.String() + p
	if len(q) > 0 {
		u += "?" + q.Encode()
	}
	req, err := http.NewRequestWithContext(ctx, method, u, body)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept", "application/json")
	if c.token != "" {
		req.Header.Set("Authorization", "Bearer "+c.token)
	}
	return req, nil
}

// do sends req, reporting a failure to connect as an UnreachableError.
func (c *Client) do(req *http.Request) (*http.Response, error) {
	resp, err := c.http.Do(req)
	if err != nil {
		if opErr, ok := errors.AsType[*net.OpError](err); ok && opErr.Op == "dial" {
			return nil, &UnreachableError{URL: c.URL(), Err: opErr.Err}
		}
		return nil, err
	}
	return resp, nil
}

// decode reads a JSON response into v, or the error it reports.
func decode(resp *http.Response, v any) error {
	if resp.StatusCode != http.StatusOK {
		return responseError(resp)
	}
	if err := json.NewDecoder(resp.Body).Decode(v); err != nil {
		return fmt.Errorf("malformed response from the node: %w", err)
	}
	return nil
}

// maxErrorBody bounds how much of an error response is read.
const maxErrorBody = 64 << 10

// responseError turns an error response into an *Error, using the API's
// Error schema when the body follows it.
func responseError(resp *http.Response) error {
	data, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBody))
	e := &Error{StatusCode: resp.StatusCode, Op: resp.Header.Get(oplog.Header)}
	var body struct {
		Error struct {
			Code    string `json:"code"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if json.Unmarshal(data, &body) == nil && body.Error.Message != "" {
		e.Code, e.Message = body.Error.Code, body.Error.Message
	} else {
		e.Message = strings.TrimSpace(string(data))
	}
	return e
}
