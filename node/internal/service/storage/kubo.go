// Package storage is FileNest's client of the content-addressed store (the
// storage layer of paper Section 4.1, CID(f)): the RPC API of an IPFS Kubo
// daemon. FileNest indexes CIDs only; the bytes live in IPFS and are fetched
// from it by CID.
//
// The client uses four RPC commands of Kubo v0.43 (core/commands in the
// Kubo source): add, cat, files/stat and version. Kubo's RPC accepts POST
// only, answers errors before the body with a non-200 status and a JSON
// body {"Message": ...}, and reports an error that occurs while a body is
// streamed in the X-Stream-Error trailer.
package storage

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"
)

// ErrNotFound is wrapped by the errors of Cat and Size when IPFS did not
// find the content within the lookup timeout.
var ErrNotFound = errors.New("not found in IPFS")

// streamErrorTrailer is the trailer in which Kubo reports an error that
// occurred after it started streaming a response body.
const streamErrorTrailer = "X-Stream-Error"

// Client is a client of a Kubo RPC API. It is safe for concurrent use.
type Client struct {
	api    string
	http   *http.Client
	lookup time.Duration
}

// New returns a client of the Kubo RPC API at apiURL, e.g.
// http://127.0.0.1:5001. Kubo looks for content it does not hold in the
// network for as long as the request lasts, which for content nobody holds
// is forever; lookupTimeout bounds that search in Cat and Size, which then
// fail with ErrNotFound.
func New(apiURL string, lookupTimeout time.Duration) *Client {
	transport := http.DefaultTransport.(*http.Transport).Clone()
	return &Client{
		api:    strings.TrimSuffix(apiURL, "/"),
		http:   &http.Client{Transport: transport},
		lookup: lookupTimeout,
	}
}

// Close releases idle connections.
func (c *Client) Close() {
	c.http.CloseIdleConnections()
}

// Add stores content in IPFS, pinned, and returns its CID: POST
// /api/v0/add?cid-version=1 with the content as the multipart file "file".
// CIDv1 also selects raw leaves, so a file that fits in one chunk is a
// single raw block. The content is streamed to Kubo, not buffered.
func (c *Client) Add(ctx context.Context, content io.Reader) (string, error) {
	body, w := io.Pipe()
	form := multipart.NewWriter(w)
	go func() {
		// The part's file name does not affect the CID; FileNest keeps
		// names in its library.
		part, err := form.CreateFormFile("file", "file")
		if err == nil {
			_, err = io.Copy(part, content)
		}
		if err == nil {
			err = form.Close()
		}
		w.CloseWithError(err)
	}()
	// Closing the pipe ends the writer if Kubo answered before reading the
	// whole request.
	defer body.Close()

	resp, err := c.post(ctx, "add", url.Values{"cid-version": {"1"}}, body, form.FormDataContentType())
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	// The response is a stream of JSON objects: progress objects (when
	// requested) carry no Hash; the last object with a Hash names the CID.
	var cid string
	dec := json.NewDecoder(resp.Body)
	for {
		var event struct{ Hash string }
		if err := dec.Decode(&event); errors.Is(err, io.EOF) {
			break
		} else if err != nil {
			return "", c.errorf("add: reading the response: %v", err)
		}
		if event.Hash != "" {
			cid = event.Hash
		}
	}
	if msg := resp.Trailer.Get(streamErrorTrailer); msg != "" {
		return "", c.errorf("add: %s", msg)
	}
	if cid == "" {
		return "", c.errorf("add: the response names no CID")
	}
	return cid, nil
}

// Cat streams the content with cid: POST /api/v0/cat?arg=<cid>, at most
// limit bytes if limit > 0. The lookup timeout bounds the wait for the
// response, which Kubo starts once it has found the content's root; reading
// the body is bounded by ctx only. The caller closes the reader.
func (c *Client) Cat(ctx context.Context, cid string, limit int64) (io.ReadCloser, error) {
	args := url.Values{"arg": {cid}}
	if limit > 0 {
		args.Set("length", strconv.FormatInt(limit, 10))
	}
	ctx, cancel := context.WithCancel(ctx)
	timer := time.AfterFunc(c.lookup, cancel)
	resp, err := c.post(ctx, "cat", args, nil, "")
	if !timer.Stop() {
		if err == nil {
			resp.Body.Close()
		}
		cancel()
		return nil, c.notFound(cid)
	}
	if err != nil {
		cancel()
		return nil, err
	}
	return &stream{resp: resp, cancel: cancel, client: c}, nil
}

// Size returns the size in bytes of the file with cid: POST
// /api/v0/files/stat?arg=/ipfs/<cid>. Its Size is the UnixFS file size,
// for raw blocks (small CIDv1 files) as for dag-pb files. It needs only
// the root block, so it is bounded by the lookup timeout.
func (c *Client) Size(ctx context.Context, cid string) (int64, error) {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	timer := time.AfterFunc(c.lookup, cancel)
	size, err := c.size(ctx, cid)
	if !timer.Stop() {
		return 0, c.notFound(cid)
	}
	return size, err
}

func (c *Client) size(ctx context.Context, cid string) (int64, error) {
	resp, err := c.post(ctx, "files/stat", url.Values{"arg": {"/ipfs/" + cid}}, nil, "")
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	var stat struct{ Size int64 }
	if err := json.NewDecoder(resp.Body).Decode(&stat); err != nil {
		return 0, c.errorf("files/stat: reading the response: %v", err)
	}
	return stat.Size, nil
}

// Health reports whether the RPC API answers: POST /api/v0/version.
func (c *Client) Health(ctx context.Context) error {
	resp, err := c.post(ctx, "version", nil, nil, "")
	if err != nil {
		return err
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	return resp.Body.Close()
}

// post calls the RPC command cmd and returns its response if the status is
// 200; otherwise the error carries Kubo's message.
func (c *Client) post(ctx context.Context, cmd string, args url.Values, body io.Reader, contentType string) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.api+"/api/v0/"+cmd+"?"+args.Encode(), body)
	if err != nil {
		return nil, c.errorf("%s: %v", cmd, err)
	}
	if contentType != "" {
		req.Header.Set("Content-Type", contentType)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return nil, c.errorf("%s: %v", cmd, err)
	}
	if resp.StatusCode != http.StatusOK {
		defer resp.Body.Close()
		return nil, c.errorf("%s: %s", cmd, errorMessage(resp))
	}
	return resp, nil
}

// errorMessage extracts the message of a Kubo error response.
func errorMessage(resp *http.Response) string {
	data, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<10))
	var e struct{ Message string }
	if json.Unmarshal(data, &e) == nil && e.Message != "" {
		return e.Message
	}
	if text := strings.TrimSpace(string(data)); text != "" {
		return text
	}
	return resp.Status
}

func (c *Client) errorf(format string, args ...any) error {
	return fmt.Errorf("IPFS API at %s: "+format, append([]any{c.api}, args...)...)
}

func (c *Client) notFound(cid string) error {
	return fmt.Errorf("%s %w within %v", cid, ErrNotFound, c.lookup)
}

// stream is the body of a cat response: it reports an error Kubo sent in
// the trailer instead of a clean end, so a truncated file is never taken
// for a complete one.
type stream struct {
	resp   *http.Response
	cancel context.CancelFunc
	client *Client
}

func (s *stream) Read(p []byte) (int, error) {
	n, err := s.resp.Body.Read(p)
	if errors.Is(err, io.EOF) {
		if msg := s.resp.Trailer.Get(streamErrorTrailer); msg != "" {
			err = s.client.errorf("cat: %s", msg)
		}
	}
	return n, err
}

func (s *stream) Close() error {
	err := s.resp.Body.Close()
	s.cancel()
	return err
}
