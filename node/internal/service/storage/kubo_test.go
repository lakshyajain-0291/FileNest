package storage

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

const testCID = "bafkreibm6jg3ux5qumhcn2b3flc3tyu6dmlb4xa7u5bf44yegnrjhc4yeq"

// kubo emulates the Kubo RPC endpoints the client uses; each test sets the
// handlers it needs. Unset commands answer as Kubo does for an unknown
// command (404).
type kubo map[string]http.HandlerFunc

func (k kubo) start(t *testing.T, lookup time.Duration) *Client {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "405 - Method Not Allowed", http.StatusMethodNotAllowed)
			return
		}
		h, ok := k[strings.TrimPrefix(r.URL.Path, "/api/v0/")]
		if !ok {
			http.NotFound(w, r)
			return
		}
		h(w, r)
	}))
	t.Cleanup(srv.Close)
	c := New(srv.URL+"/", lookup)
	t.Cleanup(c.Close)
	return c
}

// kuboError answers as Kubo does for a command that fails before its
// response starts.
func kuboError(w http.ResponseWriter, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusInternalServerError)
	fmt.Fprintf(w, `{"Message":%q,"Code":0,"Type":"error"}`, msg)
}

// streamError ends a streamed response with Kubo's error trailer.
func streamError(w http.ResponseWriter, body, msg string) {
	w.Header().Set("Trailer", streamErrorTrailer)
	io.WriteString(w, body)
	w.(http.Flusher).Flush()
	w.Header().Set(streamErrorTrailer, msg)
}

func TestAdd(t *testing.T) {
	var got string
	c := kubo{"add": func(w http.ResponseWriter, r *http.Request) {
		if v := r.URL.Query().Get("cid-version"); v != "1" {
			t.Errorf("cid-version = %q, want 1", v)
		}
		f, _, err := r.FormFile("file")
		if err != nil {
			t.Errorf("multipart field file: %v", err)
			return
		}
		data, _ := io.ReadAll(f)
		got = string(data)
		// Progress objects precede the final object, which names the CID.
		io.WriteString(w, `{"Name":"file","Bytes":5}`+"\n")
		io.WriteString(w, `{"Name":"file","Bytes":11}`+"\n")
		fmt.Fprintf(w, `{"Name":"file","Hash":%q,"Size":"11"}`+"\n", testCID)
	}}.start(t, time.Second)

	cid, err := c.Add(context.Background(), strings.NewReader("hello world"))
	if err != nil || cid != testCID {
		t.Fatalf("Add = %q, %v; want %q", cid, err, testCID)
	}
	if got != "hello world" {
		t.Fatalf("Kubo received %q", got)
	}
}

func TestAddErrors(t *testing.T) {
	tests := []struct {
		name    string
		handler http.HandlerFunc
		want    string
	}{
		{"error status", func(w http.ResponseWriter, r *http.Request) { kuboError(w, "repo is locked") }, "repo is locked"},
		{"stream error", func(w http.ResponseWriter, r *http.Request) {
			streamError(w, `{"Name":"file","Bytes":5}`+"\n", "disk full")
		}, "disk full"},
		{"no CID", func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, `{"Bytes":5}`) }, "no CID"},
		{"malformed", func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, "<html>") }, "reading the response"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := kubo{"add": tt.handler}.start(t, time.Second)
			_, err := c.Add(context.Background(), strings.NewReader("x"))
			if err == nil || !strings.Contains(err.Error(), tt.want) || errors.Is(err, ErrNotFound) {
				t.Fatalf("Add error = %v, want one containing %q", err, tt.want)
			}
		})
	}
}

func TestUnreachable(t *testing.T) {
	srv := httptest.NewServer(http.NotFoundHandler())
	srv.Close()
	c := New(srv.URL, time.Second)
	ctx := context.Background()
	if _, err := c.Add(ctx, strings.NewReader("x")); err == nil || !strings.Contains(err.Error(), srv.URL) {
		t.Errorf("Add error = %v, want one naming the API", err)
	}
	if err := c.Health(ctx); err == nil {
		t.Error("Health succeeded")
	}
	if _, err := c.Cat(ctx, testCID, 0); err == nil || errors.Is(err, ErrNotFound) {
		t.Errorf("Cat error = %v, want unreachable", err)
	}
}

func TestCat(t *testing.T) {
	c := kubo{"cat": func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query()
		if q.Get("arg") != testCID {
			kuboError(w, "wrong arg "+q.Get("arg"))
			return
		}
		content := "0123456789"
		if q.Get("length") == "4" {
			content = content[:4]
		}
		// Streamed in two flushes.
		io.WriteString(w, content[:2])
		w.(http.Flusher).Flush()
		io.WriteString(w, content[2:])
	}}.start(t, time.Second)

	for _, tt := range []struct {
		limit int64
		want  string
	}{{0, "0123456789"}, {4, "0123"}} {
		body, err := c.Cat(context.Background(), testCID, tt.limit)
		if err != nil {
			t.Fatalf("Cat(limit %d): %v", tt.limit, err)
		}
		data, err := io.ReadAll(body)
		body.Close()
		if err != nil || string(data) != tt.want {
			t.Fatalf("Cat(limit %d) read %q, %v; want %q", tt.limit, data, err, tt.want)
		}
	}
}

func TestCatStreamError(t *testing.T) {
	c := kubo{"cat": func(w http.ResponseWriter, r *http.Request) {
		streamError(w, "partial", "block was not found")
	}}.start(t, time.Second)
	body, err := c.Cat(context.Background(), testCID, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer body.Close()
	data, err := io.ReadAll(body)
	if err == nil || !strings.Contains(err.Error(), "block was not found") {
		t.Fatalf("read %q, %v; want the trailer's error", data, err)
	}
}

// searching blocks like Kubo looking for content nobody provides.
func searching(w http.ResponseWriter, r *http.Request) { <-r.Context().Done() }

func TestLookupTimeout(t *testing.T) {
	c := kubo{"cat": searching, "files/stat": searching}.start(t, 50*time.Millisecond)
	ctx := context.Background()
	if _, err := c.Cat(ctx, testCID, 0); !errors.Is(err, ErrNotFound) || !strings.Contains(err.Error(), testCID) {
		t.Errorf("Cat error = %v, want ErrNotFound naming the CID", err)
	}
	if _, err := c.Size(ctx, testCID); !errors.Is(err, ErrNotFound) {
		t.Errorf("Size error = %v, want ErrNotFound", err)
	}
}

func TestCatReadOutlivesLookupTimeout(t *testing.T) {
	c := kubo{"cat": func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, "a")
		w.(http.Flusher).Flush()
		time.Sleep(100 * time.Millisecond)
		io.WriteString(w, "b")
	}}.start(t, 20*time.Millisecond)
	body, err := c.Cat(context.Background(), testCID, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer body.Close()
	if data, err := io.ReadAll(body); err != nil || string(data) != "ab" {
		t.Fatalf("read %q, %v; want ab", data, err)
	}
}

func TestSize(t *testing.T) {
	c := kubo{"files/stat": func(w http.ResponseWriter, r *http.Request) {
		if arg := r.URL.Query().Get("arg"); arg != "/ipfs/"+testCID {
			kuboError(w, "wrong arg "+arg)
			return
		}
		fmt.Fprintf(w, `{"Hash":%q,"Size":11,"CumulativeSize":11,"Blocks":0,"Type":"file"}`, testCID)
	}}.start(t, time.Second)
	size, err := c.Size(context.Background(), testCID)
	if err != nil || size != 11 {
		t.Fatalf("Size = %d, %v; want 11", size, err)
	}
}

func TestHealth(t *testing.T) {
	ok := kubo{"version": func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"Version":"0.43.1","Commit":"","Repo":"18","System":"amd64/windows","Golang":"go1.26"}`)
	}}.start(t, time.Second)
	if err := ok.Health(context.Background()); err != nil {
		t.Fatalf("Health: %v", err)
	}
	failing := kubo{"version": func(w http.ResponseWriter, r *http.Request) {
		kuboError(w, "shutting down")
	}}.start(t, time.Second)
	if err := failing.Health(context.Background()); err == nil || !strings.Contains(err.Error(), "shutting down") {
		t.Fatalf("Health error = %v, want Kubo's message", err)
	}
}
