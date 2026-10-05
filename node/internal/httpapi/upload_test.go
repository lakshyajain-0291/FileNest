package httpapi

import (
	"bytes"
	"errors"
	"io"
	"mime/multipart"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/service"
)

// multipartBody builds a request body; parts are (field, filename, data)
// triples, an empty filename making a plain form field.
func multipartBody(t *testing.T, parts ...[3]string) (io.Reader, string) {
	t.Helper()
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	for _, p := range parts {
		var w io.Writer
		var err error
		if p[1] == "" {
			w, err = mw.CreateFormField(p[0])
		} else {
			w, err = mw.CreateFormFile(p[0], p[1])
		}
		if err != nil {
			t.Fatal(err)
		}
		io.WriteString(w, p[2])
	}
	mw.Close()
	return &buf, mw.FormDataContentType()
}

func TestAddFiles(t *testing.T) {
	fake := &fakeService{}
	h := New(fake, Options{MaxUploadBytes: 1024})
	body, ct := multipartBody(t,
		[3]string{"file", "a.txt", "alpha"},
		[3]string{"comment", "", "ignored"},
		[3]string{"file", "big.txt", strings.Repeat("x", 1025)},
		[3]string{"file", "image.bin", "\x00\x01"},
		[3]string{"file", "exact.md", strings.Repeat("y", 1024)},
	)
	req := local("POST", "/api/v1/files", body)
	req.Header.Set("Content-Type", ct)
	rec := serve(h, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d: %s", rec.Code, rec.Body)
	}
	files := decode(t, rec)["files"].([]any)
	if len(files) != 4 {
		t.Fatalf("results = %v, want 4 in request order", files)
	}
	want := []struct{ name, status, errPart string }{
		{"a.txt", "indexed", ""},
		{"big.txt", "failed", "too large: files up to 1 KiB can be added"},
		{"image.bin", "failed", "unsupported"},
		{"exact.md", "indexed", ""},
	}
	for i, w := range want {
		f := files[i].(map[string]any)
		if f["name"] != w.name || f["status"] != w.status {
			t.Errorf("result %d = %v, want %s %s", i, f, w.name, w.status)
		}
		if w.errPart != "" {
			assertKeys(t, "failed AddResult", f, "name", "size", "status", "error")
			if !strings.Contains(f["error"].(string), w.errPart) {
				t.Errorf("result %d error = %q, want %q", i, f["error"], w.errPart)
			}
		} else {
			assertKeys(t, "AddResult", f, "name", "cid", "size", "status")
		}
	}
	if f := files[3].(map[string]any); f["size"] != 1024.0 || f["cid"] != "bafy-exact.md" {
		t.Errorf("exact-limit file = %v", f)
	}
	if len(fake.added) != 2 || fake.added[0] != (addedFile{"a.txt", "alpha"}) || fake.added[1].name != "exact.md" {
		t.Errorf("service received %v", fake.added)
	}
}

func TestAddRejectsBadRequests(t *testing.T) {
	h := New(&fakeService{}, Options{})

	req := local("POST", "/api/v1/files", strings.NewReader(`{"file":"x"}`))
	req.Header.Set("Content-Type", "application/json")
	assertError(t, serve(h, req), http.StatusBadRequest, codeInvalid)

	body, ct := multipartBody(t, [3]string{"comment", "", "no files"})
	req = local("POST", "/api/v1/files", body)
	req.Header.Set("Content-Type", ct)
	assertError(t, serve(h, req), http.StatusBadRequest, codeInvalid)

	body, ct = multipartBody(t, [3]string{"file", "a.txt", "alpha"})
	raw, _ := io.ReadAll(body)
	req = local("POST", "/api/v1/files", bytes.NewReader(raw[:len(raw)-20]))
	req.Header.Set("Content-Type", ct)
	assertError(t, serve(h, req), http.StatusBadRequest, codeInvalid)
}

// TestAddStreams checks that a file reaches the service while the client
// is still sending it: the client withholds the rest of the file until the
// service has read its beginning, which deadlocks (and fails) if the
// handler buffered the upload first.
func TestAddStreams(t *testing.T) {
	const chunk = 64 << 10
	const chunks = 64 // 4 MiB after the first chunk
	started := make(chan struct{})
	fake := &fakeService{addFn: func(name string, r io.Reader) service.AddResult {
		head := make([]byte, 1024)
		if _, err := io.ReadFull(r, head); err != nil {
			return service.AddResult{Name: name, Status: service.Failed, Error: err.Error()}
		}
		close(started)
		n, err := io.Copy(io.Discard, r)
		if err != nil {
			return service.AddResult{Name: name, Status: service.Failed, Error: err.Error()}
		}
		return service.AddResult{Name: name, CID: "bafy", Size: int64(len(head)) + n, Status: service.Indexed}
	}}
	h := New(fake, Options{})

	pr, pw := io.Pipe()
	mw := multipart.NewWriter(pw)
	go func() {
		part, err := mw.CreateFormFile("file", "large.txt")
		if err != nil {
			pw.CloseWithError(err)
			return
		}
		block := bytes.Repeat([]byte("a"), chunk)
		part.Write(block)
		select {
		case <-started:
		case <-time.After(10 * time.Second):
			pw.CloseWithError(errors.New("the service saw nothing before the whole upload was sent: the handler buffers"))
			return
		}
		for range chunks {
			part.Write(block)
		}
		mw.Close()
		pw.Close()
	}()

	req := local("POST", "/api/v1/files", pr)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	rec := serve(h, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d: %s", rec.Code, rec.Body)
	}
	f := decode(t, rec)["files"].([]any)[0].(map[string]any)
	if f["status"] != "indexed" || f["size"] != float64(chunk*(chunks+1)) {
		t.Errorf("result = %v", f)
	}
}

func TestCappedReader(t *testing.T) {
	for _, tc := range []struct {
		size     int
		exceeded bool
	}{{0, false}, {9, false}, {10, false}, {11, false}, {12, true}, {1000, true}} {
		c := &cappedReader{r: strings.NewReader(strings.Repeat("z", tc.size)), left: 11}
		data, err := io.ReadAll(c)
		if c.exceeded != tc.exceeded || (err != nil) != tc.exceeded {
			t.Errorf("size %d: exceeded = %v, err = %v", tc.size, c.exceeded, err)
		}
		if !tc.exceeded && len(data) != tc.size {
			t.Errorf("size %d: read %d bytes", tc.size, len(data))
		}
	}
}

func TestFormatLimit(t *testing.T) {
	for n, want := range map[int64]string{64 << 20: "64 MiB", 2048: "2 KiB", 1536: "1536 bytes"} {
		if got := formatLimit(n); got != want {
			t.Errorf("formatLimit(%d) = %q, want %q", n, got, want)
		}
	}
}
