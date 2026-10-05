package httpapi

import (
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/lakshyajain-0291/FileNest/node/internal/service"
)

func TestAuth(t *testing.T) {
	tokens := tokenSet{"good": true}
	cases := []struct {
		name   string
		tokens TokenChecker
		build  func() *http.Request
		status int
	}{
		{"loopback IPv4", tokens, func() *http.Request { return local("GET", "/api/v1/status", nil) }, 200},
		{"loopback IPv6 and localhost", tokens, func() *http.Request {
			r := local("GET", "/api/v1/status", nil)
			r.RemoteAddr, r.Host = "[::1]:50123", "localhost:7080"
			return r
		}, 200},
		{"loopback without tokens configured", nil, func() *http.Request { return local("GET", "/api/v1/status", nil) }, 200},
		{"loopback to a DNS name (rebinding)", tokens, func() *http.Request {
			r := local("GET", "/api/v1/status", nil)
			r.Host = "attacker.example:7080"
			return r
		}, 401},
		{"remote without token", tokens, func() *http.Request { return remote(local("GET", "/api/v1/status", nil)) }, 401},
		{"remote with wrong token", tokens, func() *http.Request { return withBearer(remote(local("GET", "/api/v1/status", nil)), "bad") }, 401},
		{"remote with valid token", tokens, func() *http.Request { return withBearer(remote(local("GET", "/api/v1/status", nil)), "good") }, 200},
		{"remote, lower-case scheme", tokens, func() *http.Request {
			r := remote(local("GET", "/api/v1/status", nil))
			r.Header.Set("Authorization", "bearer good")
			return r
		}, 200},
		{"remote, nil TokenChecker", nil, func() *http.Request { return withBearer(remote(local("GET", "/api/v1/status", nil)), "good") }, 401},
		{"remote, token query on content", tokens, func() *http.Request { return remote(local("GET", "/api/v1/files/c/content?token=good", nil)) }, 200},
		{"remote, wrong token query on content", tokens, func() *http.Request { return remote(local("GET", "/api/v1/files/c/content?token=bad", nil)) }, 401},
		{"remote, token query elsewhere", tokens, func() *http.Request { return remote(local("GET", "/api/v1/status?token=good", nil)) }, 401},
		{"remote, unknown API path", tokens, func() *http.Request { return remote(local("GET", "/api/v1/secret", nil)) }, 401},
		{"remote, UI without token", tokens, func() *http.Request { return remote(local("GET", "/", nil)) }, 200},
		{"remote, UI asset without token", tokens, func() *http.Request { return remote(local("GET", "/js/api.js", nil)) }, 200},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			fake := &fakeService{content: service.Content{Body: io.NopCloser(strings.NewReader("x"))}}
			rec := serve(New(fake, Options{Tokens: c.tokens}), c.build())
			if c.status == 401 {
				assertError(t, rec, http.StatusUnauthorized, codeUnauthenticated)
			} else if rec.Code != c.status {
				t.Errorf("status = %d, want %d: %s", rec.Code, c.status, rec.Body)
			}
		})
	}
}

func withBearer(r *http.Request, token string) *http.Request {
	r.Header.Set("Authorization", "Bearer "+token)
	return r
}

// A web page on another origin must not add files through a browser on
// this machine, even though loopback requests are trusted.
func TestCrossOriginWriteRefused(t *testing.T) {
	h := New(&fakeService{}, Options{})
	body, ct := multipartBody(t, [3]string{"file", "a.txt", "x"})
	req := local("POST", "/api/v1/files", body)
	req.Header.Set("Content-Type", ct)
	req.Header.Set("Origin", "https://evil.example")
	req.Header.Set("Sec-Fetch-Site", "cross-site")
	assertError(t, serve(h, req), http.StatusForbidden, codeForbidden)

	body, ct = multipartBody(t, [3]string{"file", "a.txt", "x"})
	req = local("POST", "/api/v1/files", body)
	req.Header.Set("Content-Type", ct)
	req.Header.Set("Origin", "http://127.0.0.1:7080")
	if rec := serve(h, req); rec.Code != http.StatusOK {
		t.Errorf("same-origin upload: status = %d: %s", rec.Code, rec.Body)
	}
}

func TestLoopbackSafeHost(t *testing.T) {
	for host, want := range map[string]bool{
		"127.0.0.1:7080": true, "localhost": true, "LOCALHOST:7080": true, "app.localhost:7080": true,
		"[::1]:7080": true, "192.0.2.10:7080": true, "localhost.:7080": true,
		"filenest.example:7080": false, "localhost.evil.example": false, "": false,
	} {
		if got := loopbackSafeHost(host); got != want {
			t.Errorf("loopbackSafeHost(%q) = %v, want %v", host, got, want)
		}
	}
}
