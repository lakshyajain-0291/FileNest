// Package httpapi serves a FileNest node's HTTP API
// (api/openapi/filenest-v1.yaml) and its web UI over a service.API.
//
// Requests from the node's own machine are trusted. Requests from other
// machines (a thin client's browser or CLI, possible when the node listens
// on the LAN) must carry a token the operator created; the web UI asks for
// it once and keeps it in the browser.
package httpapi

import (
	"cmp"
	"log/slog"
	"net/http"

	"github.com/lakshyajain-0291/FileNest/node/internal/service"
)

// TokenChecker validates bearer tokens of non-loopback clients.
type TokenChecker interface {
	Valid(token string) bool
}

// Options configures the handler.
type Options struct {
	// Tokens validates tokens of clients on other machines; nil rejects
	// every non-loopback request.
	Tokens TokenChecker
	// MaxUploadBytes bounds one uploaded file; 0 means 64 MiB.
	MaxUploadBytes int64
	// Version is shown in the UI.
	Version string
	// Logger receives operational logs (failed requests); nil means
	// slog.Default().
	Logger *slog.Logger
	// Events receives an http.request event per API request
	// (docs/TRACING.md); nil discards them.
	Events *slog.Logger
	// Stop shuts the node down as Ctrl+C does; POST /api/v1/node/stop
	// calls it after answering, possibly more than once. nil leaves that
	// endpoint out.
	Stop func()
}

// defaultMaxUpload is Options.MaxUploadBytes when it is zero.
const defaultMaxUpload = 64 << 20

// New returns the handler serving the API under /api/v1/ and the web UI
// at every other path.
func New(svc service.API, opts Options) http.Handler {
	if opts.MaxUploadBytes <= 0 {
		opts.MaxUploadBytes = defaultMaxUpload
	}
	s := &server{
		svc:    svc,
		tokens: opts.Tokens,
		maxUp:  opts.MaxUploadBytes,
		log:    cmp.Or(opts.Logger, slog.Default()),
		cop:    http.NewCrossOriginProtection(),
		stop:   opts.Stop,
	}
	mux := http.NewServeMux()
	s.register(mux)
	mux.Handle("/", newUI(opts.Version, opts.MaxUploadBytes))
	return withSecurityHeaders(withOperations(mux, cmp.Or(opts.Events, slog.New(slog.DiscardHandler))))
}

// server holds what the API handlers need.
type server struct {
	svc    service.API
	tokens TokenChecker
	maxUp  int64
	log    *slog.Logger
	cop    *http.CrossOriginProtection
	stop   func()
}

// contentPattern is the only route that accepts the token as a query
// parameter: a browser link (Open, Download) cannot send a header.
const contentPattern = "/api/v1/files/{cid}/content"

// register adds the API routes. Each path also gets a method-less pattern
// answering 405 in the API's JSON error format (ServeMux's own 405 is plain
// text), and /api/ answers 404 for unknown paths.
func (s *server) register(mux *http.ServeMux) {
	type route struct {
		method, path string
		handler      http.HandlerFunc
	}
	routes := []route{
		{http.MethodGet, "/api/v1/status", s.status},
		{http.MethodGet, "/api/v1/files", s.library},
		{http.MethodPost, "/api/v1/files", s.add},
		{http.MethodGet, "/api/v1/search", s.search},
		{http.MethodGet, "/api/v1/files/{cid}/preview", s.preview},
		{http.MethodGet, contentPattern, s.content},
	}
	if s.stop != nil {
		routes = append(routes, route{http.MethodPost, "/api/v1/node/stop", s.stopNode})
	}
	allowed := map[string][]string{}
	var paths []string
	for _, rt := range routes {
		mux.Handle(rt.method+" "+rt.path, s.guard(rt.handler, rt.path == contentPattern))
		if allowed[rt.path] == nil {
			paths = append(paths, rt.path)
		}
		allowed[rt.path] = append(allowed[rt.path], rt.method)
		if rt.method == http.MethodGet {
			allowed[rt.path] = append(allowed[rt.path], http.MethodHead)
		}
	}
	for _, p := range paths {
		mux.Handle(p, s.guard(methodNotAllowed(allowed[p]), false))
	}
	mux.Handle("/api/", s.guard(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		writeError(w, http.StatusNotFound, codeNotFound, "no such API endpoint")
	}), false))
}
