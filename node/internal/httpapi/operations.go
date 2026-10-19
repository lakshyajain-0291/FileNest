package httpapi

import (
	"log/slog"
	"net/http"
	"strings"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/oplog"
)

// withOperations makes each API request (/api/...) an operation of the
// node's event log (docs/TRACING.md): it gets a new operation ID in its
// context, so that the service's events and the overlay's records at this
// peer carry it, and in the X-FileNest-Op response header; once served,
// it is logged as an http.request event. Requests for the web UI's files
// pass through untouched.
func withOperations(next http.Handler, events *slog.Logger) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasPrefix(r.URL.Path, "/api/") {
			next.ServeHTTP(w, r)
			return
		}
		start := time.Now()
		id := oplog.New()
		ctx := oplog.With(r.Context(), id)
		w.Header().Set(oplog.Header, id)
		rec := &statusRecorder{ResponseWriter: w}
		r = r.WithContext(ctx)
		next.ServeHTTP(rec, r)

		client := "lan"
		if fromThisMachine(r) {
			client = "local"
		}
		// The mux records the pattern it matched on r: paths that differ
		// only by CID share one route.
		events.InfoContext(ctx, "http.request", "method", r.Method, "route", r.Pattern, "status", rec.code(),
			"client", client, "ms", float64(time.Since(start))/float64(time.Millisecond))
	})
}

// statusRecorder remembers the status a handler answered with.
type statusRecorder struct {
	http.ResponseWriter
	status int
}

func (s *statusRecorder) WriteHeader(code int) {
	if s.status == 0 {
		s.status = code
	}
	s.ResponseWriter.WriteHeader(code)
}

func (s *statusRecorder) Write(p []byte) (int, error) {
	if s.status == 0 {
		s.status = http.StatusOK
	}
	return s.ResponseWriter.Write(p)
}

// Unwrap lets http.ResponseController reach the connection's writer
// (flushing, deadlines).
func (s *statusRecorder) Unwrap() http.ResponseWriter { return s.ResponseWriter }

// code is the status sent; a handler that wrote nothing answered 200.
func (s *statusRecorder) code() int {
	if s.status == 0 {
		return http.StatusOK
	}
	return s.status
}
