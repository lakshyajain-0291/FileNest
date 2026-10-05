// Package httpapi serves a FileNest node's HTTP API
// (api/openapi/filenest-v1.yaml) and its web UI over a service.API.
//
// Requests from the node's own machine are trusted. Requests from other
// machines (a thin client's browser or CLI, possible when the node listens
// on the LAN) must carry a token the operator created; the web UI asks for
// it once and keeps it in the browser.
//
// CONTRACT STUB: workstream U2 (docs/APP_PLAN.md) replaces the body of New;
// TokenChecker, Options and New's signature are frozen.
package httpapi

import (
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
}

// New returns the handler serving the API under /api/v1/ and the web UI
// at every other path.
func New(svc service.API, opts Options) http.Handler {
	return http.NotFoundHandler()
}
