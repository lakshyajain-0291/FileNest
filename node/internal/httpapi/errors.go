package httpapi

import (
	"encoding/json"
	"errors"
	"net/http"
	"strings"

	"github.com/lakshyajain-0291/FileNest/node/internal/service"
)

// Error codes of the OpenAPI Error schema.
const (
	codeInvalid         = "invalid_argument"
	codeUnauthenticated = "unauthenticated"
	codeForbidden       = "forbidden"
	codeNotFound        = "not_found"
	codeMethod          = "method_not_allowed"
	codeUnsupported     = "unsupported"
	codeUnavailable     = "unavailable"
	codeInternal        = "internal"
)

type errorBody struct {
	Error errorDetail `json:"error"`
}

type errorDetail struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

// writeJSON sends v as the JSON body of a response with status.
func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v) // the client is gone if this fails
}

// writeError sends the OpenAPI Error schema.
func writeError(w http.ResponseWriter, status int, code, message string) {
	writeJSON(w, status, errorBody{errorDetail{Code: code, Message: message}})
}

// fail maps a service error to its HTTP status. Errors outside the
// service's vocabulary are logged and answered with a generic 500 so that
// internal details stay on the node.
func (s *server) fail(w http.ResponseWriter, r *http.Request, err error) {
	switch {
	case errors.Is(err, service.ErrInvalid):
		writeError(w, http.StatusBadRequest, codeInvalid, message(err))
	case errors.Is(err, service.ErrNotFound):
		writeError(w, http.StatusNotFound, codeNotFound, message(err))
	case errors.Is(err, service.ErrUnsupported):
		writeError(w, http.StatusUnsupportedMediaType, codeUnsupported, message(err))
	case errors.Is(err, service.ErrUnavailable):
		writeError(w, http.StatusServiceUnavailable, codeUnavailable, message(err))
	default:
		s.log.ErrorContext(r.Context(), "httpapi: request failed",
			"method", r.Method, "path", r.URL.Path, "err", err)
		writeError(w, http.StatusInternalServerError, codeInternal, "the node could not complete the request; its log has the details")
	}
}

// message is a service error's text for people, without the Go package
// prefix: "service: not found: bafy…" becomes "not found: bafy…".
func message(err error) string {
	return strings.TrimPrefix(err.Error(), "service: ")
}

// methodNotAllowed answers 405 listing the allowed methods.
func methodNotAllowed(methods []string) http.Handler {
	allow := strings.Join(methods, ", ")
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Allow", allow)
		writeError(w, http.StatusMethodNotAllowed, codeMethod, r.Method+" is not allowed here; use "+allow)
	})
}
