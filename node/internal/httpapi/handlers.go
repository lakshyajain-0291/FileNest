package httpapi

import (
	"math"
	"net/http"
	"strconv"
	"strings"

	"github.com/lakshyajain-0291/FileNest/node/internal/service"
)

// Search result limits (OpenAPI: limit default 20, 0 for all, max 1000).
const (
	defaultLimit = 20
	maxLimit     = 1000
)

func (s *server) status(w http.ResponseWriter, r *http.Request) {
	st, err := s.svc.Status(r.Context())
	if err != nil {
		s.fail(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, toStatus(st))
}

func (s *server) library(w http.ResponseWriter, r *http.Request) {
	entries, err := s.svc.Library(r.Context())
	if err != nil {
		s.fail(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, toLibrary(entries))
}

func (s *server) search(w http.ResponseWriter, r *http.Request) {
	req, msg := parseSearch(r)
	if msg != "" {
		writeError(w, http.StatusBadRequest, codeInvalid, msg)
		return
	}
	res, err := s.svc.Search(r.Context(), req)
	if err != nil {
		s.fail(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, toSearchResult(res))
}

// parseSearch reads q, threshold and limit; a non-empty message explains
// what is wrong with them.
func parseSearch(r *http.Request) (service.SearchRequest, string) {
	q := r.URL.Query()
	req := service.SearchRequest{Text: strings.TrimSpace(q.Get("q")), Limit: defaultLimit}
	if req.Text == "" {
		return req, "q (the search text) is required"
	}
	if v := q.Get("threshold"); v != "" {
		t, err := strconv.ParseFloat(v, 64)
		if err != nil || math.IsNaN(t) || t < -1 || t > 1 {
			return req, "threshold must be a number between -1 and 1"
		}
		req.Threshold = &t
	}
	if v := q.Get("limit"); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 0 || n > maxLimit {
			return req, "limit must be a whole number between 0 (all) and " + strconv.Itoa(maxLimit)
		}
		req.Limit = n
	}
	return req, ""
}

func (s *server) preview(w http.ResponseWriter, r *http.Request) {
	p, err := s.svc.Preview(r.Context(), r.PathValue("cid"))
	if err != nil {
		s.fail(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, toPreview(p))
}

// stopNode answers 202 and then shuts the node down. Only the node's own
// machine may: a token lets someone on another machine use the node, not
// turn it off for everyone.
func (s *server) stopNode(w http.ResponseWriter, r *http.Request) {
	if !fromThisMachine(r) {
		writeError(w, http.StatusForbidden, codeForbidden, "a node can only be stopped from its own machine")
		return
	}
	w.WriteHeader(http.StatusAccepted)
	// The HTTP server's shutdown waits for this request, so the answer
	// is sent before the node stops serving.
	s.stop()
}
