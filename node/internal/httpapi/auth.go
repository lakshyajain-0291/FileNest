package httpapi

import (
	"net"
	"net/http"
	"net/netip"
	"strings"
)

// guard admits an API request when it is not a cross-origin write and its
// client is trusted (see authorized); otherwise it answers 403 or 401.
func (s *server) guard(h http.Handler, queryToken bool) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := s.cop.Check(r); err != nil {
			writeError(w, http.StatusForbidden, codeForbidden, "cross-origin requests are not accepted")
			return
		}
		if !s.authorized(r, queryToken) {
			writeError(w, http.StatusUnauthorized, codeUnauthenticated, "this node requires an access token")
			return
		}
		h.ServeHTTP(w, r)
	})
}

// authorized reports whether r comes from this machine or carries a valid
// token: the Authorization bearer token, or (only when queryToken) the
// "token" query parameter.
func (s *server) authorized(r *http.Request, queryToken bool) bool {
	if fromThisMachine(r) {
		return true
	}
	if s.tokens == nil {
		return false
	}
	token, ok := bearerToken(r)
	if !ok && queryToken {
		token = r.URL.Query().Get("token")
	}
	return token != "" && s.tokens.Valid(token)
}

// bearerToken returns the token of an "Authorization: Bearer" header.
func bearerToken(r *http.Request) (string, bool) {
	scheme, token, ok := strings.Cut(r.Header.Get("Authorization"), " ")
	if !ok || !strings.EqualFold(scheme, "Bearer") {
		return "", false
	}
	return strings.TrimSpace(token), true
}

// fromThisMachine reports whether r was sent over loopback to a loopback
// name or an IP literal. Checking the Host header too defeats DNS
// rebinding, where a web page on a name the attacker controls re-resolves
// that name to 127.0.0.1 to read the API from the person's own browser;
// such requests name the attacker's host and are treated as remote.
func fromThisMachine(r *http.Request) bool {
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		return false
	}
	addr, err := netip.ParseAddr(host)
	if err != nil || !addr.IsLoopback() {
		return false
	}
	return loopbackSafeHost(r.Host)
}

// loopbackSafeHost reports whether a Host header names localhost or an IP
// literal, names no other site can point at this machine.
func loopbackSafeHost(hostport string) bool {
	host := hostport
	if h, _, err := net.SplitHostPort(hostport); err == nil {
		host = h
	}
	host = strings.ToLower(strings.TrimSuffix(strings.Trim(host, "[]"), "."))
	if host == "localhost" || strings.HasSuffix(host, ".localhost") {
		return true
	}
	_, err := netip.ParseAddr(host)
	return err == nil
}
