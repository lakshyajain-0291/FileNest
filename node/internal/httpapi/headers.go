package httpapi

import "net/http"

// uiCSP allows only this node's own scripts, styles and images: the UI uses
// no inline script or style, no CDN and no external fonts.
const uiCSP = "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; " +
	"connect-src 'self'; manifest-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"

// withSecurityHeaders sets headers every response carries; the content
// handler replaces the Content-Security-Policy with its own.
func withSecurityHeaders(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		h := w.Header()
		h.Set("Content-Security-Policy", uiCSP)
		h.Set("X-Content-Type-Options", "nosniff")
		h.Set("X-Frame-Options", "DENY")
		// Content links may carry ?token=; no-referrer keeps it from
		// leaking to other sites.
		h.Set("Referrer-Policy", "no-referrer")
		// Other sites may not embed or probe this node's responses.
		h.Set("Cross-Origin-Resource-Policy", "same-origin")
		h.Set("Cross-Origin-Opener-Policy", "same-origin")
		next.ServeHTTP(w, r)
	})
}
