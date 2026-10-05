package httpapi

import (
	"fmt"
	"io"
	"mime"
	"net/http"
	"strconv"
	"strings"
)

// contentCSP is the policy for file content opened in the browser. The
// sandbox gives the document an opaque origin and no scripts, so an HTML or
// SVG file someone added cannot act as the UI (read the stored token, call
// the API). PDFs are exempt: browsers refuse to render them in a sandbox,
// and their viewers do not run the file's scripts in this origin.
const contentCSP = "sandbox; default-src 'none'; img-src 'self' data:; media-src 'self'; style-src 'unsafe-inline'; frame-ancestors 'none'"

// pdfCSP is contentCSP without the sandbox.
const pdfCSP = "default-src 'none'; frame-ancestors 'none'"

// activeTypes are media types a browser would run or render as a document
// (scripts, markup). Opened inline they are sent as text/plain, on top of
// the sandbox, so a file someone added cannot act in the UI's origin even
// in a browser that ignores the CSP.
var activeTypes = map[string]bool{
	"text/html":              true,
	"application/xhtml+xml":  true,
	"image/svg+xml":          true,
	"text/xml":               true,
	"application/xml":        true,
	"text/javascript":        true,
	"application/javascript": true,
	"text/xsl":               true,
	"application/xslt+xml":   true,
}

// content streams a file from IPFS. ?download=true asks the browser to
// save it rather than show it.
func (s *server) content(w http.ResponseWriter, r *http.Request) {
	download := false
	if v := r.URL.Query().Get("download"); v != "" {
		b, err := strconv.ParseBool(v)
		if err != nil {
			writeError(w, http.StatusBadRequest, codeInvalid, "download must be true or false")
			return
		}
		download = b
	}
	cid := r.PathValue("cid")
	c, err := s.svc.Open(r.Context(), cid)
	if err != nil {
		s.fail(w, r, err)
		return
	}
	defer c.Body.Close()

	mediaType := c.MediaType
	if mediaType == "" {
		mediaType = "application/octet-stream"
	}
	base, _, err := mime.ParseMediaType(mediaType)
	if err != nil {
		mediaType, base = "application/octet-stream", "application/octet-stream"
	}
	if !download && activeTypes[base] {
		// Shown as its source text, never rendered in this origin.
		mediaType = "text/plain; charset=utf-8"
	}
	h := w.Header()
	h.Set("Content-Type", mediaType)
	if c.Size > 0 {
		h.Set("Content-Length", strconv.FormatInt(c.Size, 10))
	}
	if base == "application/pdf" {
		h.Set("Content-Security-Policy", pdfCSP)
	} else {
		h.Set("Content-Security-Policy", contentCSP)
	}
	// Content is addressed by its hash: the bytes behind a CID never change.
	h.Set("Cache-Control", "private, max-age=31536000, immutable")
	name := c.Name
	if name == "" {
		name = cid
	}
	disposition := "inline"
	if download {
		disposition = "attachment"
	}
	h.Set("Content-Disposition", contentDisposition(disposition, name))

	if r.Method == http.MethodHead {
		return
	}
	if _, err := io.Copy(w, c.Body); err != nil && r.Context().Err() == nil {
		s.log.WarnContext(r.Context(), "httpapi: streaming content failed", "cid", cid, "err", err)
	}
}

// contentDisposition formats a Content-Disposition header (RFC 6266) with
// an ASCII filename for old clients and the exact UTF-8 name as filename*
// (RFC 8187).
func contentDisposition(disposition, name string) string {
	var ascii, ext strings.Builder
	for _, r := range name {
		switch {
		case r < 0x20 || r == 0x7f || r > 0x7e || r == '"' || r == '\\':
			ascii.WriteByte('_')
		default:
			ascii.WriteRune(r)
		}
	}
	for _, b := range []byte(name) {
		if isAttrChar(b) {
			ext.WriteByte(b)
		} else {
			fmt.Fprintf(&ext, "%%%02X", b)
		}
	}
	return disposition + `; filename="` + ascii.String() + `"; filename*=UTF-8''` + ext.String()
}

// isAttrChar reports whether b may appear unencoded in an RFC 8187 value.
func isAttrChar(b byte) bool {
	switch {
	case 'a' <= b && b <= 'z', 'A' <= b && b <= 'Z', '0' <= b && b <= '9':
		return true
	}
	return strings.IndexByte("!#$&+-.^_`|~", b) >= 0
}
