package httpapi

import (
	"bytes"
	"crypto/sha256"
	"embed"
	"encoding/hex"
	"html"
	"io/fs"
	"net/http"
	"path"
	"strconv"
	"strings"
	"time"
)

// uiFiles is the web UI: static HTML, CSS and JavaScript modules without a
// build step, so the binary serves it offline.
//
//go:embed ui
var uiFiles embed.FS

// uiTypes are the content types of the UI's file extensions.
var uiTypes = map[string]string{
	".html": "text/html; charset=utf-8",
	".css":  "text/css; charset=utf-8",
	".js":   "text/javascript; charset=utf-8",
	".svg":  "image/svg+xml",
}

// Placeholders in index.html filled in when the handler is built.
const (
	versionPlaceholder   = "{{VERSION}}"
	maxUploadPlaceholder = "{{MAX_UPLOAD_BYTES}}"
)

type uiFile struct {
	body        []byte
	contentType string
	etag        string
}

// uiHandler serves the embedded UI. Paths without a file extension that
// name no file get index.html, so the UI's own routes (/library, ...)
// survive a reload.
type uiHandler struct {
	files map[string]uiFile
}

// newUI loads the embedded files, filling the version and upload limit
// into index.html. It panics on a file type missing from uiTypes, a build
// mistake the tests catch.
func newUI(version string, maxUpload int64) *uiHandler {
	root, err := fs.Sub(uiFiles, "ui")
	if err != nil {
		panic(err)
	}
	h := &uiHandler{files: map[string]uiFile{}}
	err = fs.WalkDir(root, ".", func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		body, err := fs.ReadFile(root, p)
		if err != nil {
			return err
		}
		ct, ok := uiTypes[path.Ext(p)]
		if !ok {
			panic("httpapi: embedded UI file of unknown type: " + p)
		}
		if p == "index.html" {
			body = bytes.ReplaceAll(body, []byte(versionPlaceholder), []byte(html.EscapeString(version)))
			body = bytes.ReplaceAll(body, []byte(maxUploadPlaceholder), []byte(strconv.FormatInt(maxUpload, 10)))
		}
		sum := sha256.Sum256(body)
		h.files[p] = uiFile{body: body, contentType: ct, etag: `"` + hex.EncodeToString(sum[:8]) + `"`}
		return nil
	})
	if err != nil {
		panic(err)
	}
	return h
}

func (h *uiHandler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		w.Header().Set("Allow", "GET, HEAD")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	p := strings.TrimPrefix(path.Clean("/"+r.URL.Path), "/")
	if p == "" {
		p = "index.html"
	}
	f, ok := h.files[p]
	if !ok {
		if path.Ext(p) != "" {
			http.NotFound(w, r)
			return
		}
		f = h.files["index.html"]
	}
	w.Header().Set("Content-Type", f.contentType)
	w.Header().Set("ETag", f.etag)
	// Revalidate every time: a new binary may serve a new UI.
	w.Header().Set("Cache-Control", "no-cache")
	http.ServeContent(w, r, "", time.Time{}, bytes.NewReader(f.body))
}
