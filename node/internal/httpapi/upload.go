package httpapi

import (
	"context"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"

	"github.com/lakshyajain-0291/FileNest/node/internal/service"
)

// add indexes the "file" parts of a multipart body in order. Parts are
// streamed into the service one at a time, so memory does not grow with
// file sizes; a file over the size limit fails alone.
func (s *server) add(w http.ResponseWriter, r *http.Request) {
	mr, err := r.MultipartReader()
	if err != nil {
		writeError(w, http.StatusBadRequest, codeInvalid, `send the files as multipart/form-data parts named "file"`)
		return
	}
	results := []addResultJSON{}
	for {
		part, err := mr.NextPart()
		if err == io.EOF {
			break
		}
		if err != nil {
			writeError(w, http.StatusBadRequest, codeInvalid, "the upload was cut off or malformed: "+err.Error())
			return
		}
		if part.FormName() == "file" {
			results = append(results, s.addPart(r.Context(), part))
		}
		part.Close()
	}
	if len(results) == 0 {
		writeError(w, http.StatusBadRequest, codeInvalid, `no file parts: send each file as a part named "file"`)
		return
	}
	writeJSON(w, http.StatusOK, filesJSON[addResultJSON]{Files: results})
}

// addPart adds one uploaded file. NextPart discards whatever the service
// left unread, such as the rest of a file that was too large.
func (s *server) addPart(ctx context.Context, part *multipart.Part) addResultJSON {
	name := part.FileName()
	if name == "" {
		return addResultJSON{Name: "", Status: service.Failed, Error: "the file has no name"}
	}
	body := &cappedReader{r: part, left: s.maxUp}
	res := s.svc.Add(ctx, name, body)
	if body.exceeded {
		return addResultJSON{Name: name, Status: service.Failed,
			Error: "too large: files up to " + formatLimit(s.maxUp) + " can be added"}
	}
	return toAddResult(res)
}

// errTooLarge is what the service reads once a file exceeds the limit.
var errTooLarge = errors.New("file exceeds the upload size limit")

// cappedReader passes through at most left bytes and fails, recording
// exceeded, if the underlying reader has more.
type cappedReader struct {
	r        io.Reader
	left     int64
	exceeded bool
}

func (c *cappedReader) Read(p []byte) (int, error) {
	if c.exceeded {
		return 0, errTooLarge
	}
	if c.left <= 0 {
		var probe [1]byte
		n, err := c.r.Read(probe[:])
		if n > 0 {
			c.exceeded = true
			return 0, errTooLarge
		}
		return 0, err
	}
	if int64(len(p)) > c.left {
		p = p[:c.left]
	}
	n, err := c.r.Read(p)
	c.left -= int64(n)
	return n, err
}

// formatLimit renders a byte count for people, e.g. "64 MiB".
func formatLimit(n int64) string {
	switch {
	case n%(1<<20) == 0:
		return fmt.Sprintf("%d MiB", n>>20)
	case n%(1<<10) == 0:
		return fmt.Sprintf("%d KiB", n>>10)
	default:
		return fmt.Sprintf("%d bytes", n)
	}
}
