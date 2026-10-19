package kubo

import (
	"archive/tar"
	"archive/zip"
	"bufio"
	"compress/gzip"
	"context"
	"crypto/sha512"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

const (
	// releaseURL is where the Kubo project publishes its release archives
	// and their .sha512 checksum files.
	releaseURL = "https://github.com/ipfs/kubo/releases/download"

	// downloadTimeout bounds a whole download of a release archive (some
	// 40 MB), so that a stalled connection fails instead of hanging.
	downloadTimeout = 10 * time.Minute
	// maxArchiveSize bounds what is downloaded and extracted; Kubo's
	// archives and binaries are well below it.
	maxArchiveSize = 512 << 20
)

// BinaryName is the file name of the ipfs executable on goos.
func BinaryName(goos string) string {
	if goos == "windows" {
		return "ipfs.exe"
	}
	return "ipfs"
}

// archiveName is the name of the release archive of Version for goos/goarch,
// e.g. kubo_v0.43.1_windows-amd64.zip.
func archiveName(goos, goarch string) string {
	ext := ".tar.gz"
	if goos == "windows" {
		ext = ".zip"
	}
	return fmt.Sprintf("kubo_%s_%s-%s%s", Version, goos, goarch, ext)
}

// newHTTPClient returns a client whose connection set-up is bounded; the
// whole transfer is bounded by the caller's context.
func newHTTPClient() *http.Client {
	return &http.Client{Transport: &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		DialContext:           (&net.Dialer{Timeout: 15 * time.Second}).DialContext,
		TLSHandshakeTimeout:   15 * time.Second,
		ResponseHeaderTimeout: 30 * time.Second,
	}}
}

// Install downloads the ipfs executable of Kubo Version for goos/goarch to
// dest, checking the release archive against its published checksum. dest
// appears only once complete and verified. Start uses it on the first
// start; release builds use it to ship ipfs next to filenest.
func Install(ctx context.Context, dest, goos, goarch string) error {
	return installer{client: newHTTPClient(), baseURL: releaseURL, goos: goos, goarch: goarch}.install(ctx, dest)
}

// installer downloads, verifies and unpacks a Kubo release.
type installer struct {
	client       *http.Client
	baseURL      string // releaseURL, or a test server's URL
	goos, goarch string // the platform whose release is installed
}

// install downloads the release archive of Version for the installer's
// platform and its published SHA-512 checksum, verifies the archive and
// extracts the ipfs executable to dest. dest appears only once complete and
// verified: on any failure nothing is left behind.
func (in installer) install(ctx context.Context, dest string) error {
	ctx, cancel := context.WithTimeout(ctx, downloadTimeout)
	defer cancel()

	dir := filepath.Dir(dest)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	name := archiveName(in.goos, in.goarch)
	url := in.baseURL + "/" + Version + "/" + name
	want, err := in.fetchChecksum(ctx, url+".sha512")
	if err != nil {
		return err
	}

	archive, err := os.CreateTemp(dir, ".kubo-download-*")
	if err != nil {
		return err
	}
	defer func() {
		_ = archive.Close()
		_ = os.Remove(archive.Name())
	}()
	h := sha512.New()
	if err := in.fetch(ctx, url, io.MultiWriter(archive, h)); err != nil {
		return err
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != want {
		return fmt.Errorf("checksum mismatch for %s: got sha512 %s, published %s", name, got, want)
	}
	if _, err := archive.Seek(0, io.SeekStart); err != nil {
		return err
	}
	return extract(archive, name, "kubo/"+BinaryName(in.goos), dest)
}

// fetchChecksum downloads a .sha512 file ("<hex digest>  <file name>") and
// returns its digest.
func (in installer) fetchChecksum(ctx context.Context, url string) (string, error) {
	var b strings.Builder
	if err := in.fetch(ctx, url, &b); err != nil {
		return "", err
	}
	fields := strings.Fields(b.String())
	if len(fields) == 0 || len(fields[0]) != 2*sha512.Size {
		return "", fmt.Errorf("%s: not a SHA-512 checksum file", url)
	}
	digest := strings.ToLower(fields[0])
	if _, err := hex.DecodeString(digest); err != nil {
		return "", fmt.Errorf("%s: not a SHA-512 checksum file: %w", url, err)
	}
	return digest, nil
}

// fetch copies the body of a GET of url to w.
func (in installer) fetch(ctx context.Context, url string, w io.Writer) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	resp, err := in.client.Do(req)
	if err != nil {
		return err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("GET %s: %s", url, resp.Status)
	}
	n, err := io.Copy(w, io.LimitReader(resp.Body, maxArchiveSize+1))
	if err != nil {
		return fmt.Errorf("GET %s: %w", url, err)
	}
	if n > maxArchiveSize {
		return fmt.Errorf("GET %s: larger than %d bytes", url, maxArchiveSize)
	}
	return nil
}

// extract writes the archive entry named entry to dest (mode 0755), through
// a temporary file in dest's directory renamed into place once complete.
// The archive is a zip file if name ends in .zip and a gzipped tarball
// otherwise.
func extract(archive *os.File, name, entry, dest string) error {
	var src io.Reader
	if strings.HasSuffix(name, ".zip") {
		info, err := archive.Stat()
		if err != nil {
			return err
		}
		zr, err := zip.NewReader(archive, info.Size())
		if err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		f, err := zr.Open(entry)
		if err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		defer func() { _ = f.Close() }()
		src = f
	} else {
		gz, err := gzip.NewReader(bufio.NewReader(archive))
		if err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		tr := tar.NewReader(gz)
		for {
			hdr, err := tr.Next()
			if errors.Is(err, io.EOF) {
				return fmt.Errorf("%s: no %s in the archive", name, entry)
			}
			if err != nil {
				return fmt.Errorf("%s: %w", name, err)
			}
			if hdr.Typeflag == tar.TypeReg && hdr.Name == entry {
				break
			}
		}
		src = tr
	}

	tmp, err := os.CreateTemp(filepath.Dir(dest), ".ipfs-*")
	if err != nil {
		return err
	}
	_, err = io.Copy(tmp, io.LimitReader(src, maxArchiveSize))
	err = errors.Join(err, tmp.Chmod(0o755), tmp.Close())
	if err == nil {
		err = os.Rename(tmp.Name(), dest)
	}
	if err != nil {
		_ = os.Remove(tmp.Name())
		return fmt.Errorf("extract %s from %s: %w", entry, name, err)
	}
	return nil
}
