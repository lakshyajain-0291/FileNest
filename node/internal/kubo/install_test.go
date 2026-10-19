package kubo

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha512"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

// zipArchive returns a zip file holding files (name → content).
func zipArchive(t *testing.T, files map[string]string) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for name, content := range files {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write([]byte(content)); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

// tarGzArchive returns a gzipped tarball holding files (name → content).
func tarGzArchive(t *testing.T, files map[string]string) []byte {
	t.Helper()
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)
	if err := tw.WriteHeader(&tar.Header{Name: "kubo/", Typeflag: tar.TypeDir, Mode: 0o755}); err != nil {
		t.Fatal(err)
	}
	for name, content := range files {
		hdr := &tar.Header{Name: name, Typeflag: tar.TypeReg, Mode: 0o755, Size: int64(len(content))}
		if err := tw.WriteHeader(hdr); err != nil {
			t.Fatal(err)
		}
		if _, err := tw.Write([]byte(content)); err != nil {
			t.Fatal(err)
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

// releaseServer serves archive as the release archive name of Version,
// with sum as its .sha512 file.
func releaseServer(t *testing.T, name string, archive []byte, sum string) *httptest.Server {
	t.Helper()
	mux := http.NewServeMux()
	mux.HandleFunc("/"+Version+"/"+name, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write(archive)
	})
	mux.HandleFunc("/"+Version+"/"+name+".sha512", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(sum + "  " + name + "\n"))
	})
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv
}

func sha512Hex(b []byte) string {
	h := sha512.Sum512(b)
	return hex.EncodeToString(h[:])
}

// dirEntries lists the names in dir.
func dirEntries(t *testing.T, dir string) []string {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	names := make([]string, len(entries))
	for i, e := range entries {
		names[i] = e.Name()
	}
	return names
}

func TestInstall(t *testing.T) {
	const binary = "the ipfs executable"
	for _, tc := range []struct {
		goos    string
		archive func(*testing.T, map[string]string) []byte
		entry   string
	}{
		{"windows", zipArchive, "kubo/ipfs.exe"},
		{"linux", tarGzArchive, "kubo/ipfs"},
	} {
		t.Run(tc.goos, func(t *testing.T) {
			name := archiveName(tc.goos, "amd64")
			archive := tc.archive(t, map[string]string{
				"kubo/README.md": "readme",
				tc.entry:         binary,
			})
			srv := releaseServer(t, name, archive, sha512Hex(archive))
			in := installer{client: srv.Client(), baseURL: srv.URL, goos: tc.goos, goarch: "amd64"}
			dir := t.TempDir()
			dest := filepath.Join(dir, "bin", BinaryName(tc.goos))

			if err := in.install(context.Background(), dest); err != nil {
				t.Fatalf("install: %v", err)
			}
			got, err := os.ReadFile(dest)
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != binary {
				t.Errorf("installed %q, want %q", got, binary)
			}
			if names := dirEntries(t, filepath.Dir(dest)); len(names) != 1 {
				t.Errorf("bin holds %v, want only %s", names, BinaryName(tc.goos))
			}
		})
	}
}

func TestInstallRejectsChecksumMismatch(t *testing.T) {
	for _, goos := range []string{"windows", "linux"} {
		t.Run(goos, func(t *testing.T) {
			entry := "kubo/" + BinaryName(goos)
			var archive []byte
			if goos == "windows" {
				archive = zipArchive(t, map[string]string{entry: "binary"})
			} else {
				archive = tarGzArchive(t, map[string]string{entry: "binary"})
			}
			name := archiveName(goos, "arm64")
			srv := releaseServer(t, name, archive, sha512Hex([]byte("another archive")))
			in := installer{client: srv.Client(), baseURL: srv.URL, goos: goos, goarch: "arm64"}
			dir := filepath.Join(t.TempDir(), "bin")

			err := in.install(context.Background(), filepath.Join(dir, BinaryName(goos)))
			if err == nil || !strings.Contains(err.Error(), "checksum mismatch") {
				t.Fatalf("install: %v, want a checksum mismatch", err)
			}
			if names := dirEntries(t, dir); len(names) != 0 {
				t.Errorf("a failed install left %v behind", names)
			}
		})
	}
}

func TestInstallFailures(t *testing.T) {
	archive := zipArchive(t, map[string]string{"kubo/README.md": "no binary"})
	name := archiveName("windows", "amd64")
	for _, tc := range []struct {
		desc string
		sum  string
		want string
	}{
		{"archive without the binary", sha512Hex(archive), "kubo/ipfs.exe"},
		{"malformed checksum file", "not-a-digest", "not a SHA-512 checksum file"},
	} {
		t.Run(tc.desc, func(t *testing.T) {
			srv := releaseServer(t, name, archive, tc.sum)
			in := installer{client: srv.Client(), baseURL: srv.URL, goos: "windows", goarch: "amd64"}
			dir := filepath.Join(t.TempDir(), "bin")
			err := in.install(context.Background(), filepath.Join(dir, "ipfs.exe"))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("install: %v, want an error mentioning %q", err, tc.want)
			}
			if names := dirEntries(t, dir); len(names) != 0 {
				t.Errorf("a failed install left %v behind", names)
			}
		})
	}

	t.Run("missing release", func(t *testing.T) {
		srv := httptest.NewServer(http.NotFoundHandler())
		t.Cleanup(srv.Close)
		in := installer{client: srv.Client(), baseURL: srv.URL, goos: "linux", goarch: "amd64"}
		err := in.install(context.Background(), filepath.Join(t.TempDir(), "bin", "ipfs"))
		if err == nil || !strings.Contains(err.Error(), "404") {
			t.Fatalf("install: %v, want a 404", err)
		}
	})
}

// TestStartReportsUnreachableDownload checks that a missing binary that
// cannot be downloaded fails Start with an error telling the user where to
// put one.
func TestStartReportsUnreachableDownload(t *testing.T) {
	home := t.TempDir()
	ctx, cancel := context.WithCancel(context.Background())
	cancel() // offline: every request fails at once
	_, err := Start(ctx, Config{
		Home:        home,
		SwarmKey:    strings.Repeat("ab", 32),
		SwarmListen: "/ip4/127.0.0.1/tcp/0",
		APIPort:     5001,
	})
	want := filepath.Join(home, "bin", BinaryName(runtime.GOOS))
	if err == nil || !strings.Contains(err.Error(), "place the ipfs executable") || !strings.Contains(err.Error(), want) {
		t.Fatalf("Start: %v, want an error telling to place the executable at %s", err, want)
	}
}
