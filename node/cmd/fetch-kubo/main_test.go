package main

import (
	"bytes"
	"context"
	"errors"
	"path/filepath"
	"strings"
	"testing"
)

func TestRunInstallsForTheTarget(t *testing.T) {
	for _, tc := range []struct{ goos, file string }{{"windows", "ipfs.exe"}, {"linux", "ipfs"}, {"darwin", "ipfs"}} {
		t.Run(tc.goos, func(t *testing.T) {
			out := filepath.Join(t.TempDir(), "new", "dir")
			var got []string
			install := func(_ context.Context, dest, goos, goarch string) error {
				got = []string{dest, goos, goarch}
				return nil
			}
			var stdout bytes.Buffer
			err := run(t.Context(), []string{"-os", tc.goos, "-arch", "arm64", "-out", out}, &stdout, install)
			if err != nil {
				t.Fatal(err)
			}
			want := []string{filepath.Join(out, tc.file), tc.goos, "arm64"}
			if strings.Join(got, "|") != strings.Join(want, "|") {
				t.Errorf("install(%q), want %q", got, want)
			}
			if !strings.Contains(stdout.String(), want[0]) {
				t.Errorf("output %q does not name %s", stdout.String(), want[0])
			}
		})
	}
}

func TestRunNeedsOut(t *testing.T) {
	install := func(context.Context, string, string, string) error { t.Fatal("installed"); return nil }
	if err := run(t.Context(), nil, &bytes.Buffer{}, install); err == nil || !strings.Contains(err.Error(), "-out") {
		t.Errorf("run without -out = %v", err)
	}
}

func TestRunReportsInstallErrors(t *testing.T) {
	boom := errors.New("checksum mismatch")
	install := func(context.Context, string, string, string) error { return boom }
	if err := run(t.Context(), []string{"-out", t.TempDir()}, &bytes.Buffer{}, install); !errors.Is(err, boom) {
		t.Errorf("run = %v, want the install error", err)
	}
}
