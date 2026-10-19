package app

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func readFile(t *testing.T, path string) string {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}

func TestLogFileRotates(t *testing.T) {
	path := filepath.Join(t.TempDir(), "x.log")
	l, err := OpenLogFile(path, 10)
	if err != nil {
		t.Fatal(err)
	}
	for _, rec := range []string{"aaaa\n", "bbbb\n", "cccc\n", "dddd\n", "eeee\n"} {
		if _, err := l.Write([]byte(rec)); err != nil {
			t.Fatal(err)
		}
	}
	if err := l.Close(); err != nil {
		t.Fatal(err)
	}
	// Records are never split: each file holds whole records, at most two
	// of five bytes, and only the newest rotation is kept.
	if got := readFile(t, path); got != "eeee\n" {
		t.Errorf("current file = %q, want the last record", got)
	}
	if got := readFile(t, path+".1"); got != "cccc\ndddd\n" {
		t.Errorf("rotated file = %q, want the two records before it", got)
	}
	if _, err := l.Write([]byte("late\n")); !errors.Is(err, os.ErrClosed) {
		t.Errorf("write after Close = %v, want os.ErrClosed", err)
	}
}

func TestLogFileAppendsToExisting(t *testing.T) {
	path := filepath.Join(t.TempDir(), "x.log")
	if err := os.WriteFile(path, []byte("old\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	l, err := OpenLogFile(path, 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := l.Write([]byte("new\n")); err != nil {
		t.Fatal(err)
	}
	l.Close()
	if got := readFile(t, path); got != "old\nnew\n" {
		t.Errorf("file = %q", got)
	}
}

func TestLogFileKeepsWritingWhenRenameFails(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "x.log")
	// A directory where the rotated file should go makes the rename fail
	// on every platform.
	if err := os.Mkdir(path+".1", 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(path+".1", "keep"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	l, err := OpenLogFile(path, 8)
	if err != nil {
		t.Fatal(err)
	}
	for range 4 {
		if _, err := l.Write([]byte("rec\n")); err != nil {
			t.Fatal(err)
		}
	}
	l.Close()
	if got := readFile(t, path); got != strings.Repeat("rec\n", 4) {
		t.Errorf("file = %q, want every record", got)
	}
}
