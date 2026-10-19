package app

import (
	"fmt"
	"os"
	"sync"
)

// LogLimit is the size at which a node's log files are rotated
// (docs/TRACING.md): each takes at most twice this on disk.
const LogLimit = 32 << 20

// LogFile is an append-only log of bounded size. When a write would take
// it past its limit, the file is renamed to <path>.1, replacing the
// previous one, and a new file is started. If the rename fails (on Windows,
// another program may hold the file open), writing goes on in the same
// file and rotation is tried again after another quarter of the limit, so
// no record is lost. It is safe for concurrent use.
type LogFile struct {
	mu    sync.Mutex
	path  string
	limit int64
	next  int64 // size at which the next rotation is tried
	f     *os.File
	size  int64
}

// OpenLogFile opens the log at path for appending, creating it with
// permissions 0600 if needed.
func OpenLogFile(path string, limit int64) (*LogFile, error) {
	l := &LogFile{path: path, limit: limit, next: limit}
	if err := l.open(); err != nil {
		return nil, err
	}
	return l, nil
}

func (l *LogFile) open() error {
	f, err := os.OpenFile(l.path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		return fmt.Errorf("open log: %w", err)
	}
	info, err := f.Stat()
	if err != nil {
		f.Close()
		return fmt.Errorf("open log: %w", err)
	}
	l.f, l.size = f, info.Size()
	return nil
}

// Write appends p, rotating first if p would take the file past its limit.
// A record is never split between two files.
func (l *LogFile) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.f == nil {
		return 0, os.ErrClosed
	}
	if l.size > 0 && l.size+int64(len(p)) > l.next {
		l.rotate()
	}
	n, err := l.f.Write(p)
	l.size += int64(n)
	return n, err
}

// rotate moves the current file to <path>.1 and opens a new one. A file
// cannot be renamed while open on Windows, so it is closed first; if
// anything fails, the current path is reopened for appending.
func (l *LogFile) rotate() {
	if err := l.f.Close(); err == nil && os.Rename(l.path, l.path+".1") == nil {
		l.next = l.limit
	} else {
		l.next = l.size + l.limit/4
	}
	if err := l.open(); err != nil {
		l.f = nil
	}
}

// Close closes the file; later writes fail with os.ErrClosed.
func (l *LogFile) Close() error {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.f == nil {
		return nil
	}
	err := l.f.Close()
	l.f = nil
	return err
}
