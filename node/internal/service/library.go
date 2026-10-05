package service

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"sync"
)

// library records the files added through this node, one entry per CID,
// in a JSON file (a list of LibraryEntry). It is safe for concurrent use.
// Every change rewrites the whole file through a temporary file and a
// rename, so a crash leaves either the old or the new library, never a
// truncated one; libraries are small (one entry per added file).
type library struct {
	path string

	mu    sync.RWMutex
	byCID map[string]LibraryEntry
}

// openLibrary loads the library at path; a missing file is an empty
// library.
func openLibrary(path string) (*library, error) {
	l := &library{path: path, byCID: make(map[string]LibraryEntry)}
	data, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return l, nil
	}
	if err != nil {
		return nil, fmt.Errorf("library: %w", err)
	}
	var entries []LibraryEntry
	if err := json.Unmarshal(data, &entries); err != nil {
		return nil, fmt.Errorf("library %s: %w", path, err)
	}
	for _, e := range entries {
		l.byCID[e.CID] = e
	}
	return l, nil
}

// put records e, replacing the entry with the same CID (a file added again
// is listed under its latest name and time), and saves the library. If
// saving fails the entry is still listed until the node restarts.
func (l *library) put(e LibraryEntry) error {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.byCID[e.CID] = e
	data, err := json.MarshalIndent(l.sorted(), "", "  ")
	if err != nil {
		return fmt.Errorf("library: %w", err)
	}
	return writeFileAtomic(l.path, data)
}

// list returns the entries, newest first.
func (l *library) list() []LibraryEntry {
	l.mu.RLock()
	defer l.mu.RUnlock()
	return l.sorted()
}

// name returns the name of the file with cid, "" if it is not in the
// library.
func (l *library) name(cid string) string {
	l.mu.RLock()
	defer l.mu.RUnlock()
	return l.byCID[cid].Name
}

func (l *library) count() int {
	l.mu.RLock()
	defer l.mu.RUnlock()
	return len(l.byCID)
}

// sorted returns the entries newest first, ties by CID; l.mu must be held.
func (l *library) sorted() []LibraryEntry {
	entries := make([]LibraryEntry, 0, len(l.byCID))
	for _, e := range l.byCID {
		entries = append(entries, e)
	}
	slices.SortFunc(entries, func(a, b LibraryEntry) int {
		return cmp.Or(b.AddedAt.Compare(a.AddedAt), cmp.Compare(a.CID, b.CID))
	})
	return entries
}

// writeFileAtomic replaces the file at path with data: it writes a
// temporary file in the same directory (a rename is atomic only within a
// file system), flushes it to disk and renames it over path.
func writeFileAtomic(path string, data []byte) (err error) {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("library: %w", err)
	}
	f, err := os.CreateTemp(dir, filepath.Base(path)+".*.tmp")
	if err != nil {
		return fmt.Errorf("library: %w", err)
	}
	defer func() {
		if err != nil {
			os.Remove(f.Name())
			err = fmt.Errorf("library: %w", err)
		}
	}()
	if _, err := f.Write(data); err != nil {
		f.Close()
		return err
	}
	if err := f.Sync(); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}
