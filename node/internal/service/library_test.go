package service

import (
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"sync"
	"testing"
	"time"
)

func TestLibraryMissingFileIsEmpty(t *testing.T) {
	l, err := openLibrary(filepath.Join(t.TempDir(), "library.json"))
	if err != nil {
		t.Fatal(err)
	}
	if got := l.list(); len(got) != 0 {
		t.Fatalf("list = %v, want empty", got)
	}
}

func TestLibraryPersistsNewestFirst(t *testing.T) {
	path := filepath.Join(t.TempDir(), "home", "library.json") // directory created on first put
	l, err := openLibrary(path)
	if err != nil {
		t.Fatal(err)
	}
	t0 := time.Date(2026, 10, 5, 12, 0, 0, 0, time.UTC)
	for i, e := range []LibraryEntry{
		{Name: "a.txt", CID: "cid-a", Size: 1, Status: Indexed, AddedAt: t0},
		{Name: "b.txt", CID: "cid-b", Size: 2, Status: Duplicate, AddedAt: t0.Add(time.Minute)},
		// Added again under another name: replaces the first entry.
		{Name: "a-again.txt", CID: "cid-a", Size: 1, Status: Duplicate, AddedAt: t0.Add(2 * time.Minute)},
	} {
		if err := l.put(e); err != nil {
			t.Fatalf("put %d: %v", i, err)
		}
	}
	want := []LibraryEntry{
		{Name: "a-again.txt", CID: "cid-a", Size: 1, Status: Duplicate, AddedAt: t0.Add(2 * time.Minute)},
		{Name: "b.txt", CID: "cid-b", Size: 2, Status: Duplicate, AddedAt: t0.Add(time.Minute)},
	}
	if got := l.list(); !reflect.DeepEqual(got, want) {
		t.Fatalf("list = %+v, want %+v", got, want)
	}
	if l.name("cid-a") != "a-again.txt" || l.name("unknown") != "" || l.count() != 2 {
		t.Fatalf("name/count wrong: %q %q %d", l.name("cid-a"), l.name("unknown"), l.count())
	}

	reopened, err := openLibrary(path)
	if err != nil {
		t.Fatal(err)
	}
	if got := reopened.list(); !reflect.DeepEqual(got, want) {
		t.Fatalf("after reopening, list = %+v, want %+v", got, want)
	}
}

func TestLibraryConcurrentPuts(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "library.json")
	l, err := openLibrary(path)
	if err != nil {
		t.Fatal(err)
	}
	const n = 40
	var wg sync.WaitGroup
	for i := range n {
		wg.Go(func() {
			e := LibraryEntry{Name: fmt.Sprint(i), CID: fmt.Sprint("cid-", i), Status: Indexed, AddedAt: time.Now()}
			if err := l.put(e); err != nil {
				t.Error(err)
			}
			l.list()
			l.name(e.CID)
		})
	}
	wg.Wait()

	reopened, err := openLibrary(path)
	if err != nil {
		t.Fatal(err)
	}
	if reopened.count() != n {
		t.Fatalf("reopened library has %d entries, want %d", reopened.count(), n)
	}
	files, _ := os.ReadDir(dir)
	if len(files) != 1 {
		t.Fatalf("directory holds %d files, want only the library (no temporary files left)", len(files))
	}
}

func TestLibraryCorruptFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "library.json")
	if err := os.WriteFile(path, []byte("{not json"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := openLibrary(path); err == nil {
		t.Fatal("openLibrary accepted a corrupt file")
	}
}

func TestLibraryFailedSaveLeavesNoTemporaryFile(t *testing.T) {
	dir := t.TempDir()
	// A non-empty directory where the library file should be makes the
	// final rename fail after the temporary file was written.
	path := filepath.Join(dir, "library.json")
	if err := os.MkdirAll(filepath.Join(path, "occupied"), 0o755); err != nil {
		t.Fatal(err)
	}
	l := &library{path: path, byCID: make(map[string]LibraryEntry)}
	if err := l.put(LibraryEntry{Name: "a.txt", CID: "cid-a", AddedAt: time.Now()}); err == nil {
		t.Fatal("put succeeded")
	}
	if files, _ := os.ReadDir(dir); len(files) != 1 {
		t.Fatalf("directory holds %d entries, want no temporary file", len(files))
	}
	// The entry stays listed although it could not be saved.
	if l.name("cid-a") != "a.txt" {
		t.Fatal("entry lost after a failed save")
	}
}
