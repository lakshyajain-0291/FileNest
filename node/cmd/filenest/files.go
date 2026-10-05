package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"

	"github.com/lakshyajain-0291/FileNest/node/internal/app/client"
)

// Upload batching: one request carries at most this many files or bytes
// (a single larger file goes alone), so a large folder neither opens
// thousands of files at once nor makes one huge request.
const (
	batchFiles = 32
	batchBytes = 32 << 20
)

// localFile is a file found by add.
type localFile struct {
	path string
	size int64
}

func (c *cli) add(ctx context.Context, args []string) error {
	flags := c.flagSet("add")
	paths, err := c.parse(flags, args)
	if err != nil {
		return err
	}
	if err := expectArgs(flags, paths, 1, -1, "the files or folders to add"); err != nil {
		return err
	}
	files, hidden, err := collectFiles(paths)
	if err != nil {
		return err
	}
	cl, err := c.client()
	if err != nil {
		return err
	}

	var t tally
	for len(files) > 0 {
		n := batchSize(files)
		if err := c.uploadBatch(ctx, cl, files[:n], &t); err != nil {
			return err
		}
		files = files[n:]
	}
	summary := fmt.Sprintf("%d indexed, %d already in the network, %d failed", t.indexed, t.duplicate, t.failed)
	if hidden > 0 {
		summary += fmt.Sprintf("; %d hidden files skipped", hidden)
	}
	fmt.Fprintln(c.stdout, summary+".")
	if t.failed > 0 {
		return fmt.Errorf("%d of %d files could not be added", t.failed, t.indexed+t.duplicate+t.failed)
	}
	return nil
}

// collectFiles expands paths into the regular files to add: files as given
// and the files under directories, recursively, skipping hidden entries
// (names starting with "."). It returns how many hidden entries it skipped.
func collectFiles(paths []string) (files []localFile, hidden int, err error) {
	for _, root := range paths {
		info, err := os.Stat(root)
		if err != nil {
			return nil, 0, fmt.Errorf("%s: %w", root, errors.Unwrap(err))
		}
		if !info.IsDir() {
			files = append(files, localFile{root, info.Size()})
			continue
		}
		err = filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if path != root && strings.HasPrefix(d.Name(), ".") {
				hidden++
				if d.IsDir() {
					return filepath.SkipDir
				}
				return nil
			}
			if d.IsDir() {
				return nil
			}
			// Follow symbolic links to files; skip devices, sockets and
			// links to directories.
			fi, err := os.Stat(path)
			if err != nil || !fi.Mode().IsRegular() {
				return nil
			}
			files = append(files, localFile{path, fi.Size()})
			return nil
		})
		if err != nil {
			return nil, 0, err
		}
	}
	return files, hidden, nil
}

// batchSize is how many of files go in the next request.
func batchSize(files []localFile) int {
	var bytes int64
	for i, f := range files {
		bytes += f.size
		if i == batchFiles || (i > 0 && bytes > batchBytes) {
			return i
		}
	}
	return len(files)
}

// tally counts add outcomes.
type tally struct{ indexed, duplicate, failed int }

// uploadBatch adds batch in one request and prints one line per file. A
// request rejected as too large is retried one file at a time. Errors that
// concern the whole node (unreachable, no token) are returned.
func (c *cli) uploadBatch(ctx context.Context, cl *client.Client, batch []localFile, t *tally) error {
	var (
		open    []localFile
		uploads []client.Upload
	)
	for _, f := range batch {
		file, err := os.Open(f.path)
		if err != nil {
			c.printOutcome(t, f.path, "failed", "", errors.Unwrap(err).Error())
			continue
		}
		defer file.Close()
		open = append(open, f)
		uploads = append(uploads, client.Upload{Name: filepath.Base(f.path), Body: file})
	}
	if len(uploads) == 0 {
		return nil
	}
	results, err := cl.Add(ctx, uploads)
	if apiErr, ok := errors.AsType[*client.Error](err); ok && apiErr.StatusCode == http.StatusRequestEntityTooLarge {
		if len(open) == 1 {
			c.printOutcome(t, open[0].path, "failed", "", "larger than the node accepts")
			return nil
		}
		for _, f := range open {
			if err := c.uploadBatch(ctx, cl, []localFile{f}, t); err != nil {
				return err
			}
		}
		return nil
	}
	if err != nil {
		return err
	}
	for i, r := range results {
		c.printOutcome(t, open[i].path, r.Status, r.CID, r.Error)
	}
	return nil
}

func (c *cli) printOutcome(t *tally, path, status, cid, detail string) {
	switch status {
	case "indexed":
		t.indexed++
	case "duplicate":
		t.duplicate++
		detail = "already in the network; this node is now also a source"
	default:
		t.failed++
	}
	line := fmt.Sprintf("%-9s  %s", status, path)
	if cid != "" {
		line += "  " + cid
	}
	if detail != "" {
		line += "  (" + detail + ")"
	}
	fmt.Fprintln(c.stdout, line)
}

// previewWorkers bounds concurrent preview requests of one search.
const previewWorkers = 4

func (c *cli) search(ctx context.Context, args []string) error {
	flags := c.flagSet("search")
	var threshold *float64
	flags.Func("threshold", "similarity `threshold` in [-1, 1]; lower finds more, less similar files "+
		"(default: the network's)", func(s string) error {
		v, err := strconv.ParseFloat(s, 64)
		if err != nil || v < -1 || v > 1 {
			return errors.New("want a number in [-1, 1]")
		}
		threshold = &v
		return nil
	})
	limit := flags.Int("limit", 10, "maximum `number` of results; 0 for all")
	words, err := c.parse(flags, args)
	if err != nil {
		return err
	}
	if err := expectArgs(flags, words, 1, -1, "the text to search for"); err != nil {
		return err
	}
	if *limit < 0 {
		return &usageError{command: "search", err: errors.New("--limit must not be negative")}
	}
	text := strings.Join(words, " ")
	cl, err := c.client()
	if err != nil {
		return err
	}
	res, err := cl.Search(ctx, client.SearchRequest{Text: text, Threshold: threshold, Limit: limit})
	if err != nil {
		return err
	}
	if !res.Complete {
		fmt.Fprintln(c.stderr, "warning: part of the network did not answer; some results may be missing.")
	}
	if len(res.Hits) == 0 {
		fmt.Fprintf(c.stdout, "No files match %q at threshold %.2f. Try a lower --threshold.\n", text, res.Threshold)
		return nil
	}
	fmt.Fprintf(c.stdout, "%d results for %q (threshold %.2f, %.0f ms):\n\n", len(res.Hits), text, res.Threshold, res.TookMs)
	previews := fetchPreviews(ctx, cl, res.Hits)
	for i, h := range res.Hits {
		p := previews[i]
		name := h.Name
		if name == "" {
			name = p.Name
		}
		if name == "" {
			fmt.Fprintf(c.stdout, "%3d. %.3f  %s\n", i+1, h.Similarity, h.CID)
		} else {
			fmt.Fprintf(c.stdout, "%3d. %.3f  %s\n          %s\n", i+1, h.Similarity, name, h.CID)
		}
		if snippet := oneLine(p.Snippet, 100); snippet != "" {
			fmt.Fprintf(c.stdout, "          %s\n", snippet)
		}
	}
	return nil
}

// fetchPreviews gets the previews of hits concurrently; a preview that
// fails is left empty (the hit is still shown).
func fetchPreviews(ctx context.Context, cl *client.Client, hits []client.Hit) []client.Preview {
	out := make([]client.Preview, len(hits))
	next := make(chan int)
	var wg sync.WaitGroup
	for range min(previewWorkers, len(hits)) {
		wg.Go(func() {
			for i := range next {
				if p, err := cl.Preview(ctx, hits[i].CID); err == nil {
					out[i] = p
				}
			}
		})
	}
	for i := range hits {
		next <- i
	}
	close(next)
	wg.Wait()
	return out
}

// oneLine collapses whitespace in s and shortens it to at most n runes.
func oneLine(s string, n int) string {
	s = strings.Join(strings.Fields(s), " ")
	if r := []rune(s); len(r) > n {
		return string(r[:n-1]) + "…"
	}
	return s
}

func (c *cli) get(ctx context.Context, args []string) error {
	flags := c.flagSet("get")
	out := flags.String("out", "", "`file` to write, or - for standard output (default: the file's name, or its CID)")
	rest, err := c.parse(flags, args)
	if err != nil {
		return err
	}
	if err := expectArgs(flags, rest, 1, 1, "the CID of the file"); err != nil {
		return err
	}
	cid := rest[0]
	cl, err := c.client()
	if err != nil {
		return err
	}
	content, err := cl.Get(ctx, cid)
	if err != nil {
		return err
	}
	defer content.Body.Close()
	if *out == "-" {
		_, err := io.Copy(c.stdout, content.Body)
		return err
	}

	path, flag := *out, os.O_WRONLY|os.O_CREATE|os.O_TRUNC
	if path == "" {
		// A name chosen by the node never replaces an existing file.
		path, flag = content.Name, os.O_WRONLY|os.O_CREATE|os.O_EXCL
		if path == "" {
			path = cid
		}
	}
	f, err := os.OpenFile(path, flag, 0o644)
	if errors.Is(err, fs.ErrExist) {
		return fmt.Errorf("%s already exists: choose a file name with --out", path)
	}
	if err != nil {
		return err
	}
	n, err := io.Copy(f, content.Body)
	if err = errors.Join(err, f.Close()); err != nil {
		return errors.Join(fmt.Errorf("download %s: %w", cid, err), os.Remove(path))
	}
	fmt.Fprintf(c.stdout, "Saved %s (%s).\n", path, humanBytes(n))
	return nil
}

// humanBytes formats a byte count for people.
func humanBytes(n int64) string {
	const unit = 1024
	if n < unit {
		return fmt.Sprintf("%d bytes", n)
	}
	div, exp := int64(unit), 0
	for m := n / unit; m >= unit; m /= unit {
		div *= unit
		exp++
	}
	return fmt.Sprintf("%.1f %cB", float64(n)/float64(div), "KMGTPE"[exp])
}

func (c *cli) status(ctx context.Context, args []string) error {
	flags := c.flagSet("status")
	rest, err := c.parse(flags, args)
	if err != nil {
		return err
	}
	if err := expectArgs(flags, rest, 0, 0, ""); err != nil {
		return err
	}
	cl, err := c.client()
	if err != nil {
		return err
	}
	s, err := cl.Status(ctx)
	if err != nil {
		return err
	}
	w := c.stdout
	fmt.Fprintf(w, "Node          %s (FileNest %s)\n", cl.URL(), s.Version)
	fmt.Fprintf(w, "Network       %s\n", s.Network)
	fmt.Fprintf(w, "Peer ID       %s\n", s.PeerID)
	fmt.Fprintf(w, "Peers         %d connected\n", s.ConnectedPeers)
	fmt.Fprintf(w, "Embedder      %s\n", health(s.Health.Embedder, map[string]string{
		"unavailable": "the embedding service does not answer: adding files and searching fail until it is back",
		"wrong-model": "the embedding service serves another model than the network's: ask the network's operator",
	}))
	fmt.Fprintf(w, "IPFS          %s\n", health(s.Health.IPFS, map[string]string{
		"unavailable": "the node's IPFS does not answer: restart the node",
	}))
	fmt.Fprintf(w, "Model         %s (%d dimensions)\n", s.Model, s.Dimension)
	fmt.Fprintf(w, "Index         depth %d, %d replicas, %d root vectors; this node hosts %d nodes with %d entries\n",
		s.MaxDepth, s.Replication, s.RootVectors, s.HostedNodes, s.HostedEntries)
	fmt.Fprintf(w, "Library       %d files added through this node\n", s.LibraryFiles)
	fmt.Fprintf(w, "Threshold     %.2f by default\n", s.DefaultThreshold)
	if len(s.Addresses) > 0 {
		fmt.Fprintln(w, "Addresses")
		for _, a := range s.Addresses {
			fmt.Fprintf(w, "  %s\n", a)
		}
	}
	return nil
}

// health renders a dependency's health with the remedy for a problem.
func health(state string, remedies map[string]string) string {
	if remedy, ok := remedies[state]; ok {
		return state + ": " + remedy
	}
	return state
}
