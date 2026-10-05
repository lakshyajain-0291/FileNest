package httpapi

import (
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/service"
)

// JSON shapes of the OpenAPI schemas. Arrays are never null: nil slices
// become empty arrays so clients can iterate without checks.

type addResultJSON struct {
	Name   string            `json:"name"`
	CID    string            `json:"cid,omitempty"`
	Size   int64             `json:"size"`
	Status service.AddStatus `json:"status"`
	Error  string            `json:"error,omitempty"`
}

type filesJSON[T any] struct {
	Files []T `json:"files"`
}

type libraryEntryJSON struct {
	Name    string            `json:"name"`
	CID     string            `json:"cid"`
	Size    int64             `json:"size"`
	Status  service.AddStatus `json:"status"`
	AddedAt time.Time         `json:"addedAt"`
}

type hitJSON struct {
	CID        string   `json:"cid"`
	Similarity float64  `json:"similarity"`
	Origins    []string `json:"origins"`
	Name       string   `json:"name,omitempty"`
}

type searchResultJSON struct {
	Query     string    `json:"query"`
	Threshold float64   `json:"threshold"`
	Complete  bool      `json:"complete"`
	Hits      []hitJSON `json:"hits"`
	TookMs    float64   `json:"tookMs"`
}

type previewJSON struct {
	CID       string `json:"cid"`
	Name      string `json:"name,omitempty"`
	Size      int64  `json:"size"`
	MediaType string `json:"mediaType,omitempty"`
	Snippet   string `json:"snippet"`
}

type healthJSON struct {
	Embedder service.Health `json:"embedder"`
	IPFS     service.Health `json:"ipfs"`
}

type statusJSON struct {
	Version          string     `json:"version"`
	PeerID           string     `json:"peerId"`
	Network          string     `json:"network"`
	Addresses        []string   `json:"addresses"`
	ConnectedPeers   int        `json:"connectedPeers"`
	Peers            []string   `json:"peers"`
	Model            string     `json:"model"`
	Dimension        int        `json:"dimension"`
	MaxDepth         int        `json:"maxDepth"`
	Replication      int        `json:"replication"`
	DefaultThreshold float64    `json:"defaultThreshold"`
	RootVectors      int        `json:"rootVectors"`
	HostedNodes      int        `json:"hostedNodes"`
	HostedEntries    int        `json:"hostedEntries"`
	LibraryFiles     int        `json:"libraryFiles"`
	Health           healthJSON `json:"health"`
}

func nonNil(s []string) []string {
	if s == nil {
		return []string{}
	}
	return s
}

func toAddResult(r service.AddResult) addResultJSON {
	return addResultJSON{Name: r.Name, CID: r.CID, Size: r.Size, Status: r.Status, Error: r.Error}
}

func toLibrary(entries []service.LibraryEntry) filesJSON[libraryEntryJSON] {
	out := make([]libraryEntryJSON, len(entries))
	for i, e := range entries {
		out[i] = libraryEntryJSON{Name: e.Name, CID: e.CID, Size: e.Size, Status: e.Status, AddedAt: e.AddedAt}
	}
	return filesJSON[libraryEntryJSON]{Files: out}
}

func toSearchResult(r service.SearchResult) searchResultJSON {
	hits := make([]hitJSON, len(r.Hits))
	for i, h := range r.Hits {
		hits[i] = hitJSON{CID: h.CID, Similarity: h.Similarity, Origins: nonNil(h.Origins), Name: h.Name}
	}
	return searchResultJSON{
		Query:     r.Query,
		Threshold: r.Threshold,
		Complete:  r.Complete,
		Hits:      hits,
		TookMs:    float64(r.Took) / float64(time.Millisecond),
	}
}

func toPreview(p service.Preview) previewJSON {
	return previewJSON{CID: p.CID, Name: p.Name, Size: p.Size, MediaType: p.MediaType, Snippet: p.Snippet}
}

func toStatus(s service.Status) statusJSON {
	return statusJSON{
		Version:          s.Version,
		PeerID:           s.PeerID,
		Network:          s.Network,
		Addresses:        nonNil(s.Addresses),
		ConnectedPeers:   s.ConnectedPeers,
		Peers:            nonNil(s.Peers),
		Model:            s.Model,
		Dimension:        s.Dimension,
		MaxDepth:         s.MaxDepth,
		Replication:      s.Replication,
		DefaultThreshold: s.DefaultThreshold,
		RootVectors:      s.RootVectors,
		HostedNodes:      s.HostedNodes,
		HostedEntries:    s.HostedEntries,
		LibraryFiles:     s.LibraryFiles,
		Health:           healthJSON{Embedder: s.Embedder, IPFS: s.IPFS},
	}
}
