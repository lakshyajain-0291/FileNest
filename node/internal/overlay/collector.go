package overlay

import (
	"cmp"
	"math/big"
	"slices"
	"strings"
	"sync"
)

// collector accumulates the RESULTs of one search and detects its end by
// weight throwing: the client hands out credit 1, every node splits its
// credit evenly among the branches it forwards and returns the rest, so the
// search is complete exactly when the returned credit sums to 1. Credit is
// an exact rational, so rounding can neither end a search early nor keep it
// from ending.
type collector struct {
	mu        sync.Mutex
	recovered *big.Rat
	failed    int
	matches   map[string]Match
	complete  chan struct{} // closed when recovered reaches 1
}

func newCollector() *collector {
	return &collector{
		recovered: new(big.Rat),
		matches:   make(map[string]Match),
		complete:  make(chan struct{}),
	}
}

// done is closed once all credit has been recovered.
func (c *collector) done() <-chan struct{} { return c.complete }

// deliver records one RESULT: its credit, its matches (merged by CID, with
// the highest similarity and the union of origins) and the branches it
// reports as unreachable. Credit beyond what is outstanding can only come
// from a faulty or duplicated message and is rejected, so a search never
// completes on credit it did not hand out.
func (c *collector) deliver(credit *big.Rat, matches []Match, failed int) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	total := new(big.Rat).Add(c.recovered, credit)
	one := big.NewRat(1, 1)
	if total.Cmp(one) > 0 {
		outstanding := new(big.Rat).Sub(one, c.recovered)
		return invalidf("credit %s exceeds the outstanding %s", credit.RatString(), outstanding.RatString())
	}
	wasComplete := c.recovered.Cmp(one) == 0
	c.recovered = total
	c.failed += failed
	for _, m := range matches {
		if prev, ok := c.matches[m.CID]; ok {
			m.Similarity = max(m.Similarity, prev.Similarity)
			m.Origins, _ = union(prev.Origins, m.Origins)
		}
		c.matches[m.CID] = m
	}
	if !wasComplete && total.Cmp(one) == 0 {
		close(c.complete)
	}
	return nil
}

// result returns the matches ranked by similarity, highest first (ties by
// CID), truncated to limit unless it is 0. The result is complete when all
// credit came back and no branch failed.
func (c *collector) result(limit int) SearchResult {
	c.mu.Lock()
	defer c.mu.Unlock()
	ms := make([]Match, 0, len(c.matches))
	for _, m := range c.matches {
		ms = append(ms, m)
	}
	slices.SortFunc(ms, func(a, b Match) int {
		if s := cmp.Compare(b.Similarity, a.Similarity); s != 0 {
			return s
		}
		return strings.Compare(a.CID, b.CID)
	})
	if limit > 0 && len(ms) > limit {
		ms = ms[:limit]
	}
	return SearchResult{
		Matches:        ms,
		Complete:       c.recovered.Cmp(big.NewRat(1, 1)) == 0 && c.failed == 0,
		FailedBranches: c.failed,
	}
}
