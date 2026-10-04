package overlay

import (
	"errors"
	"math/big"
	"slices"
	"strings"
	"testing"

	"github.com/lakshyajain-0291/FileNest/node/internal/network"
)

func TestParseCredit(t *testing.T) {
	valid := map[string]*big.Rat{
		"1":     big.NewRat(1, 1),
		"0":     new(big.Rat),
		"1/3":   big.NewRat(1, 3),
		"2/4":   big.NewRat(1, 2),
		"1/105": big.NewRat(1, 105),
	}
	for s, want := range valid {
		got, err := parseCredit(s)
		if err != nil || got.Cmp(want) != 0 {
			t.Errorf("parseCredit(%q) = %v, %v; want %v", s, got, err, want)
		}
	}
	invalid := []string{"", "abc", "-1/2", "+1", "1/0", "3/2", "2", "0.5", "1e-3", "1/", "/2", "1/2/3", " 1",
		"1/" + strings.Repeat("9", maxCreditLen)}
	for _, s := range invalid {
		if _, err := parseCredit(s); !errors.Is(err, ErrInvalidArgument) {
			t.Errorf("parseCredit(%q) error = %v, want ErrInvalidArgument", s, err)
		}
	}
}

// TestCreditSplitRecoversExactlyOne follows credit down a tree with fan-outs
// 3, 7 and 1 (shares no binary fraction can represent) and back: the search
// completes on exactly the last share, and only then.
func TestCreditSplitRecoversExactlyOne(t *testing.T) {
	col := newCollector()
	level1 := split(big.NewRat(1, 1), 3)
	var shares []*big.Rat
	for range 3 {
		level2 := split(level1, 7)
		for range 7 {
			shares = append(shares, split(level2, 1))
		}
	}
	for i, s := range shares {
		select {
		case <-col.done():
			t.Fatalf("complete after %d of %d shares", i, len(shares))
		default:
		}
		// Shares cross the wire in their textual form.
		wire, err := parseCredit(s.RatString())
		if err != nil {
			t.Fatalf("share %s does not round-trip: %v", s.RatString(), err)
		}
		if err := col.deliver(wire, nil, 0); err != nil {
			t.Fatalf("deliver share %d: %v", i, err)
		}
	}
	select {
	case <-col.done():
	default:
		t.Fatal("not complete after all shares")
	}
	if res := col.result(0); !res.Complete || res.FailedBranches != 0 {
		t.Errorf("result = %+v, want complete", res)
	}
	if err := col.deliver(shares[0], nil, 0); !errors.Is(err, ErrInvalidArgument) {
		t.Errorf("credit beyond 1 accepted: %v", err)
	}
}

func TestCollectorCountsFailedBranches(t *testing.T) {
	col := newCollector()
	share := split(big.NewRat(1, 1), 4)
	if err := col.deliver(times(share, 1), nil, 0); err != nil {
		t.Fatal(err)
	}
	// A node that could not reach 3 of 4 children returns their credit.
	if err := col.deliver(times(share, 3), nil, 3); err != nil {
		t.Fatal(err)
	}
	select {
	case <-col.done():
	default:
		t.Fatal("not complete after all credit returned")
	}
	if res := col.result(0); res.Complete || res.FailedBranches != 3 {
		t.Errorf("result = %+v, want incomplete with 3 failed branches", res)
	}
}

func TestCollectorPartialResultIsIncomplete(t *testing.T) {
	col := newCollector()
	if err := col.deliver(big.NewRat(1, 2), []Match{{CID: "a", Similarity: 0.9}}, 0); err != nil {
		t.Fatal(err)
	}
	res := col.result(0)
	if res.Complete || len(res.Matches) != 1 {
		t.Errorf("result = %+v, want one match, incomplete", res)
	}
}

func TestCollectorMergesAndRanks(t *testing.T) {
	col := newCollector()
	p := func(s string) network.PeerID { return network.PeerID(s) }
	first := []Match{
		{CID: "b", Similarity: 0.8, Origins: []network.PeerID{p("x")}},
		{CID: "c", Similarity: 0.95, Origins: []network.PeerID{p("y")}},
		{CID: "e", Similarity: 0.8, Origins: []network.PeerID{p("z")}},
		{CID: "a", Similarity: 0.8, Origins: []network.PeerID{p("z")}},
	}
	second := []Match{
		{CID: "b", Similarity: 0.85, Origins: []network.PeerID{p("w"), p("x")}},
		{CID: "d", Similarity: 0.5, Origins: []network.PeerID{p("x")}},
	}
	if err := col.deliver(big.NewRat(1, 2), first, 0); err != nil {
		t.Fatal(err)
	}
	if err := col.deliver(big.NewRat(1, 2), second, 0); err != nil {
		t.Fatal(err)
	}

	res := col.result(0)
	var order []string
	for _, m := range res.Matches {
		order = append(order, m.CID)
	}
	if want := []string{"c", "b", "a", "e", "d"}; !slices.Equal(order, want) {
		t.Errorf("order %v, want %v (similarity descending, CID ascending on ties)", order, want)
	}
	b := res.Matches[1]
	if b.Similarity != 0.85 || !slices.Equal(b.Origins, []network.PeerID{p("x"), p("w")}) {
		t.Errorf("merged b = %+v, want similarity 0.85 and origins [x w]", b)
	}
	if limited := col.result(2); len(limited.Matches) != 2 || limited.Matches[0].CID != "c" {
		t.Errorf("limit 2 = %+v", limited.Matches)
	}
}
