package overlay

import (
	"math"
	"math/big"
	"strings"
	"unicode/utf8"

	"google.golang.org/protobuf/proto"

	wirev1 "github.com/lakshyajain-0291/FileNest/node/gen/filenest/api/wire/v1"
	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
	"github.com/lakshyajain-0291/FileNest/node/internal/network"
)

// ref identifies a tagging vector t_{i,d}: its key k(t,d) and depth d.
type ref struct {
	key   hierarchy.Key
	depth int
}

// queryID is the random identifier a client gives one Search.
type queryID [16]byte

// maxCreditLen bounds a credit's textual form. A legitimate credit is 1
// divided by the product of the fan-outs along a path of at most D hops, so
// it is short; the bound keeps a hostile peer from making a client do
// arithmetic on huge numbers.
const maxCreditLen = 256

// codec converts between wire.v1 messages and domain values. Peers are
// untrusted, so every decoder validates what it returns: values that reach
// the store or the hierarchy functions satisfy their preconditions. All
// errors wrap ErrInvalidArgument.
type codec struct {
	dim   int // n
	depth int // D
}

func unmarshal(b []byte, m proto.Message) error {
	if err := proto.Unmarshal(b, m); err != nil {
		return invalidf("decode %T: %v", m, err)
	}
	return nil
}

func (c codec) vector(v []float32) (hierarchy.Vector, error) {
	if err := hierarchy.Validate(v, c.dim); err != nil {
		return nil, invalidf("%v", err)
	}
	return v, nil
}

func (c codec) ref(w *wirev1.NodeRef) (ref, error) {
	key, err := hierarchy.KeyFromBytes(w.GetKey())
	if err != nil {
		return ref{}, invalidf("%v", err)
	}
	d := int(w.GetDepth())
	if d < 1 || d > c.depth {
		return ref{}, invalidf("depth %d outside [1, %d]", d, c.depth)
	}
	return ref{key: key, depth: d}, nil
}

// leaf decodes a reference that must name a depth-D vector.
func (c codec) leaf(w *wirev1.NodeRef) (hierarchy.Key, error) {
	r, err := c.ref(w)
	if err != nil {
		return hierarchy.Key{}, err
	}
	if r.depth != c.depth {
		return hierarchy.Key{}, invalidf("leaf at depth %d, want %d", r.depth, c.depth)
	}
	return r.key, nil
}

func (c codec) centroid(w *wirev1.Centroid) (hierarchy.Centroid, error) {
	v, err := c.vector(w.GetVector())
	if err != nil {
		return hierarchy.Centroid{}, err
	}
	if r := w.GetRadius(); !(r >= 0 && r <= math.Pi) {
		return hierarchy.Centroid{}, invalidf("radius %v outside [0, pi]", r)
	}
	return hierarchy.Centroid{Vector: v, Count: w.GetCount(), Radius: w.GetRadius()}, nil
}

func (c codec) state(w *wirev1.NodeState) (ref, hierarchy.Centroid, error) {
	r, err := c.ref(w.GetRef())
	if err != nil {
		return ref{}, hierarchy.Centroid{}, err
	}
	cen, err := c.centroid(w.GetCentroid())
	return r, cen, err
}

func (c codec) entry(w *wirev1.Entry) (string, entry, error) {
	if err := validCID(w.GetCid()); err != nil {
		return "", entry{}, err
	}
	e, err := c.vector(w.GetEmbedding())
	if err != nil {
		return "", entry{}, err
	}
	origins, err := peerIDs(w.GetOrigins())
	if err != nil {
		return "", entry{}, err
	}
	if len(origins) == 0 {
		return "", entry{}, invalidf("entry %q has no origin", w.GetCid())
	}
	return w.GetCid(), entry{embedding: e, origins: origins}, nil
}

// child decodes a child of parent: a node exactly one depth below it,
// which makes parent a routing node.
func (c codec) child(parent ref, w *wirev1.NodeState) (hierarchy.Candidate, error) {
	r, state, err := c.state(w)
	if err != nil {
		return hierarchy.Candidate{}, err
	}
	if r.depth != parent.depth+1 {
		return hierarchy.Candidate{}, invalidf("child at depth %d below a node at depth %d", r.depth, parent.depth)
	}
	return hierarchy.Candidate{Key: r.key, Centroid: state}, nil
}

// leafEntry decodes an entry of parent, which must be a leaf.
func (c codec) leafEntry(parent ref, w *wirev1.Entry) (keyedEntry, error) {
	if parent.depth != c.depth {
		return keyedEntry{}, invalidf("entry at depth %d, want %d", parent.depth, c.depth)
	}
	cid, e, err := c.entry(w)
	return keyedEntry{cid: cid, entry: e}, err
}

// syncRequest decodes a SYNC delta.
func (c codec) syncRequest(req *wirev1.SyncRequest) (replicaState, error) {
	var rs replicaState
	var err error
	if rs.ref, rs.state, err = c.state(req.GetNode()); err != nil {
		return rs, err
	}
	switch change := req.GetChange().(type) {
	case *wirev1.SyncRequest_Child:
		child, err := c.child(rs.ref, change.Child)
		if err != nil {
			return rs, err
		}
		rs.children = []hierarchy.Candidate{child}
	case *wirev1.SyncRequest_Entry:
		e, err := c.leafEntry(rs.ref, change.Entry)
		if err != nil {
			return rs, err
		}
		rs.entries = []keyedEntry{e}
	}
	return rs, nil
}

// nodeGetResponse decodes the answer to a NodeGet for node want; found is
// false when the peer holds no state for it. A snapshot of any other node
// is malformed.
func (c codec) nodeGetResponse(b []byte, want ref) (rs replicaState, found bool, err error) {
	var resp wirev1.NodeGetResponse
	if err := unmarshal(b, &resp); err != nil {
		return rs, false, err
	}
	snap := resp.GetSnapshot()
	if snap == nil {
		return rs, false, nil
	}
	if rs.ref, rs.state, err = c.state(snap.GetNode()); err != nil {
		return rs, false, err
	}
	if rs.ref != want {
		return rs, false, invalidf("snapshot of node %s at depth %d, asked for %s at depth %d",
			rs.ref.key, rs.ref.depth, want.key, want.depth)
	}
	for _, w := range snap.GetChildren() {
		child, err := c.child(rs.ref, w)
		if err != nil {
			return rs, false, err
		}
		rs.children = append(rs.children, child)
	}
	for _, w := range snap.GetEntries() {
		e, err := c.leafEntry(rs.ref, w)
		if err != nil {
			return rs, false, err
		}
		rs.entries = append(rs.entries, e)
	}
	return rs, true, nil
}

func wireSnapshot(rs replicaState) *wirev1.NodeSnapshot {
	snap := &wirev1.NodeSnapshot{Node: wireState(rs.ref, rs.state)}
	for _, c := range rs.children {
		snap.Children = append(snap.Children, wireState(ref{key: c.Key, depth: rs.ref.depth + 1}, c.Centroid))
	}
	for _, e := range rs.entries {
		snap.Entries = append(snap.Entries, wireEntry(e.cid, e.entry))
	}
	return snap
}

func validCID(cid string) error {
	if cid == "" || !utf8.ValidString(cid) {
		return invalidf("CID %q is empty or not UTF-8", cid)
	}
	return nil
}

func peerID(s string) (network.PeerID, error) {
	if s == "" {
		return "", invalidf("empty peer ID")
	}
	return network.PeerID(s), nil
}

func peerIDs(ss []string) ([]network.PeerID, error) {
	out := make([]network.PeerID, len(ss))
	for i, s := range ss {
		p, err := peerID(s)
		if err != nil {
			return nil, err
		}
		out[i] = p
	}
	return out, nil
}

func peerStrings(ps []network.PeerID) []string {
	out := make([]string, len(ps))
	for i, p := range ps {
		out[i] = string(p)
	}
	return out
}

// parseCredit decodes a termination credit "p" or "p/q", which must lie in
// [0, 1]. Only digits and one slash are accepted, so the textual forms
// big.Rat would otherwise parse (signs, decimals, exponents) are rejected.
func parseCredit(s string) (*big.Rat, error) {
	num, den, isFraction := strings.Cut(s, "/")
	if len(s) > maxCreditLen || !isDigits(num) || (isFraction && !isDigits(den)) {
		return nil, invalidf("malformed credit %q", s)
	}
	r, ok := new(big.Rat).SetString(s)
	if !ok {
		return nil, invalidf("malformed credit %q", s)
	}
	if r.Cmp(big.NewRat(1, 1)) > 0 {
		return nil, invalidf("credit %s exceeds 1", s)
	}
	return r, nil
}

func isDigits(s string) bool {
	return s != "" && strings.Trim(s, "0123456789") == ""
}

func parseQueryID(b []byte) (queryID, error) {
	var id queryID
	if len(b) != len(id) {
		return id, invalidf("query ID has %d bytes, want %d", len(b), len(id))
	}
	copy(id[:], b)
	return id, nil
}

func validMatchRadius(beta float64) error {
	if !(beta >= 0 && beta <= math.Pi) {
		return invalidf("match radius %v outside [0, pi]", beta)
	}
	return nil
}

func wireRef(r ref) *wirev1.NodeRef {
	return &wirev1.NodeRef{Key: r.key[:], Depth: uint32(r.depth)}
}

func wireState(r ref, c hierarchy.Centroid) *wirev1.NodeState {
	return &wirev1.NodeState{
		Ref:      wireRef(r),
		Centroid: &wirev1.Centroid{Vector: c.Vector, Count: c.Count, Radius: c.Radius},
	}
}

func wireEntry(cid string, e entry) *wirev1.Entry {
	return &wirev1.Entry{Cid: cid, Embedding: e.embedding, Origins: peerStrings(e.origins)}
}

// indexInput is a decoded IndexRequest.
type indexInput struct {
	cid       string
	embedding hierarchy.Vector
	origin    network.PeerID
	target    ref
	state     hierarchy.Centroid // target's state before the assignment
	create    bool
}

// indexRequest decodes req. On create it also checks that the target's key
// derives from the embedding: a forged key would place the vector where no
// peer computing k(t,d) will ever look for it.
func (c codec) indexRequest(req *wirev1.IndexRequest) (indexInput, error) {
	var in indexInput
	var err error
	if err = validCID(req.GetCid()); err != nil {
		return in, err
	}
	if in.embedding, err = c.vector(req.GetEmbedding()); err != nil {
		return in, err
	}
	if in.origin, err = peerID(req.GetOrigin()); err != nil {
		return in, err
	}
	if in.target, in.state, err = c.state(req.GetTarget()); err != nil {
		return in, err
	}
	in.cid, in.create = req.GetCid(), req.GetCreate()
	if in.create && in.target.key != hierarchy.DeriveKey(in.embedding, in.target.depth) {
		return in, invalidf("created key %s does not derive from the embedding", in.target.key)
	}
	return in, nil
}

// branch is a decoded QueryRequest: one subtree a query must evaluate.
type branch struct {
	id        queryID
	client    network.PeerID
	embedding hierarchy.Vector
	beta      float64
	shrink    []float64 // lambda_1..lambda_D
	target    ref
	credit    *big.Rat
	// expect is the target's assignment count as the sender last saw it;
	// 0 when unknown (see QueryRequest.expected_count).
	expect uint64
}

func (c codec) queryRequest(req *wirev1.QueryRequest) (branch, error) {
	var b branch
	var err error
	if b.id, err = parseQueryID(req.GetQueryId()); err != nil {
		return b, err
	}
	if b.client, err = peerID(req.GetClient()); err != nil {
		return b, err
	}
	if b.embedding, err = c.vector(req.GetEmbedding()); err != nil {
		return b, err
	}
	b.beta = req.GetMatchRadius()
	if err = validMatchRadius(b.beta); err != nil {
		return b, err
	}
	if b.shrink, err = shrinkFactors(req.GetShrink(), c.depth); err != nil {
		return b, err
	}
	if b.target, err = c.ref(req.GetTarget()); err != nil {
		return b, err
	}
	b.expect = req.GetExpectedCount()
	b.credit, err = parseCredit(req.GetCredit())
	return b, err
}

// wire encodes b for the peer that evaluates it.
func (b branch) wire() *wirev1.QueryRequest {
	return &wirev1.QueryRequest{
		QueryId:       b.id[:],
		Client:        string(b.client),
		Embedding:     b.embedding,
		MatchRadius:   b.beta,
		Shrink:        b.shrink,
		Target:        wireRef(b.target),
		Credit:        b.credit.RatString(),
		ExpectedCount: b.expect,
	}
}

// resultInput is a decoded QueryResult.
type resultInput struct {
	id      queryID
	node    hierarchy.Key
	matches []Match
	credit  *big.Rat
	failed  int
}

func (c codec) queryResult(res *wirev1.QueryResult) (resultInput, error) {
	var in resultInput
	var err error
	if in.id, err = parseQueryID(res.GetQueryId()); err != nil {
		return in, err
	}
	if in.credit, err = parseCredit(res.GetCredit()); err != nil {
		return in, err
	}
	if in.node, err = hierarchy.KeyFromBytes(res.GetNode()); err != nil {
		return in, invalidf("result node: %v", err)
	}
	in.failed = int(res.GetFailedBranches())
	in.matches = make([]Match, len(res.GetMatches()))
	for i, m := range res.GetMatches() {
		if err := validCID(m.GetCid()); err != nil {
			return in, err
		}
		if s := m.GetSimilarity(); !(s >= -1 && s <= 1) {
			return in, invalidf("similarity %v outside [-1, 1]", s)
		}
		origins, err := peerIDs(m.GetOrigins())
		if err != nil {
			return in, err
		}
		in.matches[i] = Match{CID: m.GetCid(), Similarity: m.GetSimilarity(), Origins: origins}
	}
	return in, nil
}

func wireMatches(ms []Match) []*wirev1.Match {
	out := make([]*wirev1.Match, len(ms))
	for i, m := range ms {
		out[i] = &wirev1.Match{Cid: m.CID, Similarity: m.Similarity, Origins: peerStrings(m.Origins)}
	}
	return out
}

// dedupRecord is a decoded DedupRecord.
type dedupRecord struct {
	leaf        hierarchy.Key
	firstOrigin network.PeerID
}

func (c codec) dedupRecord(w *wirev1.DedupRecord) (string, dedupRecord, error) {
	var rec dedupRecord
	if err := validCID(w.GetCid()); err != nil {
		return "", rec, err
	}
	leaf, err := c.leaf(w.GetLeaf())
	if err != nil {
		return "", rec, err
	}
	origin, err := peerID(w.GetFirstOrigin())
	if err != nil {
		return "", rec, err
	}
	return w.GetCid(), dedupRecord{leaf: leaf, firstOrigin: origin}, nil
}

func (c codec) wireDedupRecord(cid string, rec dedupRecord) *wirev1.DedupRecord {
	return &wirev1.DedupRecord{
		Cid:         cid,
		Leaf:        wireRef(ref{key: rec.leaf, depth: c.depth}),
		FirstOrigin: string(rec.firstOrigin),
	}
}
