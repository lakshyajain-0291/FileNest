package hierarchy

import (
	"fmt"
	"math"
)

// pruneSlack (radians) widens the pruning test to absorb floating-point
// error in Angle, so rounding can only cause an extra visit, never a missed
// match. It is far below any meaningful angular resolution.
const pruneSlack = 1e-6

// Candidate is a tagging vector available to a routing step.
type Candidate struct {
	Key      Key
	Centroid Centroid
}

// Decision is the outcome of the creation rule at one routing step.
type Decision struct {
	// Assign is true when the embedding joins Candidates[Index], false when
	// a new tagging vector must be created from it.
	Assign bool
	Index  int
}

// Decide applies the creation rule at depth d (paper Section 4.4): e is
// assigned to the candidate nearest in angle, exact ties going to the
// smaller key, if that candidate lies within alpha_d; otherwise (including
// when there are no candidates) a new tagging vector is created. It panics
// unless s.HasDepth(d).
func (s Schedule) Decide(d int, e Vector, candidates []Candidate) Decision {
	best, bestAngle := -1, math.Inf(1)
	for i, c := range candidates {
		a := Angle(e, c.Centroid.Vector)
		if a < bestAngle || (a == bestAngle && c.Key.Compare(candidates[best].Key) < 0) {
			best, bestAngle = i, a
		}
	}
	if best < 0 || bestAngle > s.Alpha(d) {
		return Decision{}
	}
	return Decision{Assign: true, Index: best}
}

// Explore is the pruning test (paper Sections 4.7 and 5.3): a query with
// embedding q and match radius beta must visit the subtree of a tagging
// vector with state c iff phi(q, t) <= beta + lambda*psi. With lambda = 1 a
// subtree that fails the test provably holds no match (Lemma 1).
func Explore(q Vector, beta, lambda float64, c Centroid) bool {
	return Angle(q, c.Vector) <= beta+lambda*c.Radius+pruneSlack
}

// Matches is the leaf test: e answers a query with embedding q and match
// radius beta iff sim(q, e) >= cos(beta). It also returns sim(q, e), the
// ranking score.
func Matches(q, e Vector, beta float64) (similarity float64, ok bool) {
	similarity = Cosine(q, e)
	return similarity, similarity >= math.Cos(beta)
}

// MatchRadius converts a similarity threshold theta_q in [-1, 1] to the
// match radius beta_q = arccos(theta_q).
func MatchRadius(theta float64) (float64, error) {
	if !(theta >= -1 && theta <= 1) {
		return 0, fmt.Errorf("hierarchy: threshold %v outside [-1, 1]", theta)
	}
	return math.Acos(theta), nil
}
