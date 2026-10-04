package hierarchy

import (
	"math"
	"slices"
)

// Centroid is the mutable state (t, c, psi) of a tagging vector.
type Centroid struct {
	// Vector is t, the running mean of the assigned embeddings.
	Vector Vector
	// Count is c, the number of assignments.
	Count uint64
	// Radius is the covering radius psi: an upper bound on the angle between
	// Vector and every embedding indexed below the tagging vector.
	Radius float64
}

// NewCentroid returns the state of a tagging vector created from e:
// t = e, c = 1, psi = 0 (paper Section 4.5).
func NewCentroid(e Vector) Centroid {
	return Centroid{Vector: slices.Clone(e), Count: 1}
}

// Absorb returns the state after assigning e (paper Section 4.6), leaving c
// unchanged:
//
//	t'   = t + (e - t)/(c + 1)
//	c'   = c + 1
//	psi' = max(psi + phi(t, t'), phi(t', e))
//
// The angles are measured against the stored float32 value of t', so the
// covering invariant holds for the vector peers actually route on.
func (c Centroid) Absorb(e Vector) Centroid {
	n := float64(c.Count) + 1
	next := make(Vector, len(c.Vector))
	for i := range next {
		t := float64(c.Vector[i])
		next[i] = float32(t + (float64(e[i])-t)/n)
	}
	radius := max(c.Radius+Angle(c.Vector, next), Angle(next, e))
	return Centroid{Vector: next, Count: c.Count + 1, Radius: min(radius, math.Pi)}
}
