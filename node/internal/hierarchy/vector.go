// Package hierarchy implements the semantic rules of FileNest's
// tagging-vector hierarchy (paper Section 4): angular distance, the
// depth-dependent creation-threshold schedule, the creation rule, the
// incremental centroid and covering-radius update, the pruning test, and the
// derivation of DHT keys.
//
// The package is pure (no I/O, no shared state) because every peer must
// compute these functions identically: two peers that disagree on a key or
// on a routing decision would split the index.
package hierarchy

import (
	"errors"
	"fmt"
	"math"
)

// Vector is an embedding or tagging vector in R^n. Arithmetic is carried out
// in float64; storage and wire format are float32.
type Vector []float32

// ErrInvalidVector reports a vector that cannot be routed.
var ErrInvalidVector = errors.New("hierarchy: invalid vector")

// Validate checks that v has dimension dim, finite components and a
// non-zero norm, the preconditions of every function in this package.
func Validate(v Vector, dim int) error {
	if len(v) != dim {
		return fmt.Errorf("%w: dimension %d, want %d", ErrInvalidVector, len(v), dim)
	}
	var sq float64
	for i, x := range v {
		f := float64(x)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return fmt.Errorf("%w: component %d is %v", ErrInvalidVector, i, x)
		}
		sq += f * f
	}
	if sq == 0 {
		return fmt.Errorf("%w: zero vector", ErrInvalidVector)
	}
	return nil
}

// Cosine returns sim(u, v) = u.v / (|u| |v|), clamped to [-1, 1]. It returns
// 0 if either vector is zero. u and v must have equal length.
func Cosine(u, v Vector) float64 {
	var dot, nu, nv float64
	for i := range u {
		a, b := float64(u[i]), float64(v[i])
		dot += a * b
		nu += a * a
		nv += b * b
	}
	if nu == 0 || nv == 0 {
		return 0
	}
	return max(-1, min(1, dot/math.Sqrt(nu*nv)))
}

// Angle returns the angular distance phi(u, v) = arccos sim(u, v) in
// [0, pi], the metric in which all thresholds and radii are expressed.
func Angle(u, v Vector) float64 {
	return math.Acos(Cosine(u, v))
}
