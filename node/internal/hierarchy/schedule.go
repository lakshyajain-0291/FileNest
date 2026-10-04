package hierarchy

import (
	"fmt"
	"math"
	"slices"
)

// MaxDepthLimit bounds D. Each depth adds a network hop to every insertion,
// so useful hierarchies are a handful of levels deep; the bound rejects
// corrupt parameters before they cost memory.
const MaxDepthLimit = 64

// Schedule is the depth-dependent creation-threshold schedule
// alpha_1 > alpha_2 > ... > alpha_D (paper Section 4.4).
type Schedule struct {
	alpha []float64 // alpha[d-1] = alpha_d
	beta0 float64
}

// NewSchedule derives the schedule from its endpoints: alpha_1 (from the
// bootstrap corpus), alpha_D = beta0 (the provisioned query radius), and
// geometric interpolation alpha_d = alpha_1 * gamma^(d-1) with
// gamma = (beta0/alpha_1)^(1/(D-1)). With maxDepth = 1 the schedule is
// {alpha_1}. Angles are radians and must satisfy 0 < beta0 < alpha1 < pi.
func NewSchedule(alpha1, beta0 float64, maxDepth int) (Schedule, error) {
	switch {
	case maxDepth < 1 || maxDepth > MaxDepthLimit:
		return Schedule{}, fmt.Errorf("hierarchy: max depth %d, want 1..%d", maxDepth, MaxDepthLimit)
	case !(0 < beta0 && beta0 < alpha1 && alpha1 < math.Pi):
		return Schedule{}, fmt.Errorf("hierarchy: need 0 < beta0 < alpha1 < pi, got beta0=%v alpha1=%v", beta0, alpha1)
	}
	alpha := make([]float64, maxDepth)
	alpha[0] = alpha1
	if maxDepth > 1 {
		gamma := math.Pow(beta0/alpha1, 1/float64(maxDepth-1))
		for d := 1; d < maxDepth-1; d++ {
			alpha[d] = alpha[d-1] * gamma
		}
		alpha[maxDepth-1] = beta0 // exact endpoint, free of rounding
	}
	return Schedule{alpha: alpha, beta0: beta0}, nil
}

// MaxDepth returns D.
func (s Schedule) MaxDepth() int { return len(s.alpha) }

// HasDepth reports whether d is a depth of the hierarchy, 1 <= d <= D.
func (s Schedule) HasDepth(d int) bool { return d >= 1 && d <= len(s.alpha) }

// Alpha returns the creation threshold alpha_d. It panics unless HasDepth(d).
func (s Schedule) Alpha(d int) float64 { return s.alpha[d-1] }

// Alphas returns alpha_1..alpha_D.
func (s Schedule) Alphas() []float64 { return slices.Clone(s.alpha) }

// Beta0 returns the provisioned query radius, the default match radius.
func (s Schedule) Beta0() float64 { return s.beta0 }
