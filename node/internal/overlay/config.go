package overlay

import (
	"fmt"
	"log/slog"
	"math"
	"slices"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
)

// defaultInterval replaces a zero AckTimeout or RootPublishInterval.
const defaultInterval = 2 * time.Second

// invalidf returns an error wrapping ErrInvalidArgument, the classification
// every caller-supplied or peer-supplied malformed value receives.
func invalidf(format string, args ...any) error {
	return fmt.Errorf("%w: %s", ErrInvalidArgument, fmt.Sprintf(format, args...))
}

// prepare validates cfg and returns a copy with defaults applied: timeouts of
// 2 s, uniform read weights, shrink factors of 1 and slog.Default(). Slices
// are copied so later changes by the caller cannot reach a running Node.
func prepare(cfg Config) (Config, error) {
	if cfg.Dimension <= 0 {
		return Config{}, invalidf("dimension %d, want > 0", cfg.Dimension)
	}
	depth := cfg.Schedule.MaxDepth()
	if depth < 1 {
		return Config{}, invalidf("schedule has no depths")
	}
	if cfg.Replication < 1 {
		return Config{}, invalidf("replication %d, want >= 1", cfg.Replication)
	}
	if cfg.AckTimeout < 0 || cfg.RootPublishInterval < 0 {
		return Config{}, invalidf("negative ack timeout or root publish interval")
	}
	weights, err := readWeights(cfg.ReadWeights, cfg.Replication)
	if err != nil {
		return Config{}, err
	}
	shrink, err := shrinkFactors(cfg.Shrink, depth)
	if err != nil {
		return Config{}, err
	}
	roots, err := genesisRoots(cfg.Roots, cfg.Dimension)
	if err != nil {
		return Config{}, err
	}

	out := cfg
	out.ReadWeights, out.Shrink, out.Roots = weights, shrink, roots
	if out.AckTimeout == 0 {
		out.AckTimeout = defaultInterval
	}
	if out.RootPublishInterval == 0 {
		out.RootPublishInterval = defaultInterval
	}
	if out.Logger == nil {
		out.Logger = slog.Default()
	}
	return out, nil
}

// readWeights validates the distribution pi over replica positions; empty
// means uniform. Weights need not sum to 1: they are normalised when drawn.
func readWeights(w []float64, replication int) ([]float64, error) {
	if len(w) == 0 {
		return slices.Repeat([]float64{1}, replication), nil
	}
	if len(w) != replication {
		return nil, invalidf("%d read weights, want %d (replication)", len(w), replication)
	}
	var sum float64
	for i, x := range w {
		if !(x >= 0) || math.IsInf(x, 0) {
			return nil, invalidf("read weight %d is %v, want finite and >= 0", i, x)
		}
		sum += x
	}
	if !(sum > 0) || math.IsInf(sum, 0) {
		return nil, invalidf("read weights sum to %v, want a positive finite sum", sum)
	}
	return slices.Clone(w), nil
}

// shrinkFactors validates lambda_1..lambda_D; empty means 1 at every depth,
// the exact search of Lemma 1.
func shrinkFactors(s []float64, depth int) ([]float64, error) {
	if len(s) == 0 {
		return slices.Repeat([]float64{1}, depth), nil
	}
	if len(s) != depth {
		return nil, invalidf("%d shrink factors, want %d (max depth)", len(s), depth)
	}
	for i, x := range s {
		if !(x >= 0 && x <= 1) {
			return nil, invalidf("shrink factor %d is %v, want [0, 1]", i+1, x)
		}
	}
	return slices.Clone(s), nil
}

// genesisRoots validates the genesis view T_1. A root must have radius 0
// because no embedding has been assigned below it yet, and keys must be
// distinct because the view is keyed by them.
func genesisRoots(roots []hierarchy.Centroid, dim int) ([]hierarchy.Centroid, error) {
	out := make([]hierarchy.Centroid, len(roots))
	seen := make(map[hierarchy.Key]bool, len(roots))
	for i, r := range roots {
		if err := hierarchy.Validate(r.Vector, dim); err != nil {
			return nil, invalidf("root %d: %v", i, err)
		}
		if r.Radius != 0 {
			return nil, invalidf("root %d has radius %v, want 0", i, r.Radius)
		}
		key := hierarchy.DeriveKey(r.Vector, 1)
		if seen[key] {
			return nil, invalidf("root %d duplicates an earlier root", i)
		}
		seen[key] = true
		out[i] = hierarchy.Centroid{Vector: slices.Clone(r.Vector), Count: r.Count}
	}
	return out, nil
}
