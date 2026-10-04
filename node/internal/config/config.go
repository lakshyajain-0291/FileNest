// Package config builds the overlay engine's configuration from a network's
// genesis file, which fixes the parameters every peer must share, and the
// settings a peer's operator chooses locally.
package config

import (
	"errors"
	"fmt"
	"log/slog"
	"os"
	"time"

	"google.golang.org/protobuf/encoding/protojson"

	genesisv1 "github.com/lakshyajain-0291/FileNest/node/gen/filenest/api/genesis/v1"
	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
	"github.com/lakshyajain-0291/FileNest/node/internal/overlay"
)

// Local holds the peer-local part of overlay.Config. Each field has the
// meaning, validation and zero-value default of the overlay.Config field of
// the same name.
type Local struct {
	AckTimeout          time.Duration
	ReadWeights         []float64
	Shrink              []float64
	RootPublishInterval time.Duration
	Logger              *slog.Logger
}

// Load reads the genesis file at path, validates it and returns the overlay
// configuration it defines, completed with local.
//
// The file is the canonical protobuf JSON form of genesis.v1.Genesis.
// Unknown fields are an error, so a misspelt or misplaced parameter is
// reported instead of silently taking its zero value. The genesis must name
// a positive dimension, a replication factor of at least 1, a valid
// creation-threshold schedule and at least one root, every root being a
// valid vector of that dimension.
func Load(path string, local Local) (overlay.Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return overlay.Config{}, fmt.Errorf("read genesis: %w", err)
	}
	cfg, err := parse(data, local)
	if err != nil {
		return overlay.Config{}, fmt.Errorf("genesis %s: %w", path, err)
	}
	return cfg, nil
}

// parse decodes and validates a genesis document and builds the overlay
// configuration from it.
func parse(data []byte, local Local) (overlay.Config, error) {
	var g genesisv1.Genesis
	if err := protojson.Unmarshal(data, &g); err != nil {
		return overlay.Config{}, err
	}
	dim := int(g.GetModel().GetDimension())
	if dim == 0 {
		return overlay.Config{}, errors.New("model dimension must be positive")
	}
	if g.GetReplication() == 0 {
		return overlay.Config{}, errors.New("replication must be at least 1")
	}
	h := g.GetHierarchy()
	schedule, err := hierarchy.NewSchedule(h.GetAlpha1(), h.GetBeta0(), int(h.GetMaxDepth()))
	if err != nil {
		return overlay.Config{}, err
	}
	if len(g.GetRoots()) == 0 {
		return overlay.Config{}, errors.New("no root vectors")
	}
	roots := make([]hierarchy.Centroid, len(g.GetRoots()))
	for i, r := range g.GetRoots() {
		v := hierarchy.Vector(r.GetVector())
		if err := hierarchy.Validate(v, dim); err != nil {
			return overlay.Config{}, fmt.Errorf("root %d: %w", i, err)
		}
		roots[i] = hierarchy.Centroid{Vector: v, Count: r.GetCount()}
	}
	return overlay.Config{
		Model:               g.GetModel().GetName(),
		Dimension:           dim,
		Schedule:            schedule,
		Replication:         int(g.GetReplication()),
		Roots:               roots,
		AckTimeout:          local.AckTimeout,
		ReadWeights:         local.ReadWeights,
		Shrink:              local.Shrink,
		RootPublishInterval: local.RootPublishInterval,
		Logger:              local.Logger,
	}, nil
}
