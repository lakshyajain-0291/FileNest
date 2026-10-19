package config

import (
	"encoding/json"
	"log/slog"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
	"github.com/lakshyajain-0291/FileNest/node/internal/overlay"
)

// validGenesis returns a valid genesis document in the JSON form the
// bootstrap tool writes (lowerCamelCase names, uint64 as a string or number).
func validGenesis() map[string]any {
	return map[string]any{
		"model":       map[string]any{"name": "test-model", "dimension": 3},
		"hierarchy":   map[string]any{"maxDepth": 3, "alpha1": 1.2, "beta0": 0.3},
		"replication": 2,
		"roots": []any{
			map[string]any{"vector": []any{1, 0, 0}, "count": "5"},
			map[string]any{"vector": []any{0, 0.6, 0.8}, "count": 7},
		},
	}
}

// writeFile writes data to a file in a fresh temporary directory.
func writeFile(t *testing.T, data []byte) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "genesis.json")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func writeGenesis(t *testing.T, g map[string]any) string {
	t.Helper()
	data, err := json.Marshal(g)
	if err != nil {
		t.Fatal(err)
	}
	return writeFile(t, data)
}

func TestLoad(t *testing.T) {
	local := Local{
		AckTimeout:          3 * time.Second,
		ReadWeights:         []float64{2, 1},
		Shrink:              []float64{1, 0.8, 0.5},
		RootPublishInterval: 5 * time.Second,
		Logger:              slog.New(slog.DiscardHandler),
		StatePath:           "overlay.db",
	}
	cfg, err := Load(writeGenesis(t, validGenesis()), local)
	if err != nil {
		t.Fatal(err)
	}

	schedule, err := hierarchy.NewSchedule(1.2, 0.3, 3)
	if err != nil {
		t.Fatal(err)
	}
	want := overlay.Config{
		Model:       "test-model",
		Dimension:   3,
		Schedule:    schedule,
		Replication: 2,
		Roots: []hierarchy.Centroid{
			{Vector: hierarchy.Vector{1, 0, 0}, Count: 5},
			{Vector: hierarchy.Vector{0, 0.6, 0.8}, Count: 7},
		},
		AckTimeout:          local.AckTimeout,
		ReadWeights:         local.ReadWeights,
		Shrink:              local.Shrink,
		RootPublishInterval: local.RootPublishInterval,
		Logger:              local.Logger,
		StatePath:           local.StatePath,
	}
	if !reflect.DeepEqual(cfg, want) {
		t.Errorf("config =\n%+v\nwant\n%+v", cfg, want)
	}
}

func TestLoadInvalid(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(g map[string]any)
		want   string // substring of the error
	}{
		{"unknown field", func(g map[string]any) { g["replicas"] = 3 }, "unknown field"},
		{"unknown nested field", func(g map[string]any) {
			g["hierarchy"].(map[string]any)["alpha2"] = 0.5
		}, "unknown field"},
		{"no model", func(g map[string]any) { delete(g, "model") }, "model name"},
		{"empty model name", func(g map[string]any) {
			g["model"].(map[string]any)["name"] = ""
		}, "model name"},
		{"no hierarchy", func(g map[string]any) { delete(g, "hierarchy") }, "max depth"},
		{"zero max depth", func(g map[string]any) {
			g["hierarchy"].(map[string]any)["maxDepth"] = 0
		}, "max depth"},
		{"max depth above limit", func(g map[string]any) {
			g["hierarchy"].(map[string]any)["maxDepth"] = 4_000_000_000
		}, "max depth"},
		{"beta0 above alpha1", func(g map[string]any) {
			g["hierarchy"].(map[string]any)["beta0"] = 1.5
		}, "beta0 < alpha1"},
		{"alpha1 above pi", func(g map[string]any) {
			g["hierarchy"].(map[string]any)["alpha1"] = 3.2
		}, "alpha1 < pi"},
		{"no roots", func(g map[string]any) { g["roots"] = []any{} }, "no root"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			g := validGenesis()
			c.mutate(g)
			_, err := Load(writeGenesis(t, g), Local{})
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Errorf("error = %v, want one mentioning %q", err, c.want)
			}
		})
	}
}

func TestLoadUnreadable(t *testing.T) {
	cases := []struct {
		name string
		path func(t *testing.T) string
	}{
		{"missing file", func(t *testing.T) string { return filepath.Join(t.TempDir(), "absent.json") }},
		{"malformed JSON", func(t *testing.T) string { return writeFile(t, []byte(`{"model": {`)) }},
		{"wrong type", func(t *testing.T) string { return writeFile(t, []byte(`{"replication": "two"}`)) }},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if _, err := Load(c.path(t), Local{}); err == nil {
				t.Error("Load succeeded, want an error")
			}
		})
	}
}

func TestParse(t *testing.T) {
	data, err := json.Marshal(validGenesis())
	if err != nil {
		t.Fatal(err)
	}
	local := Local{AckTimeout: time.Second}
	got, err := Parse(data, local)
	if err != nil {
		t.Fatal(err)
	}
	want, err := Load(writeFile(t, data), local)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("Parse =\n%+v\nwant Load's\n%+v", got, want)
	}

	g := validGenesis()
	g["roots"] = []any{}
	data, err = json.Marshal(g)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Parse(data, local); err == nil || !strings.HasPrefix(err.Error(), "genesis: ") ||
		!strings.Contains(err.Error(), "no root") {
		t.Errorf("Parse of a genesis without roots = %v, want a genesis error", err)
	}
}
