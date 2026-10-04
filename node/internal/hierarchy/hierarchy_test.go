package hierarchy

import (
	"errors"
	"math"
	"math/rand/v2"
	"testing"
)

const deg = math.Pi / 180

func randomUnit(r *rand.Rand, dim int) Vector {
	v := make(Vector, dim)
	var sq float64
	for i := range v {
		x := r.NormFloat64()
		v[i] = float32(x)
		sq += x * x
	}
	n := math.Sqrt(sq)
	for i := range v {
		v[i] = float32(float64(v[i]) / n)
	}
	return v
}

// randomNear returns a unit vector obtained by perturbing center with noise
// of the given scale, producing clusters with realistic angular spread.
func randomNear(r *rand.Rand, center Vector, scale float64) Vector {
	v := make(Vector, len(center))
	var sq float64
	for i := range v {
		x := float64(center[i]) + scale*r.NormFloat64()
		v[i] = float32(x)
		sq += x * x
	}
	n := math.Sqrt(sq)
	for i := range v {
		v[i] = float32(float64(v[i]) / n)
	}
	return v
}

func TestAngle(t *testing.T) {
	u, v := Vector{1, 0}, Vector{0, 1}
	cases := []struct {
		name string
		a, b Vector
		want float64
	}{
		{"identical", u, u, 0},
		{"orthogonal", u, v, math.Pi / 2},
		{"opposite", u, Vector{-1, 0}, math.Pi},
		{"scale invariant", Vector{3, 0}, Vector{1, 1}, math.Pi / 4},
		{"zero vector", u, Vector{0, 0}, math.Pi / 2},
	}
	for _, c := range cases {
		if got := Angle(c.a, c.b); math.Abs(got-c.want) > 1e-12 {
			t.Errorf("%s: Angle = %v, want %v", c.name, got, c.want)
		}
	}
}

func TestValidate(t *testing.T) {
	cases := []struct {
		name string
		v    Vector
		ok   bool
	}{
		{"valid", Vector{0.6, 0.8}, true},
		{"wrong dimension", Vector{1}, false},
		{"nan", Vector{float32(math.NaN()), 1}, false},
		{"inf", Vector{float32(math.Inf(1)), 1}, false},
		{"zero", Vector{0, 0}, false},
	}
	for _, c := range cases {
		err := Validate(c.v, 2)
		if (err == nil) != c.ok {
			t.Errorf("%s: Validate = %v, want ok=%v", c.name, err, c.ok)
		}
		if err != nil && !errors.Is(err, ErrInvalidVector) {
			t.Errorf("%s: error %v does not wrap ErrInvalidVector", c.name, err)
		}
	}
}

func TestDeriveKey(t *testing.T) {
	// Golden values computed independently (Python hashlib/struct) from the
	// encoding documented in proto/filenest/api/wire/v1/wire.proto.
	v := Vector{1, 0, -0.5}
	if got, want := DeriveKey(v, 2).String(), "3f614422877c7a08069c9b54fb41fee01ead770761a72922f2c315b7a24bbe68"; got != want {
		t.Errorf("DeriveKey(v, 2) = %s, want %s", got, want)
	}
	if got, want := DeriveKey(v, 3).String(), "ac3242959aa233e772ba07ba92eaf8067aae6c34f0a7e3eedce7a307db9d9fac"; got != want {
		t.Errorf("DeriveKey(v, 3) = %s, want %s", got, want)
	}

	k := DeriveKey(v, 2)
	back, err := KeyFromBytes(k[:])
	if err != nil || back != k {
		t.Errorf("KeyFromBytes round trip = %v, %v", back, err)
	}
	if _, err := KeyFromBytes(k[:5]); err == nil {
		t.Errorf("KeyFromBytes accepted a short key")
	}
}

func TestScheduleMatchesPaperExample(t *testing.T) {
	// Paper Table 1: D = 3, alpha_1 = 60 deg, beta_0 = 15 deg, gamma = 1/2.
	s, err := NewSchedule(60*deg, 15*deg, 3)
	if err != nil {
		t.Fatal(err)
	}
	wantAlpha := []float64{60 * deg, 30 * deg, 15 * deg}
	wantTheta := []float64{0.500, 0.866, 0.966}
	for d := 1; d <= 3; d++ {
		if got := s.Alpha(d); math.Abs(got-wantAlpha[d-1]) > 1e-12 {
			t.Errorf("alpha_%d = %v, want %v", d, got, wantAlpha[d-1])
		}
		if got := math.Cos(s.Alpha(d)); math.Abs(got-wantTheta[d-1]) > 5e-4 {
			t.Errorf("theta_%d = %.3f, want %.3f", d, got, wantTheta[d-1])
		}
	}
	if s.MaxDepth() != 3 || s.Beta0() != 15*deg || s.HasDepth(0) || s.HasDepth(4) || !s.HasDepth(3) {
		t.Errorf("schedule accessors inconsistent: %+v", s)
	}
}

func TestScheduleShape(t *testing.T) {
	s, err := NewSchedule(70*deg, 10*deg, 6)
	if err != nil {
		t.Fatal(err)
	}
	a := s.Alphas()
	if a[5] != 10*deg {
		t.Errorf("alpha_D = %v, want beta0 exactly", a[5])
	}
	ratio := a[1] / a[0]
	for d := 1; d < len(a); d++ {
		if a[d] >= a[d-1] {
			t.Errorf("schedule not strictly decreasing at depth %d: %v", d+1, a)
		}
		if math.Abs(a[d]/a[d-1]-ratio) > 1e-9 {
			t.Errorf("ratio alpha_%d/alpha_%d = %v, want constant %v", d+1, d, a[d]/a[d-1], ratio)
		}
	}

	single, err := NewSchedule(50*deg, 10*deg, 1)
	if err != nil || single.MaxDepth() != 1 || single.Alpha(1) != 50*deg {
		t.Errorf("D=1 schedule = %v, %v; want {alpha1}", single.Alphas(), err)
	}
}

func TestScheduleRejectsInvalidParameters(t *testing.T) {
	cases := []struct {
		name          string
		alpha1, beta0 float64
		depth         int
	}{
		{"zero depth", 60 * deg, 15 * deg, 0},
		{"depth above limit", 60 * deg, 15 * deg, MaxDepthLimit + 1},
		{"beta0 not below alpha1", 15 * deg, 15 * deg, 3},
		{"alpha1 at pi", math.Pi, 15 * deg, 3},
		{"beta0 zero", 60 * deg, 0, 3},
		{"nan", math.NaN(), 15 * deg, 3},
	}
	for _, c := range cases {
		if _, err := NewSchedule(c.alpha1, c.beta0, c.depth); err == nil {
			t.Errorf("%s: NewSchedule accepted invalid parameters", c.name)
		}
	}
}

func TestDecide(t *testing.T) {
	s, err := NewSchedule(20*deg, 5*deg, 2)
	if err != nil {
		t.Fatal(err)
	}
	east, north := Vector{1, 0}, Vector{0, 1}
	cands := []Candidate{
		{Key: DeriveKey(east, 1), Centroid: NewCentroid(east)},
		{Key: DeriveKey(north, 1), Centroid: NewCentroid(north)},
	}
	at := func(angle float64) Vector {
		return Vector{float32(math.Cos(angle)), float32(math.Sin(angle))}
	}

	if got := s.Decide(1, at(10*deg), cands); got != (Decision{Assign: true, Index: 0}) {
		t.Errorf("10 deg at depth 1 (alpha 20): %+v, want assign to east", got)
	}
	if got := s.Decide(1, at(75*deg), cands); got != (Decision{Assign: true, Index: 1}) {
		t.Errorf("75 deg at depth 1: %+v, want assign to north", got)
	}
	if got := s.Decide(2, at(10*deg), cands); got.Assign {
		t.Errorf("10 deg at depth 2 (alpha 5): %+v, want create", got)
	}
	if got := s.Decide(1, at(45*deg), cands); got.Assign {
		t.Errorf("45 deg (gap between regions): %+v, want create", got)
	}
	if got := s.Decide(1, east, nil); got.Assign {
		t.Errorf("no candidates: %+v, want create", got)
	}
}

func TestDecideBreaksTiesBySmallerKey(t *testing.T) {
	s, err := NewSchedule(60*deg, 5*deg, 2)
	if err != nil {
		t.Fatal(err)
	}
	var small, large Key
	large[0] = 1
	e := Vector{1, 1} // equidistant from both candidates
	for _, order := range [][2]Key{{small, large}, {large, small}} {
		cands := []Candidate{
			{Key: order[0], Centroid: NewCentroid(Vector{1, 0})},
			{Key: order[1], Centroid: NewCentroid(Vector{0, 1})},
		}
		got := s.Decide(1, e, cands)
		if !got.Assign || cands[got.Index].Key != small {
			t.Errorf("tie resolved to %+v, want the candidate with the smaller key", got)
		}
	}
}

func TestAbsorbIsRunningMean(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	const dim = 16
	vs := make([]Vector, 50)
	for i := range vs {
		vs[i] = randomUnit(r, dim)
	}
	c := NewCentroid(vs[0])
	before := c
	for _, v := range vs[1:] {
		c = c.Absorb(v)
	}
	if before.Count != 1 || before.Radius != 0 || &before.Vector[0] == &c.Vector[0] {
		t.Fatalf("Absorb modified its receiver or shares storage with it")
	}
	if c.Count != uint64(len(vs)) {
		t.Fatalf("count = %d, want %d", c.Count, len(vs))
	}
	for i := range dim {
		var mean float64
		for _, v := range vs {
			mean += float64(v[i])
		}
		mean /= float64(len(vs))
		if math.Abs(float64(c.Vector[i])-mean) > 1e-5 {
			t.Fatalf("component %d = %v, want mean %v", i, c.Vector[i], mean)
		}
	}
}

// TestCoveringRadiusInvariant checks Equation (1) of the paper: after every
// update, every assigned embedding lies within psi of t.
func TestCoveringRadiusInvariant(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	for trial := range 20 {
		center := randomUnit(r, 32)
		scale := 0.05 + 0.4*r.Float64()
		assigned := []Vector{randomNear(r, center, scale)}
		c := NewCentroid(assigned[0])
		for range 200 {
			e := randomNear(r, center, scale)
			c = c.Absorb(e)
			assigned = append(assigned, e)
			for j, a := range assigned {
				if phi := Angle(c.Vector, a); phi > c.Radius+pruneSlack {
					t.Fatalf("trial %d: embedding %d at angle %v exceeds covering radius %v", trial, j, phi, c.Radius)
				}
			}
		}
		if c.Radius > math.Pi {
			t.Fatalf("radius %v exceeds pi", c.Radius)
		}
	}
}

// TestExploreIsSafe checks Lemma 1: with lambda = 1 the pruning test never
// rejects a subtree that contains a match, and it does prune far subtrees.
func TestExploreIsSafe(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	pruned := 0
	for range 50 {
		center := randomUnit(r, 24)
		members := []Vector{randomNear(r, center, 0.05)}
		c := NewCentroid(members[0])
		for range 100 {
			e := randomNear(r, center, 0.05)
			members = append(members, e)
			c = c.Absorb(e)
		}
		for i := range 50 {
			// Half the queries fall in the cluster, half anywhere.
			q := randomUnit(r, 24)
			if i%2 == 0 {
				q = randomNear(r, center, 0.02+0.1*r.Float64())
			}
			beta := (5 + 40*r.Float64()) * deg
			explore := Explore(q, beta, 1, c)
			if !explore {
				pruned++
			}
			for _, e := range members {
				if _, ok := Matches(q, e, beta); ok && !explore {
					t.Fatalf("pruned a subtree containing a match: phi(q,t)=%v beta=%v psi=%v",
						Angle(q, c.Vector), beta, c.Radius)
				}
			}
		}
	}
	if pruned == 0 {
		t.Fatalf("no subtree was ever pruned; the test exercises nothing")
	}
}

func TestExploreShrink(t *testing.T) {
	c := Centroid{Vector: Vector{1, 0}, Count: 10, Radius: 30 * deg}
	q := Vector{float32(math.Cos(40 * deg)), float32(math.Sin(40 * deg))}
	if !Explore(q, 15*deg, 1, c) {
		t.Errorf("lambda=1: 40 <= 15+30 should explore")
	}
	if Explore(q, 15*deg, 0.5, c) {
		t.Errorf("lambda=0.5: 40 > 15+15 should prune")
	}
	if Explore(q, 15*deg, 0, c) {
		t.Errorf("lambda=0: 40 > 15 should prune")
	}
}

func TestMatchRadius(t *testing.T) {
	cases := []struct{ theta, want float64 }{{1, 0}, {-1, math.Pi}, {0.5, math.Pi / 3}}
	for _, c := range cases {
		got, err := MatchRadius(c.theta)
		if err != nil || math.Abs(got-c.want) > 1e-12 {
			t.Errorf("MatchRadius(%v) = %v, %v; want %v", c.theta, got, err, c.want)
		}
	}
	for _, bad := range []float64{1.01, -1.01, math.NaN()} {
		if _, err := MatchRadius(bad); err == nil {
			t.Errorf("MatchRadius(%v) accepted an invalid threshold", bad)
		}
	}
	if sim, ok := Matches(Vector{1, 0}, Vector{1, 1}, 45*deg+1e-9); !ok || math.Abs(sim-math.Sqrt2/2) > 1e-12 {
		t.Errorf("Matches at the boundary = %v, %v", sim, ok)
	}
}
