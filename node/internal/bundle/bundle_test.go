package bundle

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

const genesis = `{"model":{"name":"m","dimension":2},"hierarchy":{"maxDepth":2,"alpha1":1,"beta0":0.5},"replication":1,"roots":[{"vector":[1,0],"count":"1"}]}`

func TestCreateSaveLoad(t *testing.T) {
	b, err := Create("lab", []byte(genesis), "192.0.2.10:50051", 0.4)
	if err != nil {
		t.Fatal(err)
	}
	other, _ := Create("lab", []byte(genesis), "192.0.2.10:50051", 0.4)
	if len(b.IPFS.SwarmKey) != 64 || b.IPFS.SwarmKey == other.IPFS.SwarmKey {
		t.Fatalf("swarm keys %q, %q: want fresh 64-hex keys", b.IPFS.SwarmKey, other.IPFS.SwarmKey)
	}
	b.Bootstrap = []string{"/ip4/192.0.2.10/tcp/4001/p2p/12D3KooWA"}
	b.Relays = b.Bootstrap
	b.IPFS.Bootstrap = []string{"/ip4/192.0.2.10/tcp/4401/p2p/12D3KooWB"}

	path := filepath.Join(t.TempDir(), "lab"+Extension)
	if err := b.Save(path); err != nil {
		t.Fatal(err)
	}
	got, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	// Saving indents the embedded genesis; compare it as JSON.
	var gotGenesis, wantGenesis bytes.Buffer
	if json.Compact(&gotGenesis, got.Genesis) != nil || json.Compact(&wantGenesis, b.Genesis) != nil ||
		gotGenesis.String() != wantGenesis.String() {
		t.Fatalf("genesis changed in the round trip:\n%s\nwant\n%s", got.Genesis, b.Genesis)
	}
	got.Genesis, b.Genesis = nil, nil
	if !reflect.DeepEqual(got, b) {
		t.Fatalf("round trip:\n%+v\nwant\n%+v", got, b)
	}
	if info, err := os.Stat(path); err == nil && info.Mode().Perm()&0o077 != 0 && os.PathSeparator == '/' {
		t.Errorf("bundle mode %v; it holds a secret and must be owner-only", info.Mode().Perm())
	}
}

func TestValidateRejects(t *testing.T) {
	good, err := Create("lab", []byte(genesis), "h:1", 0.4)
	if err != nil {
		t.Fatal(err)
	}
	cases := map[string]struct {
		mutate func(*Bundle)
		want   string
	}{
		"format":    {func(b *Bundle) { b.Format = 2 }, "format"},
		"name":      {func(b *Bundle) { b.Name = " " }, "name"},
		"genesis":   {func(b *Bundle) { b.Genesis = []byte(`{"nope":1}`) }, "genesis"},
		"embedder":  {func(b *Bundle) { b.Embedder = "nohost" }, "embedder"},
		"threshold": {func(b *Bundle) { b.DefaultThreshold = 1.5 }, "threshold"},
		"swarm key": {func(b *Bundle) { b.IPFS.SwarmKey = "abc" }, "swarm key"},
		"address":   {func(b *Bundle) { b.Relays = []string{"/ip4/1.2.3.4/tcp/1"} }, "/p2p/"},
	}
	for name, c := range cases {
		b := good
		c.mutate(&b)
		if err := b.Validate(); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: Validate = %v, want an error mentioning %q", name, err, c.want)
		}
	}
}
