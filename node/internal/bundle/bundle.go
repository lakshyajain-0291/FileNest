// Package bundle is the FileNest network bundle (a .fnet file): everything a
// node needs to join one network. It holds the genesis (the parameters every
// peer must share), the embedding service's address, the search threshold
// recommended for the network's model, the IPFS private-swarm key, and the
// addresses of bootstrap and relay nodes.
//
// The swarm key is a secret: anyone holding the bundle can join the network
// and read its content, so a bundle is shared like an invitation.
package bundle

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"

	"google.golang.org/protobuf/encoding/protojson"

	genesisv1 "github.com/lakshyajain-0291/FileNest/node/gen/filenest/api/genesis/v1"
)

// Extension is the file extension of network bundles.
const Extension = ".fnet"

// Format is the bundle format version this package reads and writes.
const Format = 1

// Bundle describes one FileNest network. The JSON form is the .fnet file.
type Bundle struct {
	Format int    `json:"format"`
	Name   string `json:"name"`
	// Genesis is the network's genesis file, in protobuf JSON form.
	Genesis json.RawMessage `json:"genesis"`
	// Embedder is the embedding service's gRPC address (host:port).
	Embedder string `json:"embedder"`
	// DefaultThreshold is the cosine similarity threshold searches use when
	// none is given; it depends on the embedding model.
	DefaultThreshold float64 `json:"defaultThreshold"`
	IPFS             IPFS    `json:"ipfs"`
	// Bootstrap are full multiaddrs (with /p2p/<id>) of nodes to join through.
	Bootstrap []string `json:"bootstrap,omitempty"`
	// Relays are full multiaddrs of nodes that relay for peers that cannot be
	// dialled directly (laptops behind a firewall).
	Relays []string `json:"relays,omitempty"`
}

// IPFS is the network's private content store.
type IPFS struct {
	// SwarmKey is the 32-byte private-network key in hexadecimal.
	SwarmKey string `json:"swarmKey"`
	// Bootstrap are full multiaddrs of other nodes' IPFS (Kubo) daemons.
	Bootstrap []string `json:"bootstrap,omitempty"`
}

// Create returns a new bundle for a network named name, with a fresh swarm
// key. genesis is the genesis file's content (protobuf JSON).
func Create(name string, genesis []byte, embedder string, defaultThreshold float64) (Bundle, error) {
	key := make([]byte, 32)
	if _, err := rand.Read(key); err != nil {
		return Bundle{}, fmt.Errorf("bundle: swarm key: %w", err)
	}
	b := Bundle{
		Format:           Format,
		Name:             name,
		Genesis:          json.RawMessage(genesis),
		Embedder:         embedder,
		DefaultThreshold: defaultThreshold,
		IPFS:             IPFS{SwarmKey: hex.EncodeToString(key)},
	}
	return b, b.Validate()
}

// Load reads and validates the bundle at path.
func Load(path string) (Bundle, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Bundle{}, fmt.Errorf("bundle: %w", err)
	}
	var b Bundle
	if err := json.Unmarshal(data, &b); err != nil {
		return Bundle{}, fmt.Errorf("bundle %s: %w", path, err)
	}
	if err := b.Validate(); err != nil {
		return Bundle{}, fmt.Errorf("bundle %s: %w", path, err)
	}
	return b, nil
}

// Save writes the bundle to path, readable by its owner only (it contains
// the swarm key).
func (b Bundle) Save(path string) error {
	if err := b.Validate(); err != nil {
		return err
	}
	data, err := json.MarshalIndent(b, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(data, '\n'), 0o600)
}

// Validate checks the bundle's fields; the genesis itself is validated when
// a node loads it (internal/config).
func (b Bundle) Validate() error {
	var errs []error
	if b.Format != Format {
		errs = append(errs, fmt.Errorf("format %d, want %d", b.Format, Format))
	}
	if strings.TrimSpace(b.Name) == "" {
		errs = append(errs, errors.New("empty network name"))
	}
	if err := protojson.Unmarshal(b.Genesis, &genesisv1.Genesis{}); err != nil {
		errs = append(errs, fmt.Errorf("genesis: %w", err))
	}
	if !strings.Contains(b.Embedder, ":") {
		errs = append(errs, fmt.Errorf("embedder %q, want host:port", b.Embedder))
	}
	if !(b.DefaultThreshold >= -1 && b.DefaultThreshold <= 1) {
		errs = append(errs, fmt.Errorf("default threshold %v outside [-1, 1]", b.DefaultThreshold))
	}
	if key, err := hex.DecodeString(b.IPFS.SwarmKey); err != nil || len(key) != 32 {
		errs = append(errs, errors.New("swarm key must be 64 hexadecimal characters"))
	}
	for _, addr := range append(append(append([]string{}, b.Bootstrap...), b.Relays...), b.IPFS.Bootstrap...) {
		if !strings.Contains(addr, "/p2p/") {
			errs = append(errs, fmt.Errorf("address %q must end in /p2p/<peer-id>", addr))
		}
	}
	if err := errors.Join(errs...); err != nil {
		return fmt.Errorf("bundle: %w", err)
	}
	return nil
}
