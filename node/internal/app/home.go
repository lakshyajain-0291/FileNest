// Package app is the FileNest application's local state: the home directory
// with the joined network and the node's settings (config.json), its p2p
// identity, the access tokens of thin clients, the library of added files,
// the managed IPFS node, the runtime information of the last started node
// (node.json) and the logs.
package app

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"

	"github.com/libp2p/go-libp2p/core/crypto"
	"github.com/libp2p/go-libp2p/core/peer"
)

// HomeEnv is the environment variable that overrides the default home
// directory (the --home flag overrides both).
const HomeEnv = "FILENEST_HOME"

// Home is a FileNest home directory:
//
//	config.json    joined network bundle and node settings (secret: swarm key)
//	identity.key   p2p private key, created on first start
//	tokens.json    access tokens of thin clients (hashes only)
//	library.json   files added through this node
//	node.json      addresses of the last started node
//	overlay.db     the node's share of the network's index (the tagging
//	               vectors and dedup records it hosts, its root view and
//	               the CIDs it indexed), kept across restarts
//	ipfs/, bin/    managed IPFS repository and binary
//	logs/          filenest.log (for people), trace.jsonl (event log,
//	               docs/TRACING.md); each rotated to *.1 at LogLimit
type Home struct {
	Dir string
}

// ResolveHome returns the home directory: flagValue if not empty, else the
// FILENEST_HOME environment variable, else %APPDATA%\FileNest on Windows and
// ~/.filenest elsewhere.
func ResolveHome(flagValue string, getenv func(string) string) (Home, error) {
	dir := flagValue
	if dir == "" {
		dir = getenv(HomeEnv)
	}
	if dir == "" {
		var err error
		if dir, err = defaultDir(); err != nil {
			return Home{}, fmt.Errorf("home directory: %w (set %s or pass --home)", err, HomeEnv)
		}
	}
	abs, err := filepath.Abs(dir)
	if err != nil {
		return Home{}, fmt.Errorf("home directory: %w", err)
	}
	return Home{Dir: abs}, nil
}

func defaultDir() (string, error) {
	if runtime.GOOS == "windows" {
		appData, err := os.UserConfigDir() // %AppData%
		if err != nil {
			return "", err
		}
		return filepath.Join(appData, "FileNest"), nil
	}
	userHome, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(userHome, ".filenest"), nil
}

// ConfigPath is the file holding the joined network and node settings.
func (h Home) ConfigPath() string { return filepath.Join(h.Dir, "config.json") }

// IdentityPath is the p2p private key (p2p.Config.IdentityPath).
func (h Home) IdentityPath() string { return filepath.Join(h.Dir, "identity.key") }

// TokensPath is the access token store.
func (h Home) TokensPath() string { return filepath.Join(h.Dir, "tokens.json") }

// LibraryPath is the record of files added through this node
// (service.Config.LibraryPath).
func (h Home) LibraryPath() string { return filepath.Join(h.Dir, "library.json") }

// StatePath is the node's overlay state (overlay.Config.StatePath).
func (h Home) StatePath() string { return filepath.Join(h.Dir, "overlay.db") }

// NodeInfoPath is the runtime information written by `filenest start`.
func (h Home) NodeInfoPath() string { return filepath.Join(h.Dir, "node.json") }

// LogPath is the node's log file.
func (h Home) LogPath() string { return filepath.Join(h.Dir, "logs", "filenest.log") }

// TracePath is the node's event log: protocol records and application
// events, one JSON object per line (docs/TRACING.md).
func (h Home) TracePath() string { return filepath.Join(h.Dir, "logs", "trace.jsonl") }

// Init creates the home and logs directories, accessible to their owner
// only, if they do not exist.
func (h Home) Init() error {
	if err := os.MkdirAll(filepath.Dir(h.LogPath()), 0o700); err != nil {
		return fmt.Errorf("create home directory: %w", err)
	}
	return nil
}

// PeerID returns the peer identifier of the identity in the home directory
// (libp2p's protobuf key encoding, as written by internal/network/p2p), or
// "" if the node has never started.
func (h Home) PeerID() (string, error) {
	data, err := os.ReadFile(h.IdentityPath())
	if errors.Is(err, fs.ErrNotExist) {
		return "", nil
	}
	if err != nil {
		return "", fmt.Errorf("read identity: %w", err)
	}
	key, err := crypto.UnmarshalPrivateKey(data)
	if err != nil {
		return "", fmt.Errorf("identity %s: %w", h.IdentityPath(), err)
	}
	id, err := peer.IDFromPrivateKey(key)
	if err != nil {
		return "", fmt.Errorf("identity %s: %w", h.IdentityPath(), err)
	}
	return id.String(), nil
}

// readJSON decodes the JSON file at path into v. A missing file is reported
// as an error wrapping fs.ErrNotExist.
func readJSON(path string, v any) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(data, v); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	return nil
}

// writeJSON writes v as indented JSON to path atomically with permissions
// perm.
func writeJSON(path string, v any, perm fs.FileMode) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return writeFileAtomic(path, append(data, '\n'), perm)
}

// writeFileAtomic replaces the file at path with data: it writes a temporary
// file in the same directory and renames it over path, so readers (another
// filenest process) see either the old or the new content, never a partial
// one. On Windows perm only controls the read-only attribute; the home
// directory under %AppData% is private to the user.
func writeFileAtomic(path string, data []byte, perm fs.FileMode) (err error) {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	f, err := os.CreateTemp(dir, "."+filepath.Base(path)+".*.tmp")
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			f.Close()
			os.Remove(f.Name())
		}
	}()
	if err := f.Chmod(perm); err != nil {
		return err
	}
	if _, err := f.Write(data); err != nil {
		return err
	}
	if err := f.Sync(); err != nil {
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}
