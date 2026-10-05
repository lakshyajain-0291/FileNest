package app

import (
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"regexp"
	"slices"
	"sync"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/httpapi"
)

// ErrNoToken reports a token name that does not exist.
var ErrNoToken = errors.New("no such token")

// tokenName restricts names to what is easy to type and to read in a list.
var tokenName = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._@-]{0,63}$`)

// TokenInfo describes a token; the token itself is never stored.
type TokenInfo struct {
	Name    string    `json:"name"`
	Created time.Time `json:"created"`
}

// storedToken is one entry of tokens.json.
type storedToken struct {
	TokenInfo
	// SHA256 is the hexadecimal SHA-256 digest of the token.
	SHA256 string `json:"sha256"`
}

type tokenFile struct {
	Tokens []storedToken `json:"tokens"`
}

// TokenStore holds the access tokens that let thin clients on other
// machines use the node (tokens.json). Only SHA-256 digests are stored:
// a token is shown once, when created. Tokens are 32 random bytes, so an
// unsalted digest cannot be reversed by guessing.
//
// Tokens are created and revoked by `filenest token` while the node may be
// running in another process; Valid rereads the file when it has changed, so
// a revocation takes effect on the next request.
type TokenStore struct {
	path string

	mu      sync.Mutex
	digests [][sha256.Size]byte
	stamp   fileStamp // of the file digests was read from
}

var _ httpapi.TokenChecker = (*TokenStore)(nil)

// fileStamp identifies a version of a file well enough to notice that it
// was replaced (atomic writes always change both on a real update).
type fileStamp struct {
	modTime time.Time
	size    int64
	exists  bool
}

// OpenTokens opens the token store at path; a missing file is an empty
// store.
func OpenTokens(path string) (*TokenStore, error) {
	s := &TokenStore{path: path}
	if _, err := s.load(); err != nil {
		return nil, err
	}
	return s, nil
}

// load rereads the file, remembering its digests and stamp, and returns its
// entries.
func (s *TokenStore) load() ([]storedToken, error) {
	stamp, err := stampOf(s.path)
	if err != nil {
		return nil, err
	}
	var f tokenFile
	if stamp.exists {
		if err := readJSON(s.path, &f); err != nil {
			return nil, fmt.Errorf("read tokens: %w", err)
		}
	}
	digests := make([][sha256.Size]byte, 0, len(f.Tokens))
	for _, t := range f.Tokens {
		var d [sha256.Size]byte
		if n, err := hex.Decode(d[:], []byte(t.SHA256)); err != nil || n != sha256.Size {
			return nil, fmt.Errorf("tokens %s: token %q has a malformed digest", s.path, t.Name)
		}
		digests = append(digests, d)
	}
	s.digests, s.stamp = digests, stamp
	return f.Tokens, nil
}

func stampOf(path string) (fileStamp, error) {
	fi, err := os.Stat(path)
	if errors.Is(err, fs.ErrNotExist) {
		return fileStamp{}, nil
	}
	if err != nil {
		return fileStamp{}, fmt.Errorf("read tokens: %w", err)
	}
	return fileStamp{modTime: fi.ModTime(), size: fi.Size(), exists: true}, nil
}

func (s *TokenStore) save(tokens []storedToken) error {
	if err := writeJSON(s.path, tokenFile{Tokens: tokens}, 0o600); err != nil {
		return fmt.Errorf("write tokens: %w", err)
	}
	_, err := s.load()
	return err
}

// Create makes a new token named name and returns it; it cannot be
// retrieved later.
func (s *TokenStore) Create(name string) (string, error) {
	if !tokenName.MatchString(name) {
		return "", fmt.Errorf("token name %q: use 1 to 64 letters, digits, '.', '_', '@' or '-', "+
			"starting with a letter or digit", name)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	tokens, err := s.load()
	if err != nil {
		return "", err
	}
	if slices.ContainsFunc(tokens, func(t storedToken) bool { return t.Name == name }) {
		return "", fmt.Errorf("a token named %q already exists", name)
	}
	secret := make([]byte, 32)
	if _, err := rand.Read(secret); err != nil {
		return "", err
	}
	token := base64.RawURLEncoding.EncodeToString(secret)
	digest := sha256.Sum256([]byte(token))
	tokens = append(tokens, storedToken{
		TokenInfo: TokenInfo{Name: name, Created: time.Now().UTC().Truncate(time.Second)},
		SHA256:    hex.EncodeToString(digest[:]),
	})
	if err := s.save(tokens); err != nil {
		return "", err
	}
	return token, nil
}

// List returns the tokens' names and creation times, oldest first.
func (s *TokenStore) List() ([]TokenInfo, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	tokens, err := s.load()
	if err != nil {
		return nil, err
	}
	out := make([]TokenInfo, len(tokens))
	for i, t := range tokens {
		out[i] = t.TokenInfo
	}
	return out, nil
}

// Revoke deletes the token named name; ErrNoToken if there is none.
func (s *TokenStore) Revoke(name string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	tokens, err := s.load()
	if err != nil {
		return err
	}
	kept := slices.DeleteFunc(tokens, func(t storedToken) bool { return t.Name == name })
	if len(kept) == len(tokens) {
		return fmt.Errorf("%w named %q", ErrNoToken, name)
	}
	return s.save(kept)
}

// Valid implements httpapi.TokenChecker. It compares the token's digest
// with every stored digest in constant time. If the file can no longer be
// read, every token is rejected until it can.
func (s *TokenStore) Valid(token string) bool {
	if token == "" {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if stamp, err := stampOf(s.path); err != nil || stamp != s.stamp {
		if _, err := s.load(); err != nil {
			s.digests = nil
			return false
		}
	}
	digest := sha256.Sum256([]byte(token))
	valid := 0
	for _, d := range s.digests {
		valid |= subtle.ConstantTimeCompare(digest[:], d[:])
	}
	return valid == 1
}
