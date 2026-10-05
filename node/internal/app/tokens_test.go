package app

import (
	"encoding/base64"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestTokenLifecycle(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tokens.json")
	s, err := OpenTokens(path)
	if err != nil {
		t.Fatal(err)
	}
	if s.Valid("anything") || s.Valid("") {
		t.Error("an empty store accepted a token")
	}

	alice, err := s.Create("alice")
	if err != nil {
		t.Fatal(err)
	}
	if raw, err := base64.RawURLEncoding.DecodeString(alice); err != nil || len(raw) != 32 {
		t.Errorf("token %q is not 32 bytes of base64url", alice)
	}
	bob, err := s.Create("bob")
	if err != nil {
		t.Fatal(err)
	}
	if !s.Valid(alice) || !s.Valid(bob) {
		t.Error("created tokens are not valid")
	}
	if s.Valid(alice[:len(alice)-1]) || s.Valid(alice+"x") {
		t.Error("a modified token is valid")
	}
	if _, err := s.Create("alice"); err == nil {
		t.Error("a second token named alice was created")
	}

	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(data), alice) || strings.Contains(string(data), bob) {
		t.Errorf("tokens.json contains a token in clear:\n%s", data)
	}

	list, err := s.List()
	if err != nil || len(list) != 2 || list[0].Name != "alice" || list[1].Name != "bob" ||
		time.Since(list[0].Created) > time.Minute {
		t.Errorf("List = %+v, %v", list, err)
	}

	if err := s.Revoke("alice"); err != nil {
		t.Fatal(err)
	}
	if s.Valid(alice) || !s.Valid(bob) {
		t.Error("after revoking alice: want alice rejected and bob accepted")
	}
	if err := s.Revoke("alice"); !errors.Is(err, ErrNoToken) {
		t.Errorf("revoking an unknown token = %v, want ErrNoToken", err)
	}
}

// A node's store sees tokens created and revoked by another process (the
// `filenest token` command) through the file.
func TestTokenStoreSeesOtherWriters(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tokens.json")
	node, err := OpenTokens(path)
	if err != nil {
		t.Fatal(err)
	}
	cli, err := OpenTokens(path)
	if err != nil {
		t.Fatal(err)
	}
	token, err := cli.Create("carol")
	if err != nil {
		t.Fatal(err)
	}
	if !node.Valid(token) {
		t.Error("the node rejects a token created by another store")
	}
	if err := cli.Revoke("carol"); err != nil {
		t.Fatal(err)
	}
	if node.Valid(token) {
		t.Error("the node accepts a token revoked by another store")
	}
}

func TestTokenStoreFailsClosed(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tokens.json")
	s, err := OpenTokens(path)
	if err != nil {
		t.Fatal(err)
	}
	token, err := s.Create("dave")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("{not json"), 0o600); err != nil {
		t.Fatal(err)
	}
	if s.Valid(token) {
		t.Error("a token is accepted although the store is unreadable")
	}
	if _, err := OpenTokens(path); err == nil {
		t.Error("OpenTokens of a corrupt file succeeded")
	}
}

func TestTokenNames(t *testing.T) {
	s, err := OpenTokens(filepath.Join(t.TempDir(), "tokens.json"))
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"", "-x", "has space", strings.Repeat("a", 65), "a/b"} {
		if _, err := s.Create(name); err == nil {
			t.Errorf("Create(%q) succeeded", name)
		}
	}
	for _, name := range []string{"alice", "lab-laptop.2", "bob@lab", strings.Repeat("a", 64)} {
		if _, err := s.Create(name); err != nil {
			t.Errorf("Create(%q) = %v", name, err)
		}
	}
}
