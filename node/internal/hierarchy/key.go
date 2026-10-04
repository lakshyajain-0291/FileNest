package hierarchy

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
)

// KeySize is the length in bytes of a tagging-vector key.
const KeySize = sha256.Size

// Key is the DHT key k(t, d) of a tagging vector. It is comparable and can
// be used as a map key.
type Key [KeySize]byte

// DeriveKey returns k(t, d) = SHA-256(bytes(t^(1)) || d) for a tagging vector
// whose creation-time value is creation (paper Section 4.3). bytes encodes
// each component as a little-endian IEEE-754 float32; d is a big-endian
// uint32.
func DeriveKey(creation Vector, depth int) Key {
	buf := make([]byte, 4*len(creation)+4)
	for i, x := range creation {
		binary.LittleEndian.PutUint32(buf[4*i:], math.Float32bits(x))
	}
	binary.BigEndian.PutUint32(buf[4*len(creation):], uint32(depth))
	return sha256.Sum256(buf)
}

// KeyFromBytes converts a wire-format key.
func KeyFromBytes(b []byte) (Key, error) {
	var k Key
	if len(b) != KeySize {
		return k, fmt.Errorf("hierarchy: key has %d bytes, want %d", len(b), KeySize)
	}
	copy(k[:], b)
	return k, nil
}

// Compare orders keys bytewise; it breaks routing ties (paper Section 4.4).
func (k Key) Compare(other Key) int { return bytes.Compare(k[:], other[:]) }

// String returns the key in hexadecimal.
func (k Key) String() string { return hex.EncodeToString(k[:]) }
