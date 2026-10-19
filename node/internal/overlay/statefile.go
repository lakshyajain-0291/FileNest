package overlay

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"time"

	bolt "go.etcd.io/bbolt"
	berrors "go.etcd.io/bbolt/errors"
	"google.golang.org/protobuf/proto"

	wirev1 "github.com/lakshyajain-0291/FileNest/node/gen/filenest/api/wire/v1"
	"github.com/lakshyajain-0291/FileNest/node/internal/hierarchy"
)

// The state file is a bbolt database: one file, changed only by
// transactions that are atomic and durable when they return, so a crash or
// kill leaves the state of the last completed write and never part of one.
// Its buckets:
//
//	meta      "format" → stateFormat, "network" → networkID
//	nodes     k(t)            → NodeState of a hosted node
//	children  k(t) ‖ k(child) → NodeState of a child (routing nodes)
//	entries   k(t) ‖ cid      → Entry (leaves)
//	roots     k(t)            → NodeState of a depth-1 vector in the root view
//	seen      cid             → leaf key ‖ 1 if the peer is an origin, else 0 (H_p)
//	dedup     cid             → DedupRecord
//
// Values are wire.v1 messages and are decoded on load by the codec that
// validates what peers send, so a damaged file is refused rather than
// putting invalid state in the store.
var (
	bucketMeta     = []byte("meta")
	bucketNodes    = []byte("nodes")
	bucketChildren = []byte("children")
	bucketEntries  = []byte("entries")
	bucketRoots    = []byte("roots")
	bucketSeen     = []byte("seen")
	bucketDedup    = []byte("dedup")

	metaFormat  = []byte("format")
	metaNetwork = []byte("network")
)

// stateFormat is the version of the layout above. A file of another
// version is refused rather than misread.
const stateFormat = 1

// stateLockTimeout bounds the wait for the file's lock, which another
// process using the same file holds while it runs.
const stateLockTimeout = time.Second

// stateFile is the stateStore of a Node with Config.StatePath.
type stateFile struct {
	db    *bolt.DB
	path  string
	codec codec
	log   *slog.Logger
}

// openStateFile opens the state file at path, creating it if it does not
// exist, and checks that it belongs to the network identified by network.
func openStateFile(path string, c codec, network [sha256.Size]byte, log *slog.Logger) (*stateFile, error) {
	db, err := bolt.Open(path, 0o600, &bolt.Options{Timeout: stateLockTimeout})
	if errors.Is(err, berrors.ErrTimeout) {
		return nil, fmt.Errorf("overlay: state file %s is in use by another process", path)
	}
	if err != nil {
		return nil, fmt.Errorf("overlay: open state file %s: %w", path, err)
	}
	if err := db.Update(func(tx *bolt.Tx) error { return initStateFile(tx, network) }); err != nil {
		return nil, errors.Join(fmt.Errorf("overlay: state file %s: %w", path, err), db.Close())
	}
	return &stateFile{db: db, path: path, codec: c, log: log}, nil
}

// initStateFile creates the buckets and the metadata of a new file, and
// checks those of an existing one.
func initStateFile(tx *bolt.Tx, network [sha256.Size]byte) error {
	for _, name := range [][]byte{bucketMeta, bucketNodes, bucketChildren, bucketEntries, bucketRoots, bucketSeen, bucketDedup} {
		if _, err := tx.CreateBucketIfNotExists(name); err != nil {
			return err
		}
	}
	meta := tx.Bucket(bucketMeta)
	format := meta.Get(metaFormat)
	if format == nil {
		if err := meta.Put(metaFormat, []byte{stateFormat}); err != nil {
			return err
		}
		return meta.Put(metaNetwork, network[:])
	}
	if !bytes.Equal(format, []byte{stateFormat}) {
		return fmt.Errorf("unknown format %v, want %d", format, stateFormat)
	}
	if !bytes.Equal(meta.Get(metaNetwork), network[:]) {
		return errors.New("it holds the state of another network (the genesis parameters differ); " +
			"move it away to start this node afresh")
	}
	return nil
}

func (f *stateFile) load() (savedState, error) {
	var s savedState
	err := f.db.View(func(tx *bolt.Tx) error {
		var err error
		if s.nodes, err = f.loadNodes(tx); err != nil {
			return err
		}
		if s.roots, err = f.loadRoots(tx); err != nil {
			return err
		}
		if s.seen, err = loadSeen(tx); err != nil {
			return err
		}
		s.records, err = f.loadRecords(tx)
		return err
	})
	if err != nil {
		return savedState{}, fmt.Errorf("overlay: state file %s: %w", f.path, err)
	}
	return s, nil
}

// loadNodes returns the hosted nodes with their children and entries.
func (f *stateFile) loadNodes(tx *bolt.Tx) ([]replicaState, error) {
	nodes := make(map[hierarchy.Key]*replicaState)
	err := tx.Bucket(bucketNodes).ForEach(func(k, v []byte) error {
		var w wirev1.NodeState
		if err := unmarshal(v, &w); err != nil {
			return err
		}
		r, c, err := f.codec.state(&w)
		if err != nil {
			return err
		}
		if !bytes.Equal(k, r.key[:]) {
			return fmt.Errorf("node record %x holds node %s", k, r.key)
		}
		nodes[r.key] = &replicaState{ref: r, state: c}
		return nil
	})
	if err != nil {
		return nil, err
	}
	err = tx.Bucket(bucketChildren).ForEach(func(k, v []byte) error {
		parent, child, err := splitKey(k, nodes)
		if err != nil {
			return err
		}
		var w wirev1.NodeState
		if err := unmarshal(v, &w); err != nil {
			return err
		}
		c, err := f.codec.child(parent.ref, &w)
		if err != nil {
			return err
		}
		if !bytes.Equal(child, c.Key[:]) {
			return fmt.Errorf("child record %x holds child %s", k, c.Key)
		}
		parent.children = append(parent.children, c)
		return nil
	})
	if err != nil {
		return nil, err
	}
	err = tx.Bucket(bucketEntries).ForEach(func(k, v []byte) error {
		leaf, cid, err := splitKey(k, nodes)
		if err != nil {
			return err
		}
		var w wirev1.Entry
		if err := unmarshal(v, &w); err != nil {
			return err
		}
		e, err := f.codec.leafEntry(leaf.ref, &w)
		if err != nil {
			return err
		}
		if e.cid != string(cid) {
			return fmt.Errorf("entry record %x holds CID %q", k, e.cid)
		}
		leaf.entries = append(leaf.entries, e)
		return nil
	})
	if err != nil {
		return nil, err
	}
	out := make([]replicaState, 0, len(nodes))
	for _, rs := range nodes {
		out = append(out, *rs)
	}
	return out, nil
}

// splitKey splits the key of a child or entry record into the node it
// belongs to, which must be stored, and the rest.
func splitKey(k []byte, nodes map[hierarchy.Key]*replicaState) (*replicaState, []byte, error) {
	if len(k) <= hierarchy.KeySize {
		return nil, nil, fmt.Errorf("record key %x is too short", k)
	}
	key, err := hierarchy.KeyFromBytes(k[:hierarchy.KeySize])
	if err != nil {
		return nil, nil, err
	}
	rs := nodes[key]
	if rs == nil {
		return nil, nil, fmt.Errorf("record %x belongs to no stored node", k)
	}
	return rs, k[hierarchy.KeySize:], nil
}

func (f *stateFile) loadRoots(tx *bolt.Tx) ([]hierarchy.Candidate, error) {
	var out []hierarchy.Candidate
	err := tx.Bucket(bucketRoots).ForEach(func(k, v []byte) error {
		var w wirev1.NodeState
		if err := unmarshal(v, &w); err != nil {
			return err
		}
		r, c, err := f.codec.state(&w)
		if err != nil {
			return err
		}
		if r.depth != 1 || !bytes.Equal(k, r.key[:]) {
			return fmt.Errorf("root record %x holds node %s at depth %d", k, r.key, r.depth)
		}
		out = append(out, hierarchy.Candidate{Key: r.key, Centroid: c})
		return nil
	})
	return out, err
}

func loadSeen(tx *bolt.Tx) (map[string]seenCID, error) {
	out := make(map[string]seenCID)
	err := tx.Bucket(bucketSeen).ForEach(func(k, v []byte) error {
		if len(v) != hierarchy.KeySize+1 || v[hierarchy.KeySize] > 1 {
			return fmt.Errorf("malformed H_p record for %q", k)
		}
		leaf, err := hierarchy.KeyFromBytes(v[:hierarchy.KeySize])
		if err != nil {
			return err
		}
		out[string(k)] = seenCID{leaf: leaf, isOrigin: v[hierarchy.KeySize] == 1}
		return nil
	})
	return out, err
}

func (f *stateFile) loadRecords(tx *bolt.Tx) (map[string]dedupRecord, error) {
	out := make(map[string]dedupRecord)
	err := tx.Bucket(bucketDedup).ForEach(func(k, v []byte) error {
		var w wirev1.DedupRecord
		if err := unmarshal(v, &w); err != nil {
			return err
		}
		cid, rec, err := f.codec.dedupRecord(&w)
		if err != nil {
			return err
		}
		if cid != string(k) {
			return fmt.Errorf("dedup record %q holds CID %q", k, cid)
		}
		out[cid] = rec
		return nil
	})
	return out, err
}

func (f *stateFile) saveNode(rs replicaState) error {
	return f.update(func(tx *bolt.Tx) error {
		if err := put(tx.Bucket(bucketNodes), rs.ref.key[:], wireState(rs.ref, rs.state)); err != nil {
			return err
		}
		children := tx.Bucket(bucketChildren)
		for _, c := range rs.children {
			w := wireState(ref{key: c.Key, depth: rs.ref.depth + 1}, c.Centroid)
			if err := put(children, slices.Concat(rs.ref.key[:], c.Key[:]), w); err != nil {
				return err
			}
		}
		entries := tx.Bucket(bucketEntries)
		for _, e := range rs.entries {
			if err := put(entries, slices.Concat(rs.ref.key[:], []byte(e.cid)), wireEntry(e.cid, e.entry)); err != nil {
				return err
			}
		}
		return nil
	})
}

func (f *stateFile) saveRoot(key hierarchy.Key, c hierarchy.Centroid) error {
	return f.update(func(tx *bolt.Tx) error {
		return put(tx.Bucket(bucketRoots), key[:], wireState(ref{key: key, depth: 1}, c))
	})
}

func (f *stateFile) saveSeen(cid string, s seenCID) error {
	v := make([]byte, hierarchy.KeySize+1)
	copy(v, s.leaf[:])
	if s.isOrigin {
		v[hierarchy.KeySize] = 1
	}
	return f.update(func(tx *bolt.Tx) error { return tx.Bucket(bucketSeen).Put([]byte(cid), v) })
}

func (f *stateFile) saveRecord(cid string, r dedupRecord) error {
	return f.update(func(tx *bolt.Tx) error {
		return put(tx.Bucket(bucketDedup), []byte(cid), f.codec.wireDedupRecord(cid, r))
	})
}

func (f *stateFile) close() error { return f.db.Close() }

// update runs fn in a write transaction. A failure is logged here, where
// every write passes, and returned so that the operation that made the
// change fails too; writes after close fail like any operation of a
// stopped Node and are not logged.
func (f *stateFile) update(fn func(*bolt.Tx) error) error {
	err := f.db.Update(fn)
	if err == nil {
		return nil
	}
	if !errors.Is(err, berrors.ErrDatabaseNotOpen) {
		f.log.Error("overlay: write state file", "path", f.path, "err", err)
	}
	return fmt.Errorf("overlay: write state file: %w", err)
}

// put stores m, encoded, under key.
func put(b *bolt.Bucket, key []byte, m proto.Message) error {
	v, err := proto.Marshal(m)
	if err != nil {
		return err
	}
	return b.Put(key, v)
}
