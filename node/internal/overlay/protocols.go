package overlay

import "github.com/lakshyajain-0291/FileNest/node/internal/network"

// Protocol identifiers of the FileNest overlay. Each carries the wire.v1
// request message named in its comment; see
// proto/filenest/api/wire/v1/wire.proto for semantics. A breaking change to
// a message requires a new protocol version.
const (
	ProtoIndex    network.Protocol = "/filenest/index/1"     // IndexRequest -> ack
	ProtoIndexed  network.Protocol = "/filenest/indexed/1"   // IndexedNotice -> ack
	ProtoQuery    network.Protocol = "/filenest/query/1"     // QueryRequest -> ack
	ProtoResult   network.Protocol = "/filenest/result/1"    // QueryResult -> ack
	ProtoSync     network.Protocol = "/filenest/sync/1"      // SyncRequest -> ack
	ProtoOrigin   network.Protocol = "/filenest/origin/1"    // AddOriginRequest -> ack
	ProtoDedupGet network.Protocol = "/filenest/dedup-get/1" // DedupGetRequest -> DedupGetResponse
	ProtoDedupPut network.Protocol = "/filenest/dedup-put/1" // DedupPutRequest -> ack
	ProtoRootView network.Protocol = "/filenest/rootview/1"  // RootViewRequest -> RootView
	ProtoNode     network.Protocol = "/filenest/node/1"      // NodeGetRequest -> NodeGetResponse
)

// TopicRoots is the gossip topic carrying wire.v1 RootUpdate messages.
const TopicRoots = "filenest/roots/1"
