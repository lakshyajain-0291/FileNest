// Package network is the contract between FileNest and the peer-to-peer
// substrate it runs on. The overlay depends only on these interfaces; it does
// not know which implementation (libp2p in package p2p, or the in-process
// simulator in package memnet) carries its messages or answers its DHT
// lookups.
//
// The contract has three capabilities, split so that consumers can depend on
// the narrowest one they need:
//
//   - Messenger: request/response exchanges with a named peer.
//   - Locator: the DHT's responsibility mapping, key -> closest peers.
//   - Broadcaster: best-effort publish/subscribe to every peer.
//
// Every implementation must pass the conformance suite in package nettest.
package network

import (
	"context"
	"errors"
	"fmt"
)

// PeerID identifies a peer. Its format is defined by the implementation;
// callers must treat it as an opaque, comparable, printable value.
type PeerID string

// Protocol names a request/response protocol, for example
// "/filenest/index/1". Protocols are defined by the application.
type Protocol string

// Handler serves one inbound request and returns the response payload. It
// may be invoked concurrently. ctx is cancelled when the requester gives up
// or the network is closed. Returning a non-nil error makes the requester's
// Request call fail with a *RemoteError carrying err's message.
type Handler func(ctx context.Context, from PeerID, request []byte) (response []byte, err error)

// MaxMessageSize is the largest request or response payload every
// implementation must carry.
const MaxMessageSize = 4 << 20

// Messenger exchanges request/response messages with individual peers.
type Messenger interface {
	// Self returns the local peer's identifier.
	Self() PeerID

	// Request sends request to peer to on protocol p and waits for the
	// response, until ctx is done. A request addressed to Self is delivered
	// to the local handler. Errors: *RemoteError if the remote handler
	// failed, ErrNoHandler if the remote has no handler for p,
	// ErrUnreachable if the peer cannot be contacted, ErrTooLarge,
	// ErrClosed, or ctx's error.
	Request(ctx context.Context, to PeerID, p Protocol, request []byte) ([]byte, error)

	// Handle registers h for inbound requests on p, replacing any earlier
	// handler. A nil h removes the handler.
	Handle(p Protocol, h Handler)
}

// Locator resolves responsibility for keys, the DHTLookup_k primitive of
// the paper.
type Locator interface {
	// ClosestPeers returns up to count distinct live peers closest to key
	// under the DHT's distance metric, nearest first. The local peer is a
	// candidate like any other. Implementations may answer from a cache, so
	// callers must tolerate a recently departed peer in the result.
	ClosestPeers(ctx context.Context, key []byte, count int) ([]PeerID, error)
}

// Broadcaster disseminates messages to every peer subscribed to a topic.
// Delivery is best effort: unordered, possibly duplicated, possibly lost.
type Broadcaster interface {
	// Publish sends data to the subscribers of topic.
	Publish(ctx context.Context, topic string, data []byte) error

	// Subscribe invokes h for every message published on topic by another
	// peer; messages published by the local peer are not delivered to it.
	// h is called from a single goroutine per subscription. The returned
	// cancel function ends the subscription and may be called more than
	// once.
	Subscribe(topic string, h func(from PeerID, data []byte)) (cancel func(), err error)
}

// Network is a running peer: all three capabilities plus lifecycle.
type Network interface {
	Messenger
	Locator
	Broadcaster

	// Peers returns the peers the local peer is currently connected to.
	Peers() []PeerID

	// Close leaves the network. In-flight requests fail with ErrClosed and
	// handlers stop being invoked.
	Close() error
}

var (
	// ErrClosed is returned by operations on a closed Network.
	ErrClosed = errors.New("network: closed")
	// ErrUnreachable reports that a peer could not be contacted.
	ErrUnreachable = errors.New("network: peer unreachable")
	// ErrNoHandler reports that the remote peer does not serve the protocol.
	ErrNoHandler = errors.New("network: no handler for protocol")
	// ErrTooLarge reports a payload larger than MaxMessageSize.
	ErrTooLarge = errors.New("network: message too large")
)

// RemoteError is returned by Request when the remote handler failed.
type RemoteError struct {
	Peer    PeerID
	Message string
}

func (e *RemoteError) Error() string {
	return fmt.Sprintf("network: remote %s: %s", e.Peer, e.Message)
}
