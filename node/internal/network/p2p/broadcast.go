package p2p

import (
	"bytes"
	"context"
	"sync"

	"github.com/lakshyajain-0291/FileNest/node/internal/network"

	pubsub "github.com/libp2p/go-libp2p-pubsub"
)

// Publish implements network.Broadcaster with GossipSub.
func (h *Host) Publish(ctx context.Context, topic string, data []byte) error {
	if h.isClosed() {
		return network.ErrClosed
	}
	if len(data) > network.MaxMessageSize {
		return network.ErrTooLarge
	}
	t, err := h.topic(topic)
	if err != nil {
		return err
	}
	if err := t.Publish(ctx, data); err != nil {
		return h.closedOr(err)
	}
	return nil
}

// Subscribe implements network.Broadcaster. GossipSub delivers a peer's own
// messages to its subscriptions; they are filtered out here.
func (h *Host) Subscribe(topic string, handler func(from network.PeerID, data []byte)) (func(), error) {
	t, err := h.topic(topic)
	if err != nil {
		return nil, err
	}
	sub, err := t.Subscribe()
	if err != nil {
		return nil, h.closedOr(err)
	}
	go func() {
		for {
			msg, err := sub.Next(h.ctx)
			if err != nil {
				return // subscription cancelled or host closed
			}
			if from := msg.GetFrom(); from != h.id {
				// Subscriptions on one topic share a message: each handler
				// gets its own copy of the payload.
				handler(network.PeerID(from.String()), bytes.Clone(msg.Data))
			}
		}
	}()
	return sync.OnceFunc(sub.Cancel), nil
}

// topic returns the joined topic, joining it on first use; pub/sub allows
// one join per topic, and topics stay joined until Close.
func (h *Host) topic(name string) (*pubsub.Topic, error) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed {
		return nil, network.ErrClosed
	}
	if t, ok := h.topics[name]; ok {
		return t, nil
	}
	t, err := h.ps.Join(name)
	if err != nil {
		return nil, h.closedOr(err)
	}
	h.topics[name] = t
	return t, nil
}
