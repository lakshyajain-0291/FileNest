package p2p

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"runtime/debug"

	"github.com/lakshyajain-0291/FileNest/node/internal/network"

	lpnet "github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
	"github.com/libp2p/go-libp2p/core/protocol"
	msmux "github.com/multiformats/go-multistream"
)

// Every request uses its own libp2p stream, negotiated on the request's
// protocol. Frames on the stream:
//
//	request  = uvarint(len) ‖ payload
//	response = status ‖ uvarint(len) ‖ payload      (status statusOK)
//	         | status ‖ uvarint(len) ‖ error text   (status statusError)
//
// Both sides refuse a length above network.MaxMessageSize before reading or
// sending the payload. A handler response above the limit is announced by
// its header alone, which the requester rejects with ErrTooLarge.
//
// The requester keeps its write side open until it has read the response,
// instead of closing it after the request. The responder watches its read
// side while the handler runs: EOF or a reset there means the requester is
// done or has given up, and cancels the handler's context. After a close,
// a reset would go unnoticed (muxers keep reporting EOF on a closed side).
const (
	statusOK    byte = 0
	statusError byte = 1
)

// errNegotiationFailed matches the reset with which a remote rejects a
// stream whose protocol it does not serve: libp2p's multistream muxer after
// an optimistically sent request, or serve when the handler was removed
// after negotiation.
var errNegotiationFailed = &lpnet.StreamError{ErrorCode: lpnet.StreamProtocolNegotiationFailed, Remote: true}

// Handle implements network.Messenger. The libp2p stream handler is
// registered while a handler exists, so a peer asking for an unserved
// protocol gets libp2p's "protocol not supported" (ErrNoHandler).
func (h *Host) Handle(p network.Protocol, handler network.Handler) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed {
		return
	}
	_, registered := h.handlers[p]
	switch {
	case handler != nil:
		if !registered {
			h.host.SetStreamHandler(protocol.ID(p), h.serve)
		}
		h.handlers[p] = handler
	case registered:
		delete(h.handlers, p)
		h.host.RemoveStreamHandler(protocol.ID(p))
	}
}

func (h *Host) handler(p network.Protocol) network.Handler {
	h.mu.RLock()
	defer h.mu.RUnlock()
	if h.closed {
		return nil
	}
	return h.handlers[p]
}

// Request implements network.Messenger.
func (h *Host) Request(ctx context.Context, to network.PeerID, p network.Protocol, req []byte) ([]byte, error) {
	if h.isClosed() {
		return nil, network.ErrClosed
	}
	if len(req) > network.MaxMessageSize {
		return nil, network.ErrTooLarge
	}
	// rctx ends the exchange when the caller gives up or the host closes.
	rctx, cancel := context.WithCancel(ctx)
	defer cancel()
	stop := context.AfterFunc(h.ctx, cancel)
	defer stop()

	var resp []byte
	var err error
	if to == h.self {
		resp, err = h.requestSelf(rctx, p, req)
	} else {
		resp, err = h.requestPeer(rctx, to, p, req)
	}
	if err != nil {
		err = h.requestError(ctx, err)
		if errors.Is(err, network.ErrUnreachable) {
			if id, decodeErr := peer.Decode(string(to)); decodeErr == nil {
				h.lookups.forget(id)
			}
		}
		return nil, err
	}
	return resp, nil
}

// requestError maps a failed exchange to the errors of the contract.
// Cancellation and shutdown are checked before the transport error because
// they work by resetting the stream, which surfaces as an unrelated stream
// error.
func (h *Host) requestError(ctx context.Context, err error) error {
	var remote *network.RemoteError
	switch {
	case errors.As(err, &remote), errors.Is(err, network.ErrTooLarge):
		return err
	case ctx.Err() != nil:
		return ctx.Err()
	case h.ctx.Err() != nil:
		return network.ErrClosed
	case errors.Is(err, network.ErrNoHandler),
		errors.Is(err, msmux.ErrNotSupported[protocol.ID]{}),
		errors.Is(err, errNegotiationFailed):
		return network.ErrNoHandler
	default:
		return fmt.Errorf("%w: %v", network.ErrUnreachable, err)
	}
}

// requestSelf runs the local handler directly, as if the request had come
// over the network: it gets its own copy of the request and its response is
// subject to the same size limit.
func (h *Host) requestSelf(ctx context.Context, p network.Protocol, req []byte) ([]byte, error) {
	handler := h.handler(p)
	if handler == nil {
		return nil, network.ErrNoHandler
	}
	type result struct {
		resp []byte
		err  error
	}
	done := make(chan result, 1)
	go func() {
		resp, err := h.invoke(ctx, p, handler, h.self, bytes.Clone(req))
		done <- result{bytes.Clone(resp), err}
	}()
	select {
	case r := <-done:
		switch {
		case r.err != nil:
			return nil, &network.RemoteError{Peer: h.self, Message: r.err.Error()}
		case len(r.resp) > network.MaxMessageSize:
			return nil, network.ErrTooLarge
		default:
			return r.resp, nil
		}
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func (h *Host) requestPeer(ctx context.Context, to network.PeerID, p network.Protocol, req []byte) ([]byte, error) {
	id, err := peer.Decode(string(to))
	if err != nil {
		return nil, err
	}
	s, err := h.host.NewStream(ctx, id, protocol.ID(p))
	if err != nil {
		return nil, err
	}
	// The reset unblocks the reads and writes below and tells the
	// responder to cancel its handler.
	stop := context.AfterFunc(ctx, func() { _ = s.Reset() })
	defer stop()

	resp, err := exchange(s, to, req)
	if err != nil {
		_ = s.Reset()
		return nil, err
	}
	_ = s.Close()
	return resp, nil
}

func exchange(s lpnet.Stream, to network.PeerID, req []byte) ([]byte, error) {
	if err := writeFrame(s, nil, req); err != nil {
		return nil, err
	}
	r := bufio.NewReader(s)
	status, err := r.ReadByte()
	if err != nil {
		return nil, err
	}
	payload, err := readFrame(r)
	if err != nil {
		return nil, err
	}
	switch status {
	case statusOK:
		return payload, nil
	case statusError:
		return nil, &network.RemoteError{Peer: to, Message: string(payload)}
	default:
		return nil, fmt.Errorf("p2p: response with unknown status %d", status)
	}
}

// serve is the libp2p stream handler of every protocol with a handler.
func (h *Host) serve(s lpnet.Stream) {
	p := network.Protocol(s.Protocol())
	handler := h.handler(p)
	if handler == nil {
		// Removed after the stream was negotiated, or the host is closing:
		// answer the way libp2p answers an unsupported protocol.
		_ = s.ResetWithError(lpnet.StreamProtocolNegotiationFailed)
		return
	}
	r := bufio.NewReader(s)
	req, err := readFrame(r)
	if err != nil {
		_ = s.ResetWithError(lpnet.StreamProtocolViolation)
		return
	}

	ctx, cancel := context.WithCancel(h.ctx)
	defer cancel()
	go func() {
		// Returns when the requester closes the stream after reading the
		// response, resets it or disconnects, or when serve closes it.
		_, _ = r.ReadByte()
		cancel()
	}()

	from := network.PeerID(s.Conn().RemotePeer().String())
	resp, herr := h.invoke(ctx, p, handler, from, req)
	if h.ctx.Err() != nil {
		// The host is closing: the requester must see the peer go away
		// (ErrUnreachable), not the handler's reaction to the shutdown.
		_ = s.Reset()
		return
	}
	if err := writeResponse(s, resp, herr); err != nil {
		_ = s.Reset()
		return
	}
	_ = s.Close()
}

// invoke calls handler, turning a panic into an error so that one faulty
// request cannot take the peer down.
func (h *Host) invoke(ctx context.Context, p network.Protocol, handler network.Handler, from network.PeerID, req []byte) (resp []byte, err error) {
	defer func() {
		if r := recover(); r != nil {
			h.log.Error("p2p: handler panicked", "protocol", p, "from", from, "panic", r, "stack", string(debug.Stack()))
			resp, err = nil, fmt.Errorf("handler panic: %v", r)
		}
	}()
	return handler(ctx, from, req)
}

func writeResponse(w io.Writer, resp []byte, herr error) error {
	switch {
	case herr != nil:
		return writeFrame(w, []byte{statusError}, []byte(herr.Error()))
	case len(resp) > network.MaxMessageSize:
		_, err := w.Write(binary.AppendUvarint([]byte{statusOK}, uint64(len(resp))))
		return err
	default:
		return writeFrame(w, []byte{statusOK}, resp)
	}
}

// writeFrame writes header ‖ uvarint(len(payload)) ‖ payload in one write.
func writeFrame(w io.Writer, header, payload []byte) error {
	buf := binary.AppendUvarint(header, uint64(len(payload)))
	_, err := w.Write(append(buf, payload...))
	return err
}

// readFrame reads uvarint(len) ‖ payload, refusing lengths above
// network.MaxMessageSize before allocating.
func readFrame(r *bufio.Reader) ([]byte, error) {
	n, err := binary.ReadUvarint(r)
	if err != nil {
		return nil, err
	}
	if n > network.MaxMessageSize {
		return nil, network.ErrTooLarge
	}
	buf := make([]byte, n)
	if _, err := io.ReadFull(r, buf); err != nil {
		return nil, err
	}
	return buf, nil
}
