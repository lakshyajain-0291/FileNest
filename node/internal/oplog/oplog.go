// Package oplog identifies application operations in a node's event log
// (docs/TRACING.md, "Operation IDs"). An operation ID travels in a
// context.Context; Handler stamps it on every record logged with that
// context, so code that already logs with a context (the service, the
// overlay engine at the origin) needs no knowledge of operations.
package oplog

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"log/slog"
)

// Key is the attribute that carries operation IDs in log records.
const Key = "op"

// Header is the HTTP response header in which the node's API returns the
// operation ID of each request.
const Header = "X-FileNest-Op"

type ctxKey struct{}

// New returns a random operation ID: 16 lowercase hex characters.
func New() string {
	var b [8]byte
	rand.Read(b[:]) // never fails (crypto/rand)
	return hex.EncodeToString(b[:])
}

// With returns ctx carrying the operation ID id.
func With(ctx context.Context, id string) context.Context {
	return context.WithValue(ctx, ctxKey{}, id)
}

// From returns the operation ID ctx carries, or "" if it carries none.
func From(ctx context.Context) string {
	id, _ := ctx.Value(ctxKey{}).(string)
	return id
}

// Ensure returns ctx and its operation ID if it carries one, otherwise a
// context carrying a new ID: an operation started outside the HTTP API
// still gets one.
func Ensure(ctx context.Context) (context.Context, string) {
	if id := From(ctx); id != "" {
		return ctx, id
	}
	id := New()
	return With(ctx, id), id
}

// Handler returns a handler that adds the operation ID of each record's
// context, if any, as the attribute Key, then passes the record to h.
func Handler(h slog.Handler) slog.Handler { return handler{h} }

type handler struct{ next slog.Handler }

func (h handler) Enabled(ctx context.Context, level slog.Level) bool {
	return h.next.Enabled(ctx, level)
}

func (h handler) Handle(ctx context.Context, r slog.Record) error {
	if id := From(ctx); id != "" {
		r = r.Clone()
		r.AddAttrs(slog.String(Key, id))
	}
	return h.next.Handle(ctx, r)
}

func (h handler) WithAttrs(attrs []slog.Attr) slog.Handler { return handler{h.next.WithAttrs(attrs)} }

func (h handler) WithGroup(name string) slog.Handler { return handler{h.next.WithGroup(name)} }
