package overlay

import (
	"encoding/hex"
	"log/slog"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/network"
)

// Protocol tracing (Config.Trace) emits the events of docs/TRACING.md where
// they happen. Every emission sits behind a nil check of the trace logger,
// so with tracing disabled no attribute is computed and no record is built;
// emissions also stay outside node locks and add no network traffic.

// newTrace returns the logger trace events go to: base with the local peer
// ID attached to every record, or nil when tracing is disabled.
func newTrace(base *slog.Logger, self network.PeerID) *slog.Logger {
	if base == nil {
		return nil
	}
	return base.With("peer", string(self))
}

// millis returns d in milliseconds, the unit of the trace's ms attribute.
func millis(d time.Duration) float64 {
	return float64(d) / float64(time.Millisecond)
}

// String returns the ID in lowercase hex, as trace records carry it.
func (id queryID) String() string {
	return hex.EncodeToString(id[:])
}
