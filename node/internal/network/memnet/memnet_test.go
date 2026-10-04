package memnet_test

import (
	"testing"

	"github.com/lakshyajain-0291/FileNest/node/internal/network"
	"github.com/lakshyajain-0291/FileNest/node/internal/network/memnet"
	"github.com/lakshyajain-0291/FileNest/node/internal/network/nettest"
)

func TestConformance(t *testing.T) {
	nettest.Run(t, func(t *testing.T, n int) []network.Network {
		hub := memnet.NewHub()
		peers := make([]network.Network, n)
		for i := range peers {
			p := hub.Join()
			peers[i] = p
			t.Cleanup(func() { _ = p.Close() })
		}
		return peers
	})
}
