package p2p

import (
	"go/version"
	"os"
	"regexp"
	"runtime"
	"slices"
	"testing"
	"time"
)

// raceSafeMulticastGo is the first Go release seen to run zeroconf (the
// mDNS implementation) under the race detector on Windows: with go1.26.0,
// a test binary built with -race dies of an access violation in
// internal/poll as soon as several mDNS responders and browsers run in one
// process; go1.26.8 does not. Builds without -race are unaffected.
const raceSafeMulticastGo = "go1.26.8"

// skipIfRaceBreaksMulticast skips tests that would crash the whole test
// binary (see raceSafeMulticastGo).
func skipIfRaceBreaksMulticast(t *testing.T) {
	if raceEnabled && runtime.GOOS == "windows" && version.Compare(runtime.Version(), raceSafeMulticastGo) < 0 {
		t.Skipf("%s crashes running mDNS under the race detector on Windows; use %s or later, or test without -race",
			runtime.Version(), raceSafeMulticastGo)
	}
}

func TestMDNSServiceType(t *testing.T) {
	valid := regexp.MustCompile(`^_[a-z0-9-]{1,15}\._udp$`)
	names := []string{"lab", "Lab", "physics lab — 2nd floor", ""}
	seen := map[string]bool{}
	for _, name := range names {
		typ := mdnsServiceType(name)
		if !valid.MatchString(typ) {
			t.Errorf("mdnsServiceType(%q) = %q, not a valid DNS-SD service type", name, typ)
		}
		if seen[typ] {
			t.Errorf("mdnsServiceType(%q) = %q, same as another name's", name, typ)
		}
		seen[typ] = true
		if again := mdnsServiceType(name); again != typ {
			t.Errorf("mdnsServiceType(%q) is not deterministic: %q, %q", name, typ, again)
		}
	}
}

// connectedTo reports whether h has a connection to other.
func connectedTo(h, other *Host) bool {
	return slices.Contains(h.Peers(), other.Self())
}

// Hosts announcing the same mDNS service find and connect to each other
// without bootstrap peers, and join each other's routing table; a host
// announcing another service stays apart.
//
// Opt-in (FILENEST_TEST_MDNS=1): mDNS listens on every multicast interface,
// which makes Windows Defender Firewall prompt for each new test binary.
func TestMDNSDiscovery(t *testing.T) {
	if os.Getenv("FILENEST_TEST_MDNS") != "1" {
		t.Skip("mDNS uses the machine's network interfaces (on Windows, a firewall prompt); set FILENEST_TEST_MDNS=1 to run it")
	}
	skipIfRaceBreaksMulticast(t)
	service := "mdns-test-" + time.Now().Format("150405.000000000")
	other := newHost(t, Config{MDNSService: service + "-other"})
	a := newHost(t, Config{MDNSService: service})
	b := newHost(t, Config{MDNSService: service})
	if a.mdns == nil || b.mdns == nil || other.mdns == nil {
		t.Skip("mDNS could not start: this machine has no usable multicast interface")
	}

	awaitCondition(t, "the hosts with the same service connect", func() bool {
		return connectedTo(a, b) && connectedTo(b, a)
	})
	awaitRoutingTables(t, []*Host{a, b})
	b.Handle(protoEcho, echo)
	if got, err := a.Request(ctxTimeout(t, 10*time.Second), b.Self(), protoEcho, []byte("hi")); err != nil || string(got) != "hi" {
		t.Fatalf("Request to a peer found over mDNS: %q, %v", got, err)
	}

	// Announcements repeat; give the other host time to (wrongly) act on
	// them.
	time.Sleep(3 * time.Second)
	for _, h := range []*Host{a, b} {
		if connectedTo(other, h) || connectedTo(h, other) {
			t.Fatalf("host of another mDNS service connected to %s", h.Self())
		}
	}
	if peers := other.Peers(); len(peers) != 0 {
		t.Fatalf("host of another mDNS service has peers %v", peers)
	}
}
