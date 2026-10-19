package main

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/app/client"
)

const (
	// stopTimeout bounds waiting for the node to stop. Its own shutdown
	// is bounded by the HTTP grace period and IPFS's stop timeout
	// (internal/kubo), which this exceeds.
	stopTimeout = time.Minute
	// stopPoll is how often stop checks whether the node has stopped.
	stopPoll = 200 * time.Millisecond
)

// stop asks this machine's node (the one `filenest info` reports) to shut
// down over its HTTP API and waits until it has. On Windows this is the
// only clean way to stop a node from outside its process: there is no
// SIGTERM.
func (c *cli) stop(ctx context.Context, args []string) error {
	fs := c.flagSet("stop")
	rest, err := c.parse(fs, args)
	if err != nil {
		return err
	}
	if err := expectArgs(fs, rest, 0, 0, ""); err != nil {
		return err
	}
	if c.node != "" {
		return &usageError{command: "stop", err: errors.New("stop works on this machine's node only; " +
			"to stop a node on another machine, run `filenest stop` there")}
	}
	home, err := c.homeDir()
	if err != nil {
		return err
	}
	cfg, err := home.LoadConfig()
	if err != nil {
		return err
	}
	uiURL := localURL(cfg.Node.UIPort)
	if !nodeAnswers(ctx, uiURL) {
		fmt.Fprintln(c.stdout, "FileNest is not running.")
		return nil
	}
	cl, err := client.New(uiURL, "")
	if err != nil {
		return err
	}
	c.nodeURL = cl.URL()
	if err := cl.Stop(ctx); err != nil {
		return err
	}
	fmt.Fprintln(c.stdout, "Stopping FileNest...")
	if err := waitStopped(ctx, uiURL, nodePorts(cfg.Node), stopTimeout); err != nil {
		return fmt.Errorf("%w; its log is %s", err, home.LogPath())
	}
	fmt.Fprintln(c.stdout, "Stopped.")
	return nil
}

// waitStopped waits until the node at uiURL no longer answers and its
// ports are free. The API goes first and IPFS last, so the ports tell when
// the node is done and `filenest start` can run again.
func waitStopped(ctx context.Context, uiURL string, ports []portUse, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	for nodeAnswers(ctx, uiURL) || checkPorts(ports) != nil {
		if time.Now().After(deadline) {
			return fmt.Errorf("the node did not stop within %v", timeout)
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(stopPoll):
		}
	}
	return nil
}
