package main

import (
	"context"
	"errors"
	"fmt"
	"os"

	"github.com/lakshyajain-0291/FileNest/node/internal/app"
	"github.com/lakshyajain-0291/FileNest/node/internal/bundle"
	"github.com/lakshyajain-0291/FileNest/node/internal/config"
)

const secretWarning = "It contains the network's secret key: share it only with people who may join the network."

func (c *cli) networkCreate(_ context.Context, args []string) error {
	fs := c.flagSet("network create")
	genesisPath := fs.String("genesis", "", "genesis `file` made by the bootstrap tool (required)")
	embedder := fs.String("embedder", "", "embedding service address, `host:port` (required)")
	name := fs.String("name", "", "network `name` (required)")
	threshold := fs.Float64("default-threshold", 0.4,
		"similarity `threshold` in [-1, 1] that searches use unless given one; depends on the model")
	out := fs.String("out", "", "bundle `file` to write (default NAME.fnet)")
	rest, err := c.parse(fs, args)
	if err != nil {
		return err
	}
	if err := expectArgs(fs, rest, 0, 0, ""); err != nil {
		return err
	}
	if err := requireFlags(fs, "genesis", "embedder", "name"); err != nil {
		return err
	}

	genesis, err := os.ReadFile(*genesisPath)
	if err != nil {
		return fmt.Errorf("read genesis: %w", err)
	}
	if _, err := config.Parse(genesis, config.Local{}); err != nil {
		return fmt.Errorf("%s: %w", *genesisPath, err)
	}
	b, err := bundle.Create(*name, genesis, *embedder, *threshold)
	if err != nil {
		return err
	}
	path := *out
	if path == "" {
		path = *name + bundle.Extension
	}
	// Replacing a bundle would replace the network's key: the old network
	// would become unreachable for anyone who joins with the new file.
	if _, err := os.Stat(path); err == nil {
		return fmt.Errorf("%s already exists: choose another file with --out", path)
	}
	if err := b.Save(path); err != nil {
		return err
	}
	fmt.Fprintf(c.stdout, "Created network %q in %s.\n%s\n\n", b.Name, path, secretWarning)
	fmt.Fprintf(c.stdout, "Next, on the server that will run the network:\n"+
		"  filenest join %s\n"+
		"  filenest start --headless --public <server-ip> --relay-service --serve-lan\n"+
		"  filenest network invite --out %s-invite%s\n", path, b.Name, bundle.Extension)
	return nil
}

func (c *cli) networkInvite(_ context.Context, args []string) error {
	fs := c.flagSet("network invite")
	out := fs.String("out", "", "bundle `file` to write (default NAME-invite.fnet)")
	rest, err := c.parse(fs, args)
	if err != nil {
		return err
	}
	if err := expectArgs(fs, rest, 0, 0, ""); err != nil {
		return err
	}
	home, err := c.homeDir()
	if err != nil {
		return err
	}
	cfg, err := home.LoadConfig()
	if err != nil {
		return err
	}
	info, err := home.LoadNodeInfo()
	if err != nil {
		return err
	}
	invite, err := app.Invite(cfg.Network, info)
	if err != nil {
		return err
	}
	path := *out
	if path == "" {
		path = cfg.Network.Name + "-invite" + bundle.Extension
	}
	if err := invite.Save(path); err != nil {
		return err
	}
	fmt.Fprintf(c.stdout, "Wrote %s with the addresses of this node (started %s): %d bootstrap, %d relay "+
		"and %d IPFS addresses in all.\n%s\n\nOthers join with:\n  filenest join %s\n",
		path, info.Started.Local().Format("2006-01-02 15:04"), len(invite.Bootstrap), len(invite.Relays),
		len(invite.IPFS.Bootstrap), secretWarning, path)
	return nil
}

func (c *cli) join(_ context.Context, args []string) error {
	fs := c.flagSet("join")
	rest, err := c.parse(fs, args)
	if err != nil {
		return err
	}
	if err := expectArgs(fs, rest, 1, 1, "the network bundle (FILE.fnet)"); err != nil {
		return err
	}
	b, err := bundle.Load(rest[0])
	if errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("%s: no such file", rest[0])
	}
	if err != nil {
		return err
	}
	home, err := c.homeDir()
	if err != nil {
		return err
	}
	outcome, err := home.Join(b)
	if err != nil {
		return err
	}
	switch outcome {
	case app.Joined:
		fmt.Fprintf(c.stdout, "Joined network %q (home directory %s).\n\nNext: run `filenest start`.\n", b.Name, home.Dir)
	case app.Updated:
		fmt.Fprintf(c.stdout, "Updated network %q: %d bootstrap and %d relay addresses. "+
			"Your settings and files are kept; the node uses the new addresses from its next start.\n",
			b.Name, len(b.Bootstrap), len(b.Relays))
	}
	return nil
}
