package main

import (
	"context"
	"fmt"
	"runtime"
	"text/tabwriter"

	"github.com/lakshyajain-0291/FileNest/node/internal/app"
	"github.com/lakshyajain-0291/FileNest/node/internal/kubo"
)

// tokens opens the home directory's token store; tokens belong to a joined
// node.
func (c *cli) tokens() (*app.TokenStore, app.Config, error) {
	home, err := c.homeDir()
	if err != nil {
		return nil, app.Config{}, err
	}
	cfg, err := home.LoadConfig()
	if err != nil {
		return nil, app.Config{}, err
	}
	store, err := app.OpenTokens(home.TokensPath())
	return store, cfg, err
}

func (c *cli) tokenCreate(_ context.Context, args []string) error {
	fs := c.flagSet("token create")
	name := fs.String("name", "", "`name` of the person or machine the token is for (required)")
	rest, err := c.parse(fs, args)
	if err != nil {
		return err
	}
	if err := expectArgs(fs, rest, 0, 0, ""); err != nil {
		return err
	}
	if err := requireFlags(fs, "name"); err != nil {
		return err
	}
	store, cfg, err := c.tokens()
	if err != nil {
		return err
	}
	token, err := store.Create(*name)
	if err != nil {
		return err
	}
	host := "<this-node>"
	if cfg.Node.PublicIP != "" {
		host = cfg.Node.PublicIP
	}
	fmt.Fprintf(c.stdout, "Created token %q. Give it to its user; it is not shown again:\n\n    %s\n\n", *name, token)
	fmt.Fprintf(c.stdout, "They enter it in the web UI at http://%s:%d, or use\n"+
		"    filenest --node http://%s:%d --token <token> search \"...\"\n", host, cfg.Node.UIPort, host, cfg.Node.UIPort)
	if !cfg.Node.ServeLAN {
		fmt.Fprintln(c.stdout, "Note: other machines reach this node only when it runs with `filenest start --serve-lan`.")
	}
	return nil
}

func (c *cli) tokenList(_ context.Context, args []string) error {
	fs := c.flagSet("token list")
	rest, err := c.parse(fs, args)
	if err != nil {
		return err
	}
	if err := expectArgs(fs, rest, 0, 0, ""); err != nil {
		return err
	}
	store, _, err := c.tokens()
	if err != nil {
		return err
	}
	list, err := store.List()
	if err != nil {
		return err
	}
	if len(list) == 0 {
		fmt.Fprintln(c.stdout, "No tokens. Create one with `filenest token create --name NAME`.")
		return nil
	}
	tw := tabwriter.NewWriter(c.stdout, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "NAME\tCREATED")
	for _, t := range list {
		fmt.Fprintf(tw, "%s\t%s\n", t.Name, t.Created.Local().Format("2006-01-02 15:04"))
	}
	return tw.Flush()
}

func (c *cli) tokenRevoke(_ context.Context, args []string) error {
	fs := c.flagSet("token revoke")
	rest, err := c.parse(fs, args)
	if err != nil {
		return err
	}
	if err := expectArgs(fs, rest, 1, 1, "the name of the token"); err != nil {
		return err
	}
	store, _, err := c.tokens()
	if err != nil {
		return err
	}
	if err := store.Revoke(rest[0]); err != nil {
		return err
	}
	fmt.Fprintf(c.stdout, "Revoked token %q; it stops working immediately.\n", rest[0])
	return nil
}

func (c *cli) printVersion(_ context.Context, args []string) error {
	fs := c.flagSet("version")
	rest, err := c.parse(fs, args)
	if err != nil {
		return err
	}
	if err := expectArgs(fs, rest, 0, 0, ""); err != nil {
		return err
	}
	fmt.Fprintf(c.stdout, "filenest %s (%s/%s, IPFS %s)\n", c.version, runtime.GOOS, runtime.GOARCH, kubo.Version)
	return nil
}
