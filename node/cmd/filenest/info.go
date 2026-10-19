package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"time"

	"github.com/lakshyajain-0291/FileNest/node/internal/app"
)

// infoProbeTimeout bounds asking the local node whether it runs.
const infoProbeTimeout = 2 * time.Second

// setupInfo is what `filenest info` reports: this machine's FileNest setup.
// Its JSON form is the contract with programs that run FileNest, such as
// the desktop app (docs/APP_PLAN.md, U5): they never read the home
// directory themselves.
type setupInfo struct {
	Version string `json:"version"`
	Home    string `json:"home"`
	Joined  bool   `json:"joined"`
	// Network, UIURL: empty unless joined.
	Network string `json:"network"`
	UIURL   string `json:"uiURL"`
	// Running is true when the node's HTTP API at UIURL answers; PID is
	// then the process of its last start (node.json), 0 otherwise.
	Running  bool   `json:"running"`
	PID      int    `json:"pid"`
	LogFile  string `json:"logFile"`
	EventLog string `json:"eventLog"`
}

func (c *cli) info(ctx context.Context, args []string) error {
	fs := c.flagSet("info")
	asJSON := fs.Bool("json", false, "print a JSON object, for programs")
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
	out := setupInfo{Version: c.version, Home: home.Dir, LogFile: home.LogPath(), EventLog: home.TracePath()}
	cfg, err := home.LoadConfig()
	switch {
	case errors.Is(err, app.ErrNotJoined):
	case err != nil:
		return err
	default:
		out.Joined, out.Network, out.UIURL = true, cfg.Network.Name, localURL(cfg.Node.UIPort)
		if out.Running = nodeAnswers(ctx, out.UIURL); out.Running {
			if ni, err := home.LoadNodeInfo(); err == nil {
				out.PID = ni.PID
			}
		}
	}

	if *asJSON {
		enc := json.NewEncoder(c.stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(out)
	}
	w := c.stdout
	fmt.Fprintf(w, "Home       %s\n", out.Home)
	switch {
	case !out.Joined:
		fmt.Fprintln(w, "Network    none: join one with `filenest join <file.fnet>`")
	case out.Running:
		fmt.Fprintf(w, "Network    %s\n", out.Network)
		fmt.Fprintf(w, "Node       running (process %d), web UI %s\n", out.PID, out.UIURL)
	default:
		fmt.Fprintf(w, "Network    %s\n", out.Network)
		fmt.Fprintln(w, "Node       not running: start it with `filenest start`")
	}
	fmt.Fprintf(w, "Log        %s\n", out.LogFile)
	fmt.Fprintf(w, "Events     %s\n", out.EventLog)
	return nil
}

// nodeAnswers reports whether a FileNest node's HTTP API answers at uiURL.
// It asks for the library, which needs none of the node's dependencies.
func nodeAnswers(ctx context.Context, uiURL string) bool {
	ctx, cancel := context.WithTimeout(ctx, infoProbeTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, uiURL+"/api/v1/files", nil)
	if err != nil {
		return false
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return false
	}
	resp.Body.Close()
	return resp.StatusCode == http.StatusOK
}
