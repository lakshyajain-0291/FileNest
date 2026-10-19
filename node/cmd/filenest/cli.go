package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/url"
	"strconv"
	"strings"

	"github.com/lakshyajain-0291/FileNest/node/internal/app"
	"github.com/lakshyajain-0291/FileNest/node/internal/app/client"
)

// Environment variables read by the CLI (see also app.HomeEnv).
const (
	nodeEnv  = "FILENEST_NODE"
	tokenEnv = "FILENEST_TOKEN"
)

// env is what the CLI needs from the process; tests replace it.
type env struct {
	stdout, stderr io.Writer
	getenv         func(string) string
	openBrowser    func(url string) error
	deps           dependencies // constructors used by `start`
	version        string
	// executable is this program's path (os.Executable); `start` runs the
	// ipfs shipped next to it. nil: none is shipped.
	executable func() (string, error)
}

// cli is one invocation: the environment and the global flags.
type cli struct {
	*env
	home, node, token string

	// cmd is the command being run.
	cmd *command
	// nodeURL is the node the command talked to, for error messages.
	nodeURL string
}

// command is one CLI command.
type command struct {
	name    string // one or two words, e.g. "network create"
	args    string // synopsis of the arguments
	summary string
	detail  string
	run     func(c *cli, ctx context.Context, args []string) error
}

// commands in the order `filenest help` lists them.
var commands = []command{
	{"network create", "--genesis FILE --embedder HOST:PORT --name NAME [--default-threshold T] [--out FILE.fnet]",
		"Create a new network (done once, by its operator)",
		"Writes a network bundle (.fnet): the genesis made by the bootstrap tool, the embedding\n" +
			"service's address, the default search threshold and a new secret key for the network's\n" +
			"IPFS. The bundle is an invitation: anyone holding it can join and read the network's files.",
		(*cli).networkCreate},
	{"network invite", "[--out FILE.fnet]",
		"Write an invitation that lets others join through this node",
		"Copies this node's network bundle and adds the node's addresses (from its last start),\n" +
			"so that whoever joins with the result can reach the network through it. A node started\n" +
			"with --relay-service is also added as a relay for laptops behind firewalls.",
		(*cli).networkInvite},
	{"join", "FILE.fnet",
		"Join a network, or update this node's copy of it",
		"Sets up the home directory for the network in FILE.fnet. Joining an invite of the same\n" +
			"network again updates its addresses and keeps your settings and files. A home directory\n" +
			"belongs to one network: use --home to run a node of another network.",
		(*cli).join},
	{"start", "[--headless] [--no-browser] [--public IP] [--relay-service] [--serve-lan] [port flags]",
		"Run the node and open the web UI",
		"Starts IPFS (the one shipped with FileNest), the peer-to-peer node and the web UI, and\n" +
			"runs until Ctrl+C or `filenest stop`. Settings given here are remembered for the next\n" +
			"start; turn one off with e.g. --serve-lan=false or --public=\"\".",
		(*cli).start},
	{"stop", "",
		"Stop this machine's node",
		"Asks the node running on this machine to shut down, as Ctrl+C in its terminal does, and\n" +
			"waits until it has stopped and freed its ports, so that it can be started again at once.\n" +
			"Only the node's own machine can stop it.",
		(*cli).stop},
	{"add", "PATH...",
		"Add files and folders to the network",
		"Adds each file, and every file in each folder (recursively; hidden files and folders\n" +
			"are skipped), through the node, and prints one line per file with its outcome.",
		(*cli).add},
	{"search", "TEXT [--threshold T] [--limit N]",
		"Search the network by meaning",
		"Prints the matching files, best first, with their similarity to TEXT and a snippet.",
		(*cli).search},
	{"get", "CID [--out FILE]",
		"Download a file",
		"Saves the file with the given CID (as printed by add and search) under its name, or\n" +
			"its CID when the name is unknown.",
		(*cli).get},
	{"status", "",
		"Show the node's status",
		"Prints the node's network, peers, index and the health of IPFS and the embedding service.",
		(*cli).status},
	{"info", "[--json]",
		"Show this machine's setup: home, network, whether the node runs, logs",
		"Works whether or not the node is running. With --json it prints a JSON object, for\n" +
			"programs that run FileNest (the desktop app reads it).",
		(*cli).info},
	{"token create", "--name NAME",
		"Create an access token for a thin client",
		"People on other machines need a token to use this node (started with --serve-lan) from\n" +
			"their browser or with --token. The token is shown once.",
		(*cli).tokenCreate},
	{"token list", "", "List access tokens", "", (*cli).tokenList},
	{"token revoke", "NAME", "Revoke an access token", "", (*cli).tokenRevoke},
	{"version", "", "Print the version", "", (*cli).printVersion},
}

const globalHelp = `Global flags (before or after the command):
  --home DIR      home directory (default: %APPDATA%\FileNest on Windows, ~/.filenest
                  elsewhere; or set FILENEST_HOME)
  --node URL      node to talk to for add, search, get and status (default: this
                  machine's node; or set FILENEST_NODE)
  --token TOKEN   access token for a node on another machine (or set FILENEST_TOKEN)
`

// usageError reports a command line that does not make sense; it is printed
// with a pointer to the command's help.
type usageError struct {
	command string
	err     error
}

func (e *usageError) Error() string { return e.err.Error() }

// run executes the command line args and returns the process exit code:
// 0 on success, 1 on failure, 2 on a usage error.
func run(ctx context.Context, args []string, e *env) int {
	c := &cli{env: e}
	fs := c.flagSet("")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			c.printHelp()
			return 0
		}
		return c.fail(&usageError{err: err})
	}
	args = fs.Args()
	if len(args) == 0 || args[0] == "help" {
		if len(args) > 1 {
			if cmd, _ := lookup(args[1:]); cmd != nil {
				// The command prints its help, flags included, for -h.
				c.cmd = cmd
				return c.fail(cmd.run(c, ctx, []string{"-h"}))
			}
			return c.fail(&usageError{err: fmt.Errorf("unknown command %q", strings.Join(args[1:], " "))})
		}
		c.printHelp()
		return 0
	}
	cmd, rest := lookup(args)
	if cmd == nil {
		if subs := subcommands(args[0]); len(subs) > 0 {
			return c.fail(&usageError{err: fmt.Errorf("%s needs one of: %s", args[0], strings.Join(subs, ", "))})
		}
		return c.fail(&usageError{err: fmt.Errorf("unknown command %q", args[0])})
	}
	c.cmd = cmd
	return c.fail(cmd.run(c, ctx, rest))
}

// subcommands lists the second words of the commands starting with group
// (e.g. create and invite for network).
func subcommands(group string) []string {
	var subs []string
	for _, cmd := range commands {
		if first, second, ok := strings.Cut(cmd.name, " "); ok && first == group {
			subs = append(subs, second)
		}
	}
	return subs
}

// lookup finds the command named by the first one or two words of args.
func lookup(args []string) (*command, []string) {
	for i := range commands {
		words := strings.Fields(commands[i].name)
		if len(args) >= len(words) && strings.Join(args[:len(words)], " ") == commands[i].name {
			return &commands[i], args[len(words):]
		}
	}
	return nil, nil
}

// fail prints err for people and returns the exit code.
func (c *cli) fail(err error) int {
	if err == nil || errors.Is(err, flag.ErrHelp) {
		return 0
	}
	if ue, ok := errors.AsType[*usageError](err); ok {
		fmt.Fprintf(c.stderr, "filenest: %v\n", ue.err)
		if ue.command != "" {
			fmt.Fprintf(c.stderr, "Run `filenest help %s` for usage.\n", ue.command)
		} else {
			fmt.Fprintln(c.stderr, "Run `filenest help` for usage.")
		}
		return 2
	}
	fmt.Fprintf(c.stderr, "filenest: %s\n", c.explain(err))
	return 1
}

// explain turns errors with a known remedy into instructions.
func (c *cli) explain(err error) string {
	if errors.Is(err, app.ErrNotJoined) {
		return "not joined to a network: run `filenest join <file.fnet>` first"
	}
	if errors.Is(err, app.ErrNeverStarted) {
		return "this node has never been started: run `filenest start` first"
	}
	if se, ok := errors.AsType[*app.SwitchError](err); ok {
		return se.Error() + "\nTo run a node of the other network, give it its own home directory: " +
			"`filenest --home DIR join FILE.fnet`"
	}
	if ue, ok := errors.AsType[*client.UnreachableError](err); ok {
		if isLoopbackURL(ue.URL) {
			return fmt.Sprintf("the node at %s is not running: start it with `filenest start`", ue.URL)
		}
		return fmt.Sprintf("cannot reach the node at %s (%v): check the address, and that the node "+
			"was started with --serve-lan", ue.URL, ue.Err)
	}
	if ae, ok := errors.AsType[*client.Error](err); ok && ae.StatusCode == 401 {
		if c.resolvedToken() != "" {
			return fmt.Sprintf("the node at %s rejected the access token: ask its operator for a valid one", c.nodeURL)
		}
		return fmt.Sprintf("the node at %s needs an access token: pass --token TOKEN or set %s "+
			"(its operator creates one with `filenest token create --name NAME`)", c.nodeURL, tokenEnv)
	}
	if ae, ok := errors.AsType[*client.Error](err); ok && ae.StatusCode >= 500 && ae.Op != "" {
		return fmt.Sprintf("%v\nThe node's event log (logs/trace.jsonl) records what happened as operation %s.",
			err, ae.Op)
	}
	return err.Error()
}

func isLoopbackURL(raw string) bool {
	u, err := url.Parse(raw)
	if err != nil {
		return false
	}
	if u.Hostname() == "localhost" {
		return true
	}
	ip := net.ParseIP(u.Hostname())
	return ip != nil && ip.IsLoopback()
}

// flagSet returns a flag set for the command name ("" for the global flags
// before the command) with the global flags registered, so they may also
// follow the command.
func (c *cli) flagSet(name string) *flag.FlagSet {
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(io.Discard) // errors and help are printed by run
	fs.Usage = func() {}
	fs.StringVar(&c.home, "home", c.home, "home directory")
	fs.StringVar(&c.node, "node", c.node, "node URL")
	fs.StringVar(&c.token, "token", c.token, "access token")
	return fs
}

// parse parses a command's arguments, allowing flags after positional
// arguments (`search space shuttle --limit 5`); everything after "--" is
// positional. For -h it prints the command's help and returns flag.ErrHelp,
// which run treats as success.
func (c *cli) parse(fs *flag.FlagSet, args []string) ([]string, error) {
	var positional []string
	for {
		if err := fs.Parse(args); err != nil {
			if errors.Is(err, flag.ErrHelp) {
				c.printCommandHelp(c.cmd, fs)
				return nil, err
			}
			return nil, &usageError{command: fs.Name(), err: err}
		}
		rest := fs.Args()
		if consumed := len(args) - len(rest); consumed > 0 && args[consumed-1] == "--" {
			return append(positional, rest...), nil
		}
		if len(rest) == 0 {
			return positional, nil
		}
		positional = append(positional, rest[0])
		args = rest[1:]
	}
}

// expectArgs checks the number of positional arguments.
func expectArgs(fs *flag.FlagSet, args []string, minimum, maximum int, what string) error {
	switch {
	case len(args) < minimum:
		return &usageError{command: fs.Name(), err: fmt.Errorf("missing %s", what)}
	case maximum >= 0 && len(args) > maximum:
		return &usageError{command: fs.Name(), err: fmt.Errorf("unexpected argument %q", args[maximum])}
	}
	return nil
}

// requireFlags reports the first of the named string flags that is empty.
func requireFlags(fs *flag.FlagSet, names ...string) error {
	for _, name := range names {
		if fs.Lookup(name).Value.String() == "" {
			return &usageError{command: fs.Name(), err: fmt.Errorf("--%s is required", name)}
		}
	}
	return nil
}

// homeDir resolves the home directory from --home, FILENEST_HOME or the
// default.
func (c *cli) homeDir() (app.Home, error) {
	return app.ResolveHome(c.home, c.getenv)
}

func (c *cli) resolvedToken() string {
	if c.token != "" {
		return c.token
	}
	return c.getenv(tokenEnv)
}

// client returns a client of the node chosen by --node, FILENEST_NODE or
// this machine's node (its web UI port from config.json).
func (c *cli) client() (*client.Client, error) {
	u := c.node
	if u == "" {
		u = c.getenv(nodeEnv)
	}
	if u == "" {
		home, err := c.homeDir()
		if err != nil {
			return nil, err
		}
		cfg, err := home.LoadConfig()
		if errors.Is(err, app.ErrNotJoined) {
			return nil, errors.New("not joined to a network: run `filenest join <file.fnet>`, " +
				"or use a node on another machine with --node URL")
		}
		if err != nil {
			return nil, err
		}
		u = localURL(cfg.Node.UIPort)
	}
	cl, err := client.New(u, c.resolvedToken())
	if err != nil {
		return nil, err
	}
	c.nodeURL = cl.URL()
	return cl, nil
}

// localURL is the loopback URL of the web UI and HTTP API on port.
func localURL(port int) string {
	return "http://" + net.JoinHostPort("127.0.0.1", strconv.Itoa(port))
}

func (c *cli) printHelp() {
	w := c.stdout
	fmt.Fprintln(w, "FileNest: search files by meaning across a peer-to-peer network.")
	fmt.Fprintln(w)
	fmt.Fprintln(w, "Usage: filenest [global flags] <command> [arguments]")
	fmt.Fprintln(w)
	fmt.Fprintln(w, "Commands:")
	for _, cmd := range commands {
		fmt.Fprintf(w, "  %-16s %s\n", cmd.name, cmd.summary)
	}
	fmt.Fprintln(w)
	fmt.Fprint(w, globalHelp)
	fmt.Fprintln(w)
	fmt.Fprintln(w, "Getting started:")
	fmt.Fprintln(w, "  filenest join lab-invite.fnet     join the network you were invited to")
	fmt.Fprintln(w, "  filenest start                    run your node; the web UI opens in your browser")
	fmt.Fprintln(w, "  filenest add Documents/notes      add files")
	fmt.Fprintln(w, `  filenest search "space shuttle"   search`)
	fmt.Fprintln(w)
	fmt.Fprintln(w, "Run `filenest help <command>` for a command's flags.")
}

// printCommandHelp prints cmd's help with the flags declared in fs.
func (c *cli) printCommandHelp(cmd *command, fs *flag.FlagSet) {
	w := c.stdout
	fmt.Fprintf(w, "Usage: filenest %s %s\n\n%s.\n", cmd.name, cmd.args, cmd.summary)
	if cmd.detail != "" {
		fmt.Fprintf(w, "\n%s\n", cmd.detail)
	}
	var lines []string
	fs.VisitAll(func(f *flag.Flag) {
		if f.Name == "home" || f.Name == "node" || f.Name == "token" {
			return
		}
		kind, usage := flag.UnquoteUsage(f)
		head := "--" + f.Name
		if kind != "" {
			head += " " + strings.ToUpper(kind)
		}
		if f.DefValue != "" && f.DefValue != "false" && f.DefValue != "0" {
			usage += " (default " + f.DefValue + ")"
		}
		lines = append(lines, fmt.Sprintf("  %-22s %s", head, usage))
	})
	if len(lines) > 0 {
		fmt.Fprintf(w, "\nFlags:\n%s\n", strings.Join(lines, "\n"))
	}
	fmt.Fprintf(w, "\n%s", globalHelp)
}
