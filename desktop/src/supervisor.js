// Supervisor of the local FileNest node, through the `filenest` command
// line only (docs/APP_PLAN.md, U5): `info --json` says where things are and
// whether the node runs, `join` sets up a network, `start` runs the node in
// the background, `stop` shuts it down and `add` indexes files and folders.
// Nothing here knows the node's internals, and nothing imports Electron, so
// it is tested with plain Node.

"use strict";

const childProcess = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");

// How long start() waits for the node's HTTP API. The first start downloads
// IPFS (about 40 MB), so it is generous.
const START_TIMEOUT_MS = 120_000;
// How long stop() waits for the node to stop answering.
const STOP_TIMEOUT_MS = 20_000;
const POLL_MS = 500;

// executableName is the file name of the filenest executable on platform.
function executableName(platform) {
  return platform === "win32" ? "filenest.exe" : "filenest";
}

// resolveBinary finds the filenest executable: $FILENEST_BIN, then the one
// shipped in the app's resources (packaged app), then the repository's
// bin/ (development), then the PATH. It returns the first that exists, or
// the bare name, which the shell resolves on the PATH.
function resolveBinary({ env = process.env, resourcesPath, platform = process.platform, exists = fs.existsSync } = {}) {
  const name = executableName(platform);
  const candidates = [
    env.FILENEST_BIN,
    resourcesPath && path.join(resourcesPath, "bin", name),
    path.join(__dirname, "..", "..", "bin", name),
  ].filter(Boolean);
  return candidates.find((p) => exists(p)) || name;
}

// CommandError reports a filenest command that failed; message is what the
// command printed for people.
class CommandError extends Error {
  constructor(args, code, stdout, stderr) {
    const said = (stderr || stdout).trim().replace(/^filenest: /, "");
    super(said || `filenest ${args[0]} failed with exit code ${code}`);
    this.code = code;
    this.stdout = stdout;
    this.stderr = stderr;
  }
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

class Supervisor {
  // binary is the filenest executable. The others are for tests: the
  // child_process functions, the time between polls and the start and stop
  // timeouts.
  constructor({
    binary,
    spawn = childProcess.spawn,
    execFile = childProcess.execFile,
    pollMs = POLL_MS,
    startTimeoutMs = START_TIMEOUT_MS,
    stopTimeoutMs = STOP_TIMEOUT_MS,
  }) {
    this.binary = binary;
    this.spawn = spawn;
    this.execFile = execFile;
    this.pollMs = pollMs;
    this.startTimeoutMs = startTimeoutMs;
    this.stopTimeoutMs = stopTimeoutMs;
    // startedPid is the node this supervisor started, if it still runs:
    // quitting the app stops only that one.
    this.startedPid = 0;
  }

  // run runs `filenest ...args` and resolves with its output; a non-zero
  // exit rejects with a CommandError.
  run(args) {
    return new Promise((resolve, reject) => {
      this.execFile(this.binary, args, { windowsHide: true, maxBuffer: 16 << 20 }, (err, stdout, stderr) => {
        if (err) {
          reject(
            err.code === "ENOENT"
              ? new Error(`the filenest program was not found (${this.binary}); set FILENEST_BIN to its path`)
              : new CommandError(args, err.code, String(stdout), String(stderr)),
          );
          return;
        }
        resolve({ stdout: String(stdout), stderr: String(stderr) });
      });
    });
  }

  // info resolves with this machine's setup (`filenest info --json`).
  async info() {
    const { stdout } = await this.run(["info", "--json"]);
    return JSON.parse(stdout);
  }

  // join sets up the network of the bundle (an invitation, .fnet).
  async join(bundlePath) {
    await this.run(["join", bundlePath]);
    return this.info();
  }

  // start runs the node in the background, detached so that it outlives
  // the app, and resolves with info() once its HTTP API answers. Its
  // terminal output goes to start-output.log next to its logs, which the
  // error quotes if it exits before answering.
  async start() {
    let info = await this.info();
    if (info.running) return info;
    if (!info.joined) throw new Error("this machine has not joined a FileNest network yet");

    const outPath = path.join(path.dirname(info.logFile), "start-output.log");
    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    const out = fs.openSync(outPath, "w");
    let exited = null;
    try {
      const child = this.spawn(this.binary, ["start", "--no-browser"], {
        detached: true,
        stdio: ["ignore", out, out],
        windowsHide: true,
      });
      child.on("exit", (code) => {
        exited = code ?? -1;
      });
      child.on("error", (err) => {
        exited = err;
      });
      child.unref();
      this.startedPid = child.pid || 0;
    } finally {
      fs.closeSync(out);
    }

    const deadline = Date.now() + this.startTimeoutMs;
    while (Date.now() < deadline) {
      await sleep(this.pollMs);
      if (exited !== null) {
        this.startedPid = 0;
        const said = readTail(outPath).replace(/^filenest: /m, "");
        const why = exited instanceof Error ? exited.message : said || `exit code ${exited}`;
        throw new Error(`the node stopped while starting: ${why}`);
      }
      info = await this.info();
      if (info.running) return info;
    }
    throw new Error(`the node did not answer within ${this.startTimeoutMs / 1000} s; see ${info.logFile}`);
  }

  // stop stops the running node, whoever started it, and resolves once its
  // HTTP API no longer answers. `filenest stop` shuts it down as Ctrl+C
  // does and returns once it is gone. Only if that fails is the process
  // terminated, which on Windows ends it outright: no node.stop in its
  // event log, and its IPFS is killed with it (internal/kubo).
  async stop() {
    let info = await this.info();
    if (!info.running) return info;
    const pid = info.pid;
    try {
      await this.run(["stop"]);
    } catch (err) {
      if (!pid) throw new Error(`the node could not be stopped (${err.message}) and its process is unknown`);
      try {
        process.kill(pid, "SIGTERM");
      } catch (killErr) {
        if (killErr.code !== "ESRCH") throw killErr;
      }
    }
    const deadline = Date.now() + this.stopTimeoutMs;
    for (;;) {
      info = await this.info();
      if (!info.running) {
        if (pid === this.startedPid) this.startedPid = 0;
        return info;
      }
      if (Date.now() >= deadline) {
        throw new Error(`the node (process ${pid}) did not stop within ${this.stopTimeoutMs / 1000} s`);
      }
      await sleep(this.pollMs);
    }
  }

  // startedHere reports whether the running node is the one this
  // supervisor started.
  startedHere(info) {
    return info.running && this.startedPid !== 0 && info.pid === this.startedPid;
  }

  // add indexes files and folders through the node and resolves with the
  // command's summary line ("3 indexed, 0 already in the network, 1
  // failed."). Files that failed reject with a CommandError whose stdout has
  // a line per file.
  async add(paths) {
    const { stdout } = await this.run(["add", "--", ...paths]);
    return lastLine(stdout);
  }
}

// lastLine is the last non-empty line of text.
function lastLine(text) {
  const lines = text.split(/\r?\n/).filter((l) => l.trim() !== "");
  return lines.length ? lines[lines.length - 1].trim() : "";
}

// readTail returns the last lines of a small text file, "" if unreadable.
function readTail(file) {
  try {
    return fs.readFileSync(file, "utf8").trim().split(/\r?\n/).slice(-5).join("\n");
  } catch {
    return "";
  }
}

// invitationIn returns the network invitation (.fnet) among a command
// line's arguments, as when one is opened with the app (double-clicked, or
// passed to it), or "" if there is none.
function invitationIn(args, exists = fs.existsSync) {
  return args.find((a) => /\.fnet$/i.test(a) && exists(a)) || "";
}

module.exports = { Supervisor, CommandError, resolveBinary, executableName, lastLine, invitationIn };
