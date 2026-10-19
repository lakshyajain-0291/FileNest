"use strict";

const assert = require("node:assert/strict");
const { EventEmitter } = require("node:events");
const childProcess = require("node:child_process");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const test = require("node:test");

const { Supervisor, CommandError, resolveBinary, lastLine, invitationIn } = require("../src/supervisor");

// fakeCli emulates `filenest` for the supervisor: state.info is what
// `info --json` prints; handlers maps other commands to their outcome.
function fakeCli(state, handlers = {}) {
  const calls = [];
  const execFile = (binary, args, _opts, cb) => {
    calls.push(args);
    setImmediate(() => {
      if (args[0] === "info") return cb(null, JSON.stringify(state.info), "");
      const h = handlers[args[0]];
      if (!h) return cb(Object.assign(new Error("unexpected"), { code: 2 }), "", `filenest: unexpected ${args[0]}`);
      const { code = 0, stdout = "", stderr = "" } = h(args) || {};
      cb(code ? Object.assign(new Error("failed"), { code }) : null, stdout, stderr);
    });
  };
  return { execFile, calls };
}

function tempHome() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "filenest-desktop-"));
  return {
    dir,
    info: (more) => ({
      version: "test",
      home: dir,
      joined: true,
      network: "lab",
      uiURL: "http://127.0.0.1:7080",
      running: false,
      pid: 0,
      logFile: path.join(dir, "logs", "filenest.log"),
      eventLog: path.join(dir, "logs", "trace.jsonl"),
      ...more,
    }),
  };
}

// fakeChild is what spawn returns.
function fakeChild(pid) {
  const child = new EventEmitter();
  child.pid = pid;
  child.unref = () => {};
  return child;
}

const fast = { pollMs: 5, startTimeoutMs: 2000, stopTimeoutMs: 2000 };

test("resolveBinary prefers FILENEST_BIN, then the packaged copy, then the repository's bin", () => {
  const exists = (p) => p.includes("exists");
  assert.equal(resolveBinary({ env: { FILENEST_BIN: "/x/exists/filenest" }, exists }), "/x/exists/filenest");
  assert.equal(
    resolveBinary({ env: {}, resourcesPath: "/app/exists", platform: "win32", exists }),
    path.join("/app/exists", "bin", "filenest.exe"),
  );
  assert.equal(
    resolveBinary({ env: {}, platform: "linux", exists: (p) => p.endsWith(path.join("bin", "filenest")) }),
    path.join(__dirname, "..", "..", "bin", "filenest"),
  );
  assert.equal(resolveBinary({ env: {}, platform: "linux", exists: () => false }), "filenest");
});

test("info parses filenest info --json", async () => {
  const home = tempHome();
  const state = { info: home.info({ running: true, pid: 7 }) };
  const sup = new Supervisor({ binary: "filenest", execFile: fakeCli(state).execFile });
  assert.deepEqual(await sup.info(), state.info);
});

test("start runs the node detached and waits until it answers", async () => {
  const home = tempHome();
  const state = { info: home.info() };
  const cli = fakeCli(state);
  let spawned;
  const spawn = (binary, args, opts) => {
    spawned = { binary, args, opts };
    setTimeout(() => {
      state.info = home.info({ running: true, pid: 4321 });
    }, 20);
    return fakeChild(4321);
  };
  const sup = new Supervisor({ binary: "/bin/filenest", execFile: cli.execFile, spawn, ...fast });
  const info = await sup.start();
  assert.equal(info.running, true);
  assert.deepEqual(spawned.args, ["start", "--no-browser"]);
  assert.equal(spawned.opts.detached, true);
  assert.equal(sup.startedHere(info), true);
  assert.ok(fs.existsSync(path.join(home.dir, "logs", "start-output.log")));
});

test("start does nothing when the node already runs, and startedHere is false for it", async () => {
  const home = tempHome();
  const state = { info: home.info({ running: true, pid: 99 }) };
  const sup = new Supervisor({
    binary: "filenest",
    execFile: fakeCli(state).execFile,
    spawn: () => assert.fail("spawned a second node"),
    ...fast,
  });
  const info = await sup.start();
  assert.equal(sup.startedHere(info), false);
});

test("start reports what the node said when it exits while starting", async () => {
  const home = tempHome();
  const state = { info: home.info() };
  const spawn = (_binary, _args, opts) => {
    fs.writeSync(opts.stdio[2], "filenest: port 7080 is in use: choose another with --ui-port\n");
    const child = fakeChild(55);
    setTimeout(() => child.emit("exit", 1), 10);
    return child;
  };
  const sup = new Supervisor({ binary: "filenest", execFile: fakeCli(state).execFile, spawn, ...fast });
  await assert.rejects(sup.start(), /the node stopped while starting: port 7080 is in use/);
  assert.equal(sup.startedPid, 0);
});

test("start refuses before joining a network", async () => {
  const home = tempHome();
  const state = { info: home.info({ joined: false }) };
  const sup = new Supervisor({ binary: "filenest", execFile: fakeCli(state).execFile, ...fast });
  await assert.rejects(sup.start(), /not joined/);
});

test("stop asks the node to shut down with filenest stop", async () => {
  const home = tempHome();
  const state = { info: home.info({ running: true, pid: 4321 }) };
  const cli = fakeCli(state, {
    stop: () => {
      state.info = home.info();
      return { stdout: "Stopping FileNest...\nStopped.\n" };
    },
  });
  const sup = new Supervisor({ binary: "filenest", execFile: cli.execFile, ...fast });
  sup.startedPid = 4321;
  const info = await sup.stop();
  assert.equal(info.running, false);
  assert.equal(sup.startedPid, 0);
  assert.deepEqual(cli.calls.map((args) => args[0]), ["info", "stop", "info"]);
});

test("stop does nothing when the node is not running", async () => {
  const state = { info: tempHome().info() };
  const cli = fakeCli(state);
  const sup = new Supervisor({ binary: "filenest", execFile: cli.execFile, ...fast });
  assert.equal((await sup.stop()).running, false);
  assert.deepEqual(cli.calls, [["info", "--json"]]);
});

// An older filenest has no stop command; a node that hangs makes it fail.
test("stop ends the node's process when filenest stop fails, and waits until it no longer answers", async () => {
  const home = tempHome();
  const proc = childProcess.spawn(process.execPath, ["-e", "setInterval(() => {}, 1000)"], { stdio: "ignore" });
  const exited = new Promise((resolve) => proc.on("exit", resolve));
  let alive = true;
  exited.then(() => {
    alive = false;
  });
  const state = {};
  Object.defineProperty(state, "info", {
    get: () => home.info({ running: alive, pid: alive ? proc.pid : 0 }),
  });
  const cli = fakeCli(state, { stop: () => ({ code: 2, stderr: 'filenest: unknown command "stop"\n' }) });
  const sup = new Supervisor({ binary: "filenest", execFile: cli.execFile, ...fast });
  sup.startedPid = proc.pid;
  const info = await sup.stop();
  assert.equal(info.running, false);
  assert.equal(sup.startedPid, 0);
  assert.ok(cli.calls.some((args) => args[0] === "stop"));
  await exited;
});

test("stop reports why when filenest stop fails and the process is unknown", async () => {
  const state = { info: tempHome().info({ running: true, pid: 0 }) };
  const cli = fakeCli(state, { stop: () => ({ code: 1, stderr: "filenest: the node did not stop within 1m0s\n" }) });
  const sup = new Supervisor({ binary: "filenest", execFile: cli.execFile, ...fast });
  await assert.rejects(sup.stop(), /could not be stopped \(the node did not stop within 1m0s\) and its process is unknown/);
});

test("add passes the paths after -- and resolves with the summary", async () => {
  const state = { info: tempHome().info({ running: true }) };
  const cli = fakeCli(state, {
    add: () => ({ stdout: "indexed    a.txt\nduplicate  b.txt\n2 files: 1 indexed, 1 already in the network, 0 failed.\n" }),
  });
  const sup = new Supervisor({ binary: "filenest", execFile: cli.execFile });
  assert.equal(await sup.add(["-weird.txt", "dir"]), "2 files: 1 indexed, 1 already in the network, 0 failed.");
  assert.deepEqual(cli.calls.at(-1), ["add", "--", "-weird.txt", "dir"]);
});

test("a failed command rejects with what it printed", async () => {
  const state = { info: tempHome().info({ running: true }) };
  const cli = fakeCli(state, {
    add: () => ({
      code: 1,
      stdout: "failed     a.pdf  unsupported file type .pdf\n0 indexed, 0 already in the network, 1 failed.\n",
      stderr: "filenest: 1 of 1 files could not be added\n",
    }),
  });
  const sup = new Supervisor({ binary: "filenest", execFile: cli.execFile });
  await assert.rejects(sup.add(["a.pdf"]), (err) => {
    assert.ok(err instanceof CommandError);
    assert.equal(err.message, "1 of 1 files could not be added");
    assert.equal(lastLine(err.stdout), "0 indexed, 0 already in the network, 1 failed.");
    return true;
  });
});

test("a missing filenest program is named in the error", async () => {
  const execFile = (_b, _a, _o, cb) => setImmediate(() => cb(Object.assign(new Error("spawn"), { code: "ENOENT" }), "", ""));
  const sup = new Supervisor({ binary: "/nowhere/filenest", execFile });
  await assert.rejects(sup.info(), /filenest program was not found \(\/nowhere\/filenest\); set FILENEST_BIN/);
});

test("invitationIn finds an existing .fnet among the arguments", () => {
  const exists = (p) => p !== "C:\gone\old.fnet";
  assert.equal(invitationIn(["FileNest.exe", "--background"], exists), "");
  assert.equal(invitationIn(["FileNest.exe", "C:\gone\old.fnet"], exists), "");
  assert.equal(invitationIn(["FileNest.exe", "--flag", "D:\Downloads\lab-invite.FNET"], exists), "D:\Downloads\lab-invite.FNET");
});
