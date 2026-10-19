// FileNest desktop: a tray app that keeps this machine's FileNest node
// running in the background and shows the node's own web UI in a window
// (docs/APP_PLAN.md, U5). Adding and searching happen in the node; the
// window is the node's web UI, so the interface evolves without this shell
// and the shell without the node.

"use strict";

const path = require("node:path");
const { app, BrowserWindow, Menu, Notification, Tray, dialog, nativeImage, shell } = require("electron");
const { Supervisor, CommandError, resolveBinary, lastLine, invitationIn } = require("./supervisor");

// Started with --background (at login): run the node, show only the tray.
const background = process.argv.includes("--background");
// How often the tray checks whether the node still runs.
const REFRESH_MS = 10_000;
const ICON = path.join(__dirname, "..", "assets", "icon.png");
const TRAY_ICON = path.join(__dirname, "..", "assets", "tray.png");
// Login items start the app with these arguments; unpackaged (npm start),
// Electron also needs the app's directory.
const LOGIN_ARGS = app.isPackaged ? ["--background"] : [app.getAppPath(), "--background"];

let supervisor;
let tray;
let win = null;
let info = null; // the last `filenest info`
let busy = ""; // what the app is doing, shown in the tray
let quitting = false;
// An invitation macOS opened the app with before it was ready.
let openedInvitation = "";

if (!app.requestSingleInstanceLock()) {
  app.quit();
} else {
  app.setAppUserModelId("org.filenest.desktop"); // Windows notifications
  // Opening an invitation (.fnet) while the app runs joins its network.
  app.on("second-instance", (_e, argv) => {
    const invitation = invitationIn(argv);
    if (invitation) bringUp({ show: true, invitation });
    else openWindow();
  });
  app.on("open-file", (e, file) => {
    e.preventDefault();
    if (app.isReady()) bringUp({ show: true, invitation: file });
    else openedInvitation = file;
  });
  // The app lives in the tray: closing the last window does not quit it.
  app.on("window-all-closed", () => {});
  app.on("before-quit", () => {
    quitting = true;
  });
  app.whenReady().then(main);
}

async function main() {
  supervisor = new Supervisor({ binary: resolveBinary({ resourcesPath: process.resourcesPath }) });
  tray = new Tray(nativeImage.createFromPath(TRAY_ICON));
  tray.setToolTip("FileNest");
  tray.on("click", () => openWindow());
  Menu.setApplicationMenu(appMenu());
  updateTray();
  await bringUp({ show: !background, invitation: openedInvitation || invitationIn(process.argv.slice(1)) });
  setInterval(refresh, REFRESH_MS);
}

// bringUp joins the network of invitation, if given, or asks for an
// invitation if this machine has joined none; starts the node if it is not
// running; and opens the window if show. Joining the network already joined
// updates its addresses (`filenest join`).
async function bringUp({ show, invitation = "" }) {
  if (busy) return;
  try {
    info = await supervisor.info();
    if (invitation || !info.joined) {
      const bundle = invitation || (await chooseInvitation());
      if (!bundle) return;
      setBusy("Joining the network…");
      info = await supervisor.join(bundle);
      notify("FileNest", `Joined the network "${info.network}".`);
    }
    if (!info.running) {
      setBusy("Starting the node…");
      info = await supervisor.start();
    }
    if (show) openWindow();
  } catch (err) {
    dialog.showErrorBox("FileNest could not start its node", err.message);
  } finally {
    setBusy("");
  }
}

async function chooseInvitation() {
  const res = await dialog.showOpenDialog({
    title: "Join a FileNest network: choose the invitation (.fnet) you were given",
    filters: [{ name: "FileNest invitation", extensions: ["fnet"] }],
    properties: ["openFile"],
  });
  return res.canceled ? "" : res.filePaths[0];
}

async function refresh() {
  if (busy) return;
  try {
    info = await supervisor.info();
  } catch {
    info = null;
  }
  updateTray();
}

function setBusy(what) {
  busy = what;
  updateTray();
}

// openWindow shows the node's web UI, starting the node first if needed.
function openWindow() {
  if (!info || !info.running) {
    bringUp({ show: true });
    return;
  }
  if (win) {
    win.show();
    win.focus();
    return;
  }
  const origin = new URL(info.uiURL).origin;
  win = new BrowserWindow({
    width: 1180,
    height: 800,
    minWidth: 420,
    minHeight: 360,
    title: "FileNest",
    icon: ICON,
    show: false,
    autoHideMenuBar: true,
    webPreferences: { contextIsolation: true, sandbox: true, nodeIntegration: false },
  });
  win.on("close", (e) => {
    if (!quitting) {
      e.preventDefault(); // keep running in the tray
      win.hide();
    }
  });
  win.on("closed", () => {
    win = null;
  });
  win.once("ready-to-show", () => win.show());
  // Files opened from search results stay in the app; links elsewhere open
  // in the person's browser.
  win.webContents.setWindowOpenHandler(({ url }) => {
    if (sameOrigin(url, origin)) return { action: "allow" };
    openExternal(url);
    return { action: "deny" };
  });
  win.webContents.on("will-navigate", (e, url) => {
    if (!sameOrigin(url, origin)) {
      e.preventDefault();
      openExternal(url);
    }
  });
  win.loadURL(info.uiURL);
}

function sameOrigin(url, origin) {
  try {
    return new URL(url).origin === origin;
  } catch {
    return false;
  }
}

function openExternal(url) {
  if (/^https?:\/\//i.test(url)) shell.openExternal(url);
}

// addFromDialog lets the person pick files or folders and adds them
// through the node (`filenest add`), reporting the outcome.
async function addFromDialog(properties) {
  const res = await dialog.showOpenDialog({ title: "Add to FileNest", properties: [...properties, "multiSelections"] });
  if (res.canceled || res.filePaths.length === 0) return;
  const what = res.filePaths.length === 1 ? path.basename(res.filePaths[0]) : `${res.filePaths.length} items`;
  notify("Adding to FileNest", `${what}…`);
  try {
    notify("Added to FileNest", await supervisor.add(res.filePaths));
  } catch (err) {
    const summary = err instanceof CommandError ? lastLine(err.stdout) : "";
    notify("Some files were not added", [summary, err.message].filter(Boolean).join("\n"));
  }
}

function notify(title, body) {
  if (Notification.isSupported()) new Notification({ title, body, icon: ICON }).show();
}

async function stopNode() {
  setBusy("Stopping the node…");
  try {
    info = await supervisor.stop();
  } catch (err) {
    dialog.showErrorBox("FileNest could not stop its node", err.message);
  } finally {
    setBusy("");
  }
}

function openLogs() {
  if (info) shell.openPath(path.dirname(info.logFile));
}

// quit stops the node if this app started it (a node started from a
// terminal or a service manager keeps running), then quits.
async function quit() {
  quitting = true;
  try {
    const current = await supervisor.info();
    if (supervisor.startedHere(current)) {
      setBusy("Stopping the node…");
      await supervisor.stop();
    }
  } catch {
    // the node is already gone, or cannot be asked: quit anyway
  }
  app.quit();
}

function status() {
  if (busy) return busy;
  if (!info) return "Checking the node…";
  if (!info.joined) return "Not joined to a network";
  return info.running ? `Node running · ${info.network}` : "Node stopped";
}

function updateTray() {
  if (!tray) return;
  const running = Boolean(info && info.running);
  const loginItem = app.getLoginItemSettings({ args: LOGIN_ARGS });
  tray.setToolTip(`FileNest · ${status()}`);
  tray.setContextMenu(
    Menu.buildFromTemplate([
      { label: "Open FileNest", click: () => openWindow() },
      { type: "separator" },
      { label: "Add files…", enabled: running, click: () => addFromDialog(["openFile"]) },
      { label: "Add a folder…", enabled: running, click: () => addFromDialog(["openDirectory"]) },
      { type: "separator" },
      { label: status(), enabled: false },
      running
        ? { label: "Stop the node", enabled: !busy, click: stopNode }
        : { label: "Start the node", enabled: !busy, click: () => bringUp({ show: false }) },
      { label: "Open the logs folder", enabled: Boolean(info), click: openLogs },
      {
        label: "Start FileNest when I log in",
        type: "checkbox",
        checked: loginItem.openAtLogin,
        click: (item) => app.setLoginItemSettings({ openAtLogin: item.checked, args: LOGIN_ARGS }),
      },
      { type: "separator" },
      { label: "Quit FileNest", click: quit },
    ]),
  );
}

function appMenu() {
  return Menu.buildFromTemplate([
    {
      label: "File",
      submenu: [
        { label: "Add files…", accelerator: "CmdOrCtrl+O", click: () => addFromDialog(["openFile"]) },
        { label: "Add a folder…", accelerator: "CmdOrCtrl+Shift+O", click: () => addFromDialog(["openDirectory"]) },
        { type: "separator" },
        { label: "Close window", role: "close" },
        { label: "Quit FileNest", accelerator: "CmdOrCtrl+Q", click: quit },
      ],
    },
    {
      label: "View",
      submenu: [
        { role: "reload" },
        { role: "toggleDevTools" },
        { type: "separator" },
        { role: "resetZoom" },
        { role: "zoomIn" },
        { role: "zoomOut" },
        { type: "separator" },
        { role: "togglefullscreen" },
      ],
    },
    { label: "Help", submenu: [{ label: "Open the logs folder", click: openLogs }] },
  ]);
}
