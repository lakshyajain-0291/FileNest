// FileNest web UI: routing between the views, the header's node status,
// keyboard shortcuts, file drops anywhere, and the token screen that takes
// over when the node answers 401.

import { UNAUTHORIZED, getToken, forgetToken } from "./api.js";
import { onStatus, refreshStatus, healthy } from "./status.js";
import { enqueue } from "./uploads.js";
import { fromDrop } from "./folders.js";
import { plural } from "./format.js";
import * as searchView from "./views/search.js";
import * as addView from "./views/add.js";
import * as libraryView from "./views/library.js";
import * as networkView from "./views/network.js";
import * as tokenView from "./views/token.js";

const ROUTES = {
  "/": { name: "search", title: "Search", view: searchView },
  "/add": { name: "add", title: "Add files", view: addView },
  "/library": { name: "library", title: "Library", view: libraryView },
  "/network": { name: "network", title: "Network", view: networkView },
};
const STATUS_EVERY_MS = 15000;

const main = document.getElementById("main");
const forgetButton = document.getElementById("forget");
let unmount = null;
let locked = false;

function show(view, ctx) {
  if (unmount) unmount();
  main.replaceChildren();
  unmount = view.mount(main, ctx) || null;
}

function route() {
  if (locked) return;
  const r = ROUTES[location.pathname] || ROUTES["/"];
  document.body.dataset.view = r.name;
  document.title = r.name === "search" ? "FileNest" : `${r.title} · FileNest`;
  for (const a of document.querySelectorAll(".nav a")) {
    if (a.dataset.view === r.name) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  show(r.view, { navigate });
}

function navigate(url) {
  history.pushState(null, "", url);
  route();
  window.scrollTo(0, 0);
  main.focus({ preventScroll: true });
}

document.addEventListener("click", (e) => {
  const a = e.target.closest("a[data-nav]");
  if (!a || e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
  e.preventDefault();
  navigate(a.getAttribute("href"));
});
window.addEventListener("popstate", route);

// "/" focuses the search box from anywhere but a text field.
document.addEventListener("keydown", (e) => {
  if (e.key !== "/" || e.ctrlKey || e.metaKey || e.altKey || locked) return;
  if (e.target instanceof Element && e.target.closest("input, textarea, select, [contenteditable]")) return;
  e.preventDefault();
  if (location.pathname !== "/") navigate("/");
  document.getElementById("q").focus();
});

// Files and folders dropped on any page are added; the Add files page shows
// progress.
const hasFiles = (e) => e.dataTransfer && Array.from(e.dataTransfer.types).includes("Files");
window.addEventListener("dragover", (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  document.body.classList.add("dragging");
});
window.addEventListener("dragleave", (e) => {
  if (!e.relatedTarget) document.body.classList.remove("dragging");
});
window.addEventListener("drop", (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  document.body.classList.remove("dragging");
  if (locked) return;
  const dropped = fromDrop(e.dataTransfer); // reads the drop before the handler returns
  if (location.pathname !== "/add") navigate("/add");
  dropped.then(enqueue);
});

// Token screen.
window.addEventListener(UNAUTHORIZED, () => {
  if (locked) return;
  locked = true;
  document.body.dataset.view = "token";
  document.title = "Access token · FileNest";
  setPulse("pending", "Locked");
  for (const a of document.querySelectorAll(".nav a")) a.removeAttribute("aria-current");
  show(tokenView, { onDone: unlock });
  syncForget();
});

function unlock() {
  locked = false;
  syncForget();
  route();
  pollStatus();
}

function syncForget() {
  forgetButton.hidden = !getToken();
}

forgetButton.addEventListener("click", () => {
  forgetToken();
  syncForget();
  pollStatus();
});

// Header status: network name and peer count, polled while visible.
const pulse = document.getElementById("pulse");
const pulseText = document.getElementById("pulse-text");
const netName = document.getElementById("netname");

function setPulse(state, text) {
  pulse.dataset.state = state;
  pulseText.textContent = text;
}

onStatus((s) => {
  const ok = healthy(s);
  setPulse(ok ? "ok" : "warn", ok ? plural(s.connectedPeers, "peer", "peers") : "Needs attention");
  pulse.title = ok ? "Connected peers. Open the Network page for details." : "A service this node needs is not working.";
  netName.textContent = s.network;
  netName.hidden = !s.network;
});

async function pollStatus() {
  try {
    await refreshStatus();
  } catch (e) {
    if (e.code === "offline") setPulse("down", "Node unreachable");
    else if (e.code !== "unauthenticated") setPulse("warn", "Status unknown");
  }
}

setInterval(() => {
  if (!document.hidden && !locked) pollStatus();
}, STATUS_EVERY_MS);
document.addEventListener("visibilitychange", () => {
  if (!document.hidden && !locked) pollStatus();
});

const version = document.querySelector('meta[name="filenest-version"]').content;
document.getElementById("version").textContent = version;
syncForget();
route();
pollStatus();
