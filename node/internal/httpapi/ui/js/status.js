// The node's latest status, shared by the header and the views so that
// only one request polls it.

import { api } from "./api.js";

let latest = null;
const listeners = new Set();

export function latestStatus() {
  return latest;
}

// onStatus calls fn with every new status (and the current one, if any);
// it returns a function that stops the calls.
export function onStatus(fn) {
  listeners.add(fn);
  if (latest) fn(latest);
  return () => listeners.delete(fn);
}

// refreshStatus fetches the status and tells the listeners. Errors reach
// the caller; listeners keep the last good status.
export async function refreshStatus() {
  const s = await api.status();
  latest = s;
  for (const fn of listeners) fn(s);
  return s;
}

// healthy reports whether everything this node depends on answers.
export function healthy(s) {
  return s.health.embedder === "ok" && s.health.ipfs === "ok";
}
