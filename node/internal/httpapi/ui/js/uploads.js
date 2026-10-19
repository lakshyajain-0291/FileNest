// The upload queue. It lives outside the Add files view so uploads keep
// going while the person searches or browses; files go one at a time, each
// in its own request, so every file has its own progress and outcome.

import { uploadFile, describe } from "./api.js";
import { formatBytes } from "./format.js";

// Item states: waiting → uploading → indexing → done | failed.
const items = [];
const listeners = new Set();
let running = false;
let nextId = 1;

export const maxUploadBytes = Number(document.querySelector('meta[name="filenest-max-upload"]').content) || 0;

export function uploads() {
  return items;
}

// onUpload calls fn(item) whenever an item is added or changes, and
// fn(null) when items are removed; it returns a function that stops it.
export function onUpload(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

function emit(item) {
  for (const fn of listeners) fn(item);
}

// enqueue adds uploads ({ file, path }, see folders.js) and starts
// uploading. Files over the node's size limit fail at once instead of being
// sent.
export function enqueue(added) {
  for (const { file, path } of added) {
    const item = { id: nextId++, name: path, size: file.size, file, state: "waiting", progress: 0, cid: "", status: "", error: "" };
    if (maxUploadBytes && file.size > maxUploadBytes) {
      item.state = "failed";
      item.error = `too large: files up to ${formatBytes(maxUploadBytes)} can be added`;
      item.file = null;
    }
    items.push(item);
    emit(item);
  }
  resumeUploads();
}

// clearFinished forgets the items that are done or failed.
export function clearFinished() {
  for (let i = items.length - 1; i >= 0; i--) {
    if (items[i].state === "done" || items[i].state === "failed") items.splice(i, 1);
  }
  emit(null);
}

// resumeUploads starts the queue unless it is running. The queue stops
// when the node asks for a token and resumes from the Add files view.
export async function resumeUploads() {
  if (running) return;
  running = true;
  try {
    let item;
    while ((item = items.find((i) => i.state === "waiting"))) {
      if (!(await send(item))) return;
    }
  } finally {
    running = false;
  }
}

// send uploads one item; it returns false if the queue must stop.
async function send(item) {
  item.state = "uploading";
  item.progress = 0;
  emit(item);
  try {
    const res = await uploadFile(item.file, (p) => {
      item.progress = p;
      if (p >= 1) item.state = "indexing";
      emit(item);
    });
    item.state = res.status === "failed" ? "failed" : "done";
    item.status = res.status;
    item.cid = res.cid || "";
    item.error = res.error || "";
  } catch (e) {
    if (e.code === "unauthenticated") {
      item.state = "waiting";
      emit(item);
      return false;
    }
    item.state = "failed";
    const d = describe(e);
    item.error = d.detail ? `${d.title} ${d.detail}` : d.title;
  }
  item.file = null;
  emit(item);
  return true;
}
