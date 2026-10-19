// Add files view: a drop zone and file picker, and the upload queue with
// each file's progress and outcome.

import { h, icon, replace } from "../dom.js";
import { contentURL } from "../api.js";
import { clearFinished, enqueue, maxUploadBytes, onUpload, resumeUploads, uploads } from "../uploads.js";
import { fromPicked } from "../folders.js";
import { formatBytes } from "../format.js";

export function mount(root) {
  const picker = h("input", { type: "file", multiple: true, id: "file-picker", class: "sr-only", tabindex: "-1" });
  // webkitdirectory picks a folder: every file inside it, recursively.
  const folderPicker = h("input", { type: "file", multiple: true, webkitdirectory: true, id: "folder-picker", class: "sr-only", tabindex: "-1" });
  for (const input of [picker, folderPicker]) {
    input.addEventListener("change", () => {
      enqueue(fromPicked(input.files));
      input.value = "";
    });
  }
  const choose = h("div", { class: "dropzone-actions" },
    h("button", { type: "button", class: "btn primary", onclick: () => picker.click() }, "Choose files"),
    h("button", { type: "button", class: "btn", onclick: () => folderPicker.click() }, "Choose a folder"));

  const zone = h("div", { class: "dropzone" },
    icon("upload"),
    h("p", { class: "dropzone-title" }, "Drop files or folders anywhere on this page"),
    h("p", { class: "dropzone-or" }, "or"),
    choose, picker, folderPicker,
    h("p", { class: "help" },
      maxUploadBytes ? `Up to ${formatBytes(maxUploadBytes)} per file. ` : "",
      "A folder is added with every file inside it, including its subfolders; hidden files and folders are skipped. ",
      "FileNest indexes the text inside files, such as plain text (.txt) and Markdown (.md); files it cannot read are reported and not added."));

  const list = h("ol", { class: "uploads", "aria-label": "Uploads" });
  const clear = h("button", { type: "button", class: "btn ghost small", onclick: clearFinished }, "Clear finished");
  const queueHead = h("div", { class: "section-head" }, h("h2", null, "This session"), clear);
  const rows = new Map();

  function sync(item) {
    if (item === null) {
      rows.clear();
      replace(list, uploads().map((i) => { const row = renderRow(i); rows.set(i.id, row); return row; }));
    } else {
      const row = renderRow(item);
      const old = rows.get(item.id);
      if (old) old.replaceWith(row);
      else list.append(row);
      rows.set(item.id, row);
    }
    const all = uploads();
    queueHead.hidden = list.hidden = all.length === 0;
    clear.hidden = !all.some((i) => i.state === "done" || i.state === "failed");
  }

  root.append(h("section", { class: "add-view" },
    h("header", { class: "page-head" },
      h("h1", null, "Add files"),
      h("p", { class: "lede" },
        "Files are stored in IPFS and indexed in the network, so anyone in it can find them by their contents. ",
        "A file that is already in the network is not indexed twice; this node is recorded as one more place that has it.")),
    zone, queueHead, list));

  const stop = onUpload(sync);
  sync(null);
  resumeUploads();
  return stop;
}

const OUTCOME = {
  waiting: () => "Waiting",
  uploading: (i) => `Uploading ${Math.round(i.progress * 100)}%`,
  indexing: () => "Indexing…",
};

function outcome(item) {
  if (item.state === "failed") return `Failed: ${item.error || "unknown reason"}`;
  if (item.state === "done") {
    return item.status === "duplicate"
      ? "Already in the network; this node now has it too"
      : "Indexed; searchable across the network";
  }
  return OUTCOME[item.state](item);
}

function renderRow(item) {
  const kind = item.state === "done" ? item.status : item.state;
  const bar = h("div", { class: "progress", role: "progressbar", "aria-label": `Upload of ${item.name}`, "aria-valuemin": "0", "aria-valuemax": "100" },
    h("span", { class: "progress-fill" }));
  if (item.state === "uploading") {
    bar.setAttribute("aria-valuenow", String(Math.round(item.progress * 100)));
    bar.firstChild.style.setProperty("--v", item.progress);
  }
  const active = item.state === "uploading" || item.state === "indexing";
  return h("li", { class: "upload", "data-state": kind },
    h("div", { class: "upload-line" },
      h("span", { class: "upload-name" }, item.name),
      h("span", { class: "num upload-size" }, formatBytes(item.size))),
    active && bar,
    h("div", { class: "upload-line" },
      h("span", { class: "upload-outcome" }, (item.state === "done" || item.state === "failed") && icon(item.state === "failed" ? "alert" : "check"),
        outcome(item)),
      item.cid && h("span", { class: "upload-actions" },
        h("a", { href: contentURL(item.cid, false), target: "_blank", rel: "noopener", class: "linklike" }, "Open"))));
}
