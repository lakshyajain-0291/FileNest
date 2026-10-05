// Library view: the files added through this node.

import { h, icon, replace } from "../dom.js";
import { api, contentURL, describe } from "../api.js";
import { absoluteTime, formatBytes, plural, relativeTime, shortId } from "../format.js";

const STATUS = { indexed: "Indexed", duplicate: "Already in network", failed: "Failed" };

export function mount(root, { navigate }) {
  const ctrl = new AbortController();
  const area = h("div", { class: "library-area", "aria-live": "polite" });
  const count = h("span", { class: "count num" });
  const refresh = h("button", { type: "button", class: "btn ghost small", onclick: load }, icon("refresh"), "Refresh");

  root.append(h("section", { class: "library-view" },
    h("header", { class: "page-head" },
      h("div", { class: "page-head-row" }, h("h1", null, "Library"), count, refresh),
      h("p", { class: "lede" }, "Files added through this node, newest first. Search finds them, and everyone else's, from the Search page.")),
    area));

  async function load() {
    replace(area, h("p", { class: "state quiet" }, "Loading the library…"));
    try {
      const { files } = await api.library(ctrl.signal);
      count.textContent = files.length ? plural(files.length, "file", "files") : "";
      if (files.length === 0) {
        replace(area, h("div", { class: "state" },
          h("h2", null, "Nothing added through this node yet"),
          h("p", null, "Files you add here are stored in IPFS and indexed so the whole network can find them."),
          h("button", { type: "button", class: "btn primary", onclick: () => navigate("/add") }, "Add files")));
        return;
      }
      replace(area, table(files));
    } catch (e) {
      if (e.name === "AbortError") return;
      const d = describe(e);
      replace(area, h("div", { class: "state error", role: "alert" },
        icon("alert"), h("h2", null, d.title), d.detail && h("p", null, d.detail),
        h("button", { type: "button", class: "btn", onclick: load }, "Try again")));
    }
  }

  load();
  return () => ctrl.abort();
}

function table(files) {
  return h("table", { class: "library" },
    h("thead", null, h("tr", null,
      h("th", { scope: "col" }, "Name"),
      h("th", { scope: "col", class: "right" }, "Size"),
      h("th", { scope: "col" }, "Added"),
      h("th", { scope: "col" }, "Status"),
      h("th", { scope: "col" }, h("span", { class: "sr-only" }, "Actions")))),
    h("tbody", null, files.map(row)));
}

function row(f) {
  const added = new Date(f.addedAt);
  return h("tr", null,
    h("td", { class: "lib-name" },
      h("a", { href: contentURL(f.cid, false), target: "_blank", rel: "noopener" }, f.name),
      h("span", { class: "mono cid", title: f.cid }, shortId(f.cid))),
    h("td", { class: "num right" }, formatBytes(f.size)),
    h("td", null, h("time", { datetime: f.addedAt, title: absoluteTime(added) }, relativeTime(added))),
    h("td", null, h("span", { class: `pill ${f.status}` }, STATUS[f.status] || f.status)),
    h("td", { class: "lib-actions" },
      h("a", { class: "btn ghost small", href: contentURL(f.cid, false), target: "_blank", rel: "noopener" }, icon("open"), "Open"),
      h("a", { class: "btn ghost small", href: contentURL(f.cid, true), download: "" }, icon("download"), "Download")));
}
