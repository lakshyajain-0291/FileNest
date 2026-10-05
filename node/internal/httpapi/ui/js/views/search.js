// Search view: the search box, the threshold control and ranked results
// whose text snippets load as they scroll into view.

import { h, icon, replace } from "../dom.js";
import { api, contentURL, describe } from "../api.js";
import { latestStatus, onStatus } from "../status.js";
import { formatBytes, formatDuration, formatSimilarity, formatThreshold, plural, shortId } from "../format.js";

// The UI asks for this many hits; the API's own default is 20.
const LIMIT = 50;

// Results by URL query, so Back and Forward show them without searching
// again; a submitted search always asks the network.
const recent = new Map();
const RECENT_MAX = 20;

// Previews by CID (promises), shared by every search in this page.
const previews = new Map();

export function mount(root) {
  const params = new URLSearchParams(location.search);
  let override = parseThreshold(params.get("t"));
  let searchCtrl = null;
  const pageCtrl = new AbortController();

  const input = h("input", {
    id: "q", type: "search", name: "q", value: params.get("q") || "",
    placeholder: "Describe what you are looking for", autocomplete: "off", spellcheck: "false", enterkeyhint: "search",
  });
  const form = h("form", { class: "searchbar", role: "search", onsubmit: (e) => { e.preventDefault(); submit(); } },
    h("label", { for: "q", class: "sr-only" }, "Search the network"),
    icon("search"),
    input,
    h("kbd", { class: "slash", title: "Press / to search from anywhere" }, "/"),
    h("button", { type: "submit", class: "btn primary" }, "Search"));

  // Threshold control (Advanced).
  const range = h("input", { type: "range", id: "threshold", min: "0", max: "1", step: "0.01", "aria-describedby": "threshold-help" });
  const output = h("output", { for: "threshold", class: "num threshold-value" });
  const source = h("span", { class: "threshold-source" });
  const reset = h("button", { type: "button", class: "linklike" }, "Use the network's default");
  const advanced = h("details", { class: "advanced" },
    h("summary", null, "Advanced"),
    h("div", { class: "threshold" },
      h("div", { class: "threshold-row" },
        h("label", { for: "threshold" }, "Similarity threshold"), output, source, reset),
      range,
      h("p", { id: "threshold-help", class: "help" },
        "Only files at least this similar to your words are returned. Lower it to find more, less closely related files.")));
  advanced.open = override != null;

  function syncThreshold() {
    const def = latestStatus() ? latestStatus().defaultThreshold : null;
    const value = override != null ? override : def;
    range.value = String(value != null ? value : 0.5);
    output.textContent = value != null ? formatThreshold(value) : "–";
    source.textContent = override != null ? "your setting" : "the network's default";
    reset.hidden = override == null;
  }
  range.addEventListener("input", () => { override = Number(range.value); syncThreshold(); });
  range.addEventListener("change", () => { if (input.value.trim()) submit(); });
  reset.addEventListener("click", () => {
    override = null;
    syncThreshold();
    if (input.value.trim()) submit();
  });
  const stopStatus = onStatus(syncThreshold);
  syncThreshold();

  const area = h("div", { class: "results-area", "aria-live": "polite" });
  const section = h("section", { class: "search-view" },
    h("div", { class: "hero" },
      h("h1", { class: "display" }, "Search the network"),
      h("p", { class: "lede" }, "FileNest finds files by what they say, not by their names, across every computer in your network.")),
    form, advanced, area);
  root.append(section);

  const observer = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      observer.unobserve(entry.target);
      showPreview(entry.target, pageCtrl.signal);
    }
  }, { rootMargin: "200px 0px" });

  function submit() {
    const q = input.value.trim();
    if (!q) {
      input.focus();
      return;
    }
    const p = new URLSearchParams({ q });
    if (override != null) p.set("t", formatThreshold(override));
    history.pushState(null, "", `/?${p}`);
    run(q, true);
  }

  async function run(q, fresh) {
    section.classList.add("has-query");
    if (searchCtrl) searchCtrl.abort();
    searchCtrl = new AbortController();
    const key = location.search;
    if (!fresh && recent.has(key)) {
      render(recent.get(key));
      return;
    }
    replace(area, loading());
    try {
      const res = await api.search({ q, threshold: override }, searchCtrl.signal);
      recent.set(key, res);
      if (recent.size > RECENT_MAX) recent.delete(recent.keys().next().value);
      render(res);
    } catch (e) {
      if (e.name === "AbortError") return;
      const d = describe(e);
      replace(area, h("div", { class: "state error", role: "alert" },
        icon("alert"), h("h2", null, d.title), d.detail && h("p", null, d.detail),
        h("button", { type: "button", class: "btn", onclick: () => run(q, true) }, "Try again")));
    }
  }

  function render(res) {
    observer.disconnect();
    const n = res.hits.length;
    const summary = h("p", { class: "summary" },
      h("span", null, n === LIMIT ? `The ${LIMIT} closest files` : plural(n, "file", "files")),
      h("span", { class: "sep", "aria-hidden": "true" }, "·"),
      h("span", null, "similarity ≥ ", h("span", { class: "num" }, formatThreshold(res.threshold))),
      h("span", { class: "sep", "aria-hidden": "true" }, "·"),
      h("span", { class: "num" }, formatDuration(res.tookMs)));
    const banner = !res.complete && h("div", { class: "banner warn", role: "status" },
      icon("alert"),
      h("p", null, h("strong", null, "Part of the network did not answer; results may be missing."),
        " Searching again in a moment may find more."));
    if (n === 0) {
      replace(area, banner, h("div", { class: "state" },
        h("h2", null, `Nothing close enough to “${res.query}”`),
        h("p", null, `No file reached similarity ${formatThreshold(res.threshold)}. Try describing it in other words, or lower the threshold under Advanced.`)));
      return;
    }
    const list = h("ol", { class: "results" }, res.hits.map((hit, i) => result(hit, i, res.threshold)));
    replace(area, summary, banner, list);
    for (const li of list.children) observer.observe(li);
  }

  if (input.value.trim()) run(input.value.trim(), false);

  return () => {
    stopStatus();
    observer.disconnect();
    pageCtrl.abort();
    if (searchCtrl) searchCtrl.abort();
  };
}

// loading shows placeholder results while the network answers.
function loading() {
  const row = () => h("li", { class: "result" }, h("span"),
    h("div", null, h("span", { class: "sk sk-title" }), h("span", { class: "sk" }), h("span", { class: "sk short" })));
  return h("div", null,
    h("p", { class: "summary" }, "Searching the network…"),
    h("ol", { class: "results skeleton", "aria-hidden": "true" }, row(), row(), row()));
}

function parseThreshold(v) {
  if (v == null || v === "") return null;
  const t = Number(v);
  return Number.isFinite(t) && t >= -1 && t <= 1 ? t : null;
}

const clamp01 = (v) => Math.min(1, Math.max(0, v));

function result(hit, i, threshold) {
  const fill = h("span", { class: "sim-fill" });
  fill.style.setProperty("--v", clamp01(hit.similarity));
  const tick = h("span", { class: "sim-tick" });
  tick.style.setProperty("--v", clamp01(threshold));
  const open = contentURL(hit.cid, false);

  const li = h("li", { class: "result" },
    h("span", { class: "rank num", "aria-hidden": "true" }, String(i + 1).padStart(2, "0")),
    h("div", { class: "result-body" },
      h("h2", { class: "result-title" },
        h("a", { href: open, target: "_blank", rel: "noopener", class: hit.name ? "" : "mono" }, hit.name || shortId(hit.cid, 12, 8))),
      h("p", { class: "snippet pending" }, "Loading a preview…"),
      h("div", { class: "result-meta" },
        h("span", { class: "sim" },
          h("span", { class: "sim-bar", "aria-hidden": "true" }, fill, tick),
          h("span", { class: "num sim-num" }, h("span", { class: "sr-only" }, "Similarity "), formatSimilarity(hit.similarity))),
        h("span", null, "Held by ", plural(hit.origins.length, "peer", "peers")),
        h("span", { class: "mono cid", title: hit.cid }, shortId(hit.cid)),
        h("span", { class: "filetype", hidden: true }))),
    h("div", { class: "result-actions" },
      h("a", { class: "btn ghost small", href: open, target: "_blank", rel: "noopener" }, icon("open"), "Open"),
      h("a", { class: "btn ghost small", href: contentURL(hit.cid, true), download: "" }, icon("download"), "Download")));
  li.dataset.cid = hit.cid;
  if (hit.name) li.dataset.named = "";
  return li;
}

async function showPreview(li, signal) {
  const cid = li.dataset.cid;
  const snippet = li.querySelector(".snippet");
  if (!previews.has(cid)) previews.set(cid, api.preview(cid, signal));
  let p;
  try {
    p = await previews.get(cid);
  } catch (e) {
    previews.delete(cid);
    if (e.name === "AbortError") return;
    snippet.className = "snippet missing";
    snippet.textContent = e.code === "not_found" ? "No node holding this file answered." : "No preview available.";
    return;
  }
  const text = p.snippet.trim();
  snippet.className = text ? "snippet" : "snippet missing";
  snippet.textContent = text || "This file has no text to preview.";
  if (p.name && !("named" in li.dataset)) {
    const a = li.querySelector(".result-title a");
    a.textContent = p.name;
    a.classList.remove("mono");
  }
  const type = li.querySelector(".filetype");
  const parts = [p.mediaType && p.mediaType.split(";")[0], p.size ? formatBytes(p.size) : ""].filter(Boolean);
  type.textContent = parts.join(" · ");
  type.hidden = parts.length === 0;
}
