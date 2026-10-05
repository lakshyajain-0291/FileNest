// Network view: dependency health, the network's parameters, this node's
// identity and addresses, and its connected peers.

import { copyButton, h, icon, replace } from "../dom.js";
import { describe } from "../api.js";
import { onStatus, refreshStatus } from "../status.js";
import { formatThreshold, plural } from "../format.js";

const EMBEDDER = {
  ok: ["Working", "Turns text into vectors for indexing and searching."],
  unavailable: ["Not reachable", "Searching and adding files fail until it answers."],
  "wrong-model": ["Wrong model", "It serves a different model than this network uses, so its vectors cannot be compared. Point this node at the network's embedding service."],
};
const IPFS = {
  ok: ["Working", "Stores added files and fetches files for Open and Download."],
  unavailable: ["Not reachable", "Files cannot be added, opened or downloaded until it runs."],
};

export function mount(root) {
  const lede = h("p", { class: "lede" });
  const updated = h("span", { class: "updated" });
  const problem = h("div", { class: "network-problem", "aria-live": "polite" });
  const body = h("div", { class: "network-body" }, h("p", { class: "state quiet" }, "Asking the node…"));
  const refresh = h("button", { type: "button", class: "btn ghost small", onclick: load }, icon("refresh"), "Refresh");

  root.append(h("section", { class: "network-view" },
    h("header", { class: "page-head" },
      h("div", { class: "page-head-row" }, h("h1", null, "Network"), updated, refresh),
      lede),
    problem, body));

  async function load() {
    try {
      await refreshStatus();
      replace(problem);
    } catch (e) {
      if (e.code === "unauthenticated") return;
      const d = describe(e);
      replace(problem, h("div", { class: "banner error", role: "alert" }, icon("alert"),
        h("p", null, h("strong", null, d.title), " ", d.detail)));
    }
  }

  const stop = onStatus((s) => {
    lede.textContent = `${s.network || "This network"}: ${plural(s.connectedPeers, "peer", "peers")} connected to this node.`;
    updated.textContent = `Updated ${new Date().toLocaleTimeString()}`;
    replace(body, health(s), facts(s), identity(s), peers(s));
  });
  load();
  return stop;
}

function health(s) {
  const card = (title, state, table, extra) => {
    const [label, text] = table[state] || ["Unknown", "The node reported an unknown state."];
    return h("div", { class: "health", "data-state": state },
      h("div", { class: "health-head" },
        h("span", { class: "health-dot", "aria-hidden": "true" }),
        h("h3", null, title),
        h("span", { class: "health-label" }, label)),
      h("p", null, text), extra);
  };
  return h("section", { class: "block", "aria-labelledby": "health-h" },
    h("h2", { id: "health-h", class: "eyebrow" }, "Services"),
    h("div", { class: "health-grid" },
      card("Embedding service", s.health.embedder, EMBEDDER,
        s.model && h("p", { class: "health-extra" }, "Network model: ", h("span", { class: "mono" }, s.model))),
      card("IPFS", s.health.ipfs, IPFS)));
}

function facts(s) {
  const fact = (label, value, note) => h("div", { class: "fact" },
    h("dt", null, label), h("dd", null, h("span", { class: "num fact-value" }, value), note && h("span", { class: "fact-note" }, note)));
  return h("section", { class: "block", "aria-labelledby": "params-h" },
    h("h2", { id: "params-h", class: "eyebrow" }, "Parameters and index"),
    h("dl", { class: "facts" },
      fact("Peers connected", s.connectedPeers.toLocaleString()),
      fact("Default threshold", formatThreshold(s.defaultThreshold), "cosine similarity"),
      fact("Hierarchy depth", String(s.maxDepth ?? "–")),
      fact("Replication", String(s.replication ?? "–"), "copies of each index node"),
      fact("Embedding size", String(s.dimension ?? "–"), "dimensions"),
      fact("Root vectors", (s.rootVectors ?? 0).toLocaleString()),
      fact("Index nodes hosted", (s.hostedNodes ?? 0).toLocaleString(), "on this node"),
      fact("Entries hosted", (s.hostedEntries ?? 0).toLocaleString(), "on this node"),
      fact("Library", (s.libraryFiles ?? 0).toLocaleString(), "files added here")));
}

function identity(s) {
  const id = h("code", { class: "mono wrap" }, s.peerId);
  const addrs = s.addresses.map((a) => {
    const code = h("code", { class: "mono wrap" }, a);
    return h("li", null, code, copyButton(a, `Copy address ${a}`, code));
  });
  return h("section", { class: "block", "aria-labelledby": "node-h" },
    h("h2", { id: "node-h", class: "eyebrow" }, "This node"),
    h("div", { class: "kv" }, h("span", { class: "kv-label" }, "Peer ID"), id, copyButton(s.peerId, "Copy peer ID", id)),
    h("h3", { class: "subhead" }, "Addresses"),
    h("p", { class: "help" }, "Other nodes can connect to this one at these addresses."),
    addrs.length ? h("ul", { class: "addresses" }, addrs) : h("p", { class: "state quiet" }, "This node reports no addresses yet."));
}

function peers(s) {
  return h("section", { class: "block", "aria-labelledby": "peers-h" },
    h("h2", { id: "peers-h", class: "eyebrow" }, "Connected peers"),
    s.peers.length
      ? h("ul", { class: "peers" }, s.peers.map((p) => h("li", null, h("code", { class: "mono wrap" }, p))))
      : h("p", { class: "state quiet" }, "No other peers are connected. Searches only reach this node until one joins."));
}
