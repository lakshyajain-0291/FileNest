// Formatting for people: sizes, times, similarities, identifiers.

const UNITS = ["bytes", "KB", "MB", "GB", "TB"];

export function formatBytes(n) {
  if (!Number.isFinite(n) || n < 0) return "";
  if (n < 1024) return `${n} ${n === 1 ? "byte" : "bytes"}`;
  let i = 0;
  let v = n;
  while (v >= 1024 && i < UNITS.length - 1) {
    v /= 1024;
    i++;
  }
  return `${v >= 100 ? Math.round(v) : v.toFixed(1).replace(/\.0$/, "")} ${UNITS[i]}`;
}

export function formatSimilarity(s) {
  return Number(s).toFixed(3);
}

export function formatThreshold(t) {
  return Number(t).toFixed(2);
}

export function formatDuration(ms) {
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`;
}

const rtf = new Intl.RelativeTimeFormat(undefined, { numeric: "auto" });
const STEPS = [
  [60, "second"],
  [60, "minute"],
  [24, "hour"],
  [7, "day"],
  [4.35, "week"],
  [12, "month"],
  [Infinity, "year"],
];

export function relativeTime(date) {
  let v = (date.getTime() - Date.now()) / 1000;
  for (const [size, unit] of STEPS) {
    const rounded = Math.round(v);
    if (Math.abs(rounded) < size) return rtf.format(rounded, unit);
    v /= size;
  }
  return date.toLocaleString();
}

export function absoluteTime(date) {
  return date.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

// shortId abbreviates a CID or peer ID: "bafkrei…x7q4ma".
export function shortId(id, head = 8, tail = 6) {
  return id.length <= head + tail + 1 ? id : `${id.slice(0, head)}…${id.slice(-tail)}`;
}

export function plural(n, one, many) {
  return `${n.toLocaleString()} ${n === 1 ? one : many}`;
}
