// Client of the node's HTTP API (api/openapi/filenest-v1.yaml).
//
// Browsers on the node's own machine need no token. A thin client on
// another machine gets 401 until it sends a token; the token is kept in
// localStorage when the browser allows it (in memory otherwise) and sent as
// a Bearer header, or as ?token= on content links, which cannot carry
// headers.

const TOKEN_KEY = "filenest.token";
let memoryToken = "";

export function getToken() {
  try {
    return localStorage.getItem(TOKEN_KEY) || memoryToken;
  } catch {
    return memoryToken;
  }
}

export function setToken(token) {
  memoryToken = token;
  try {
    localStorage.setItem(TOKEN_KEY, token);
  } catch {
    // storage blocked: the token lasts until the page is closed
  }
}

export function forgetToken() {
  memoryToken = "";
  try {
    localStorage.removeItem(TOKEN_KEY);
  } catch {
    // nothing stored
  }
}

// UNAUTHORIZED is dispatched on window whenever the node answers 401.
export const UNAUTHORIZED = "filenest:unauthorized";

export class ApiError extends Error {
  constructor(status, code, message) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

function authHeaders() {
  const headers = { Accept: "application/json" };
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  return headers;
}

function errorFrom(status, body, fallback) {
  if (status === 401) window.dispatchEvent(new CustomEvent(UNAUTHORIZED));
  const err = body && body.error;
  return new ApiError(status, err ? err.code : `http_${status}`, err ? err.message : fallback);
}

async function getJSON(path, signal) {
  let res;
  try {
    res = await fetch(path, { headers: authHeaders(), signal, cache: "no-store" });
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new ApiError(0, "offline", "no answer from the node");
  }
  const body = await res.json().catch(() => null);
  if (!res.ok) throw errorFrom(res.status, body, res.statusText);
  return body;
}

const enc = encodeURIComponent;

export const api = {
  status: (signal) => getJSON("/api/v1/status", signal),
  library: (signal) => getJSON("/api/v1/files", signal),
  preview: (cid, signal) => getJSON(`/api/v1/files/${enc(cid)}/preview`, signal),
  search({ q, threshold }, signal) {
    const params = new URLSearchParams({ q, limit: "50" });
    if (threshold != null) params.set("threshold", String(threshold));
    return getJSON(`/api/v1/search?${params}`, signal);
  },
};

// contentURL links to a file's bytes, for Open (download=false) and
// Download.
export function contentURL(cid, download) {
  const params = new URLSearchParams();
  if (download) params.set("download", "true");
  const token = getToken();
  if (token) params.set("token", token);
  const qs = params.toString();
  return `/api/v1/files/${enc(cid)}/content${qs ? `?${qs}` : ""}`;
}

// uploadFile sends one file and resolves with its AddResult. fetch cannot
// report upload progress, so this uses XMLHttpRequest. onProgress receives
// the fraction sent, and 1 once the node has the whole file and is
// indexing it.
export function uploadFile(file, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/v1/files");
    for (const [k, v] of Object.entries(authHeaders())) xhr.setRequestHeader(k, v);
    xhr.responseType = "json";
    xhr.upload.addEventListener("progress", (e) => {
      if (e.lengthComputable) onProgress(e.loaded / e.total);
    });
    xhr.upload.addEventListener("load", () => onProgress(1));
    xhr.addEventListener("load", () => {
      const body = xhr.response;
      if (xhr.status === 200 && body && Array.isArray(body.files) && body.files.length === 1) {
        resolve(body.files[0]);
      } else {
        reject(errorFrom(xhr.status, body, xhr.statusText || "upload failed"));
      }
    });
    xhr.addEventListener("error", () => reject(new ApiError(0, "offline", "no answer from the node")));
    const form = new FormData();
    form.append("file", file, file.name);
    xhr.send(form);
  });
}

// describe turns an error into words for people: a title and a detail.
export function describe(err) {
  switch (err.code) {
    case "offline":
      return { title: "Can't reach this FileNest node.", detail: "Check that it is still running and that this computer can reach it." };
    case "unauthenticated":
      return { title: "This node needs an access token.", detail: "" };
    case "invalid_argument":
      return { title: "The node did not accept that.", detail: err.message };
    case "not_found":
      return { title: "That file is no longer available.", detail: "No node holding it answered." };
    case "unsupported":
      return { title: "FileNest cannot read this type of file.", detail: err.message };
    case "unavailable":
      return { title: "The node could not reach a service it needs.", detail: `${err.message}. The Network page shows which services answer.` };
    default:
      return { title: "Something went wrong on the node.", detail: "Its log has the details. Trying again may help." };
  }
}
