// Small DOM helpers: element construction without innerHTML (so text from
// the network is never parsed as markup) and a few icons.

const SVG_NS = "http://www.w3.org/2000/svg";

// h builds an element. props: "class", "on<event>" listeners, the
// properties value/checked/disabled/hidden, anything else as an attribute.
// Children may be strings, nodes, arrays, or null/false (skipped).
export function h(tag, props, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value == null || value === false) continue;
    if (key === "class") el.className = value;
    else if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else if (key === "value" || key === "checked" || key === "disabled" || key === "hidden") el[key] = value;
    else el.setAttribute(key, value === true ? "" : String(value));
  }
  append(el, children);
  return el;
}

function append(el, children) {
  for (const child of children) {
    if (child == null || child === false) continue;
    if (Array.isArray(child)) append(el, child);
    else el.append(child instanceof Node ? child : String(child));
  }
}

// replace swaps all children of el.
export function replace(el, ...children) {
  el.replaceChildren();
  append(el, children);
}

// 24×24 stroke icons.
const ICONS = {
  search: ["M10.5 18a7.5 7.5 0 1 0 0-15 7.5 7.5 0 0 0 0 15Z", "m16 16 5 5"],
  open: ["M14 4h6v6", "M20 4 11 13", "M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"],
  download: ["M12 4v11", "m7 10 5 5 5-5", "M5 20h14"],
  upload: ["M12 20V9", "m7 14 5-5 5 5", "M5 4h14"],
  copy: ["M9 9h10v11H9z", "M5 15V4h10"],
  check: ["m5 12.5 4.5 4.5L19 7"],
  alert: ["M12 4 2.8 20h18.4L12 4Z", "M12 10v4.5", "M12 17.2v.3"],
  refresh: ["M20 11a8 8 0 1 0-2.3 5.7", "M20 5v6h-6"],
  key: ["M14.5 13a4.5 4.5 0 1 0-4.2-2.9L4 16.4V20h3.6v-2.4H10v-2.4h2.4l.8-.8A4.5 4.5 0 0 0 14.5 13Z"],
};

export function icon(name) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("focusable", "false");
  for (const d of ICONS[name]) {
    const path = document.createElementNS(SVG_NS, "path");
    path.setAttribute("d", d);
    svg.append(path);
  }
  return svg;
}

// copyButton copies text to the clipboard. Browsers allow the Clipboard
// API only in secure contexts (localhost, https); on a plain-http LAN page
// it selects the text instead so Ctrl+C works.
export function copyButton(text, label, target) {
  const btn = h("button", { type: "button", class: "btn ghost small", "aria-label": label },
    icon("copy"), h("span", null, "Copy"));
  btn.addEventListener("click", async () => {
    const done = (msg) => {
      btn.lastChild.textContent = msg;
      setTimeout(() => { btn.lastChild.textContent = "Copy"; }, 1600);
    };
    if (navigator.clipboard && window.isSecureContext) {
      try {
        await navigator.clipboard.writeText(text);
        done("Copied");
        return;
      } catch {
        // fall through to selecting the text
      }
    }
    const range = document.createRange();
    range.selectNodeContents(target);
    const sel = window.getSelection();
    sel.removeAllRanges();
    sel.addRange(range);
    done("Press Ctrl+C");
  });
  return btn;
}
