// Renders desktop/assets/*.png from the web UI's favicon.svg (the FileNest
// mark) on a rounded tile: `npm run icons`. The PNGs are committed; run it
// again only when the mark changes.

"use strict";

const fs = require("node:fs");
const path = require("node:path");
const { app, BrowserWindow } = require("electron");

const svg = fs.readFileSync(path.join(__dirname, "..", "..", "node", "internal", "httpapi", "ui", "favicon.svg"), "utf8");
const outDir = path.join(__dirname, "..", "assets");
// Pixel sizes; Electron picks tray@2x.png on high-density screens.
const sizes = { "icon.png": 512, "tray.png": 32, "tray@2x.png": 64 };

// render runs in the page: it draws the mark on a tile in a canvas of size
// pixels and resolves with a PNG data URL.
function render(size, svgText) {
  return new Promise((resolve, reject) => {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = size;
    const g = canvas.getContext("2d");
    g.fillStyle = "#f6f1e7";
    g.beginPath();
    g.roundRect(0, 0, size, size, size * 0.22);
    g.fill();
    const img = new Image();
    img.onload = () => {
      const m = size * 0.08;
      g.drawImage(img, m, m, size - 2 * m, size - 2 * m);
      resolve(canvas.toDataURL("image/png"));
    };
    img.onerror = () => reject(new Error("the mark did not load"));
    img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svgText);
  });
}

app.whenReady().then(async () => {
  const win = new BrowserWindow({ show: false });
  await win.loadURL("about:blank");
  fs.mkdirSync(outDir, { recursive: true });
  for (const [name, size] of Object.entries(sizes)) {
    const url = await win.webContents.executeJavaScript(`(${render})(${size}, ${JSON.stringify(svg)})`);
    fs.writeFileSync(path.join(outDir, name), Buffer.from(url.split(",")[1], "base64"));
    console.log(`wrote assets/${name} (${size}x${size})`);
  }
  app.quit();
});
