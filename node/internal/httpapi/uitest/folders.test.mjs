// Tests of the web UI's folder walking (ui/js/folders.js), outside ui/ so
// that they are not served: `node --test node/internal/httpapi/uitest/*.test.mjs`.

import assert from "node:assert/strict";
import test from "node:test";

import { fromDrop, fromPicked, visible } from "../ui/js/folders.js";

// A FileSystemEntry tree as browsers give it for a drop: dirs map names to
// subtrees, files are strings (their content).
function entry(name, node, parent = "") {
  const fullPath = `${parent}/${name}`;
  if (typeof node === "string") {
    return { name, fullPath, isFile: true, isDirectory: false, file: (ok) => ok({ name, size: node.length }) };
  }
  const children = Object.entries(node).map(([n, child]) => entry(n, child, fullPath));
  return {
    name,
    fullPath,
    isFile: false,
    isDirectory: true,
    // Two entries per batch, as browsers answer in batches.
    createReader() {
      let next = 0;
      return {
        readEntries(ok) {
          ok(children.slice(next, next + 2));
          next += 2;
        },
      };
    },
  };
}

function drop(entries, files = []) {
  return { items: entries.map((e) => ({ kind: "file", webkitGetAsEntry: () => e })), files };
}

test("visible skips hidden files and anything in hidden folders", () => {
  assert.ok(visible("notes/2024/plan.md"));
  assert.ok(!visible("notes/.git/config"));
  assert.ok(!visible(".env"));
});

test("a dropped folder gives every visible file inside it, recursively", async () => {
  const tree = entry("notes", {
    "a.txt": "aaa",
    ".hidden.txt": "h",
    sub: { "b.md": "bb", deeper: { "c.txt": "c", "d.txt": "dd" } },
    ".git": { config: "x" },
  });
  const got = await fromDrop(drop([tree, entry("loose.txt", "l")]));
  assert.deepEqual(
    got.map((u) => [u.path, u.file.name, u.file.size]),
    [
      ["notes/a.txt", "a.txt", 3],
      ["notes/sub/b.md", "b.md", 2],
      ["notes/sub/deeper/c.txt", "c.txt", 1],
      ["notes/sub/deeper/d.txt", "d.txt", 2],
      ["loose.txt", "loose.txt", 1],
    ],
  );
});

test("a drop without entries gives its files", async () => {
  const file = { name: "x.txt", size: 1 };
  assert.deepEqual(await fromDrop({ items: [], files: [file] }), [{ file, path: "x.txt" }]);
});

test("a picked folder keeps each file's path inside it and skips hidden ones", () => {
  const files = [
    { name: "a.txt", webkitRelativePath: "notes/a.txt" },
    { name: "config", webkitRelativePath: "notes/.git/config" },
    { name: "single.txt", webkitRelativePath: "" },
  ];
  assert.deepEqual(
    fromPicked(files).map((u) => u.path),
    ["notes/a.txt", "single.txt"],
  );
});
