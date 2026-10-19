// Folders: a folder chosen with "Choose a folder" or dropped on the page is
// added with every file inside it, recursively. Hidden files and folders
// (names starting with ".") are skipped, as `filenest add` skips them. Each
// upload is { file, path }: path is where the file sits in what was chosen,
// shown in the queue; the node gets the file's own name.

// visible reports whether no part of a relative path is hidden.
export function visible(path) {
  return !path.split("/").some((part) => part.startsWith("."));
}

// fromPicked turns the files of a file input into uploads. With
// webkitdirectory each file knows its path inside the chosen folder.
export function fromPicked(files) {
  const out = [];
  for (const file of files) {
    const path = file.webkitRelativePath || file.name;
    if (visible(path)) out.push({ file, path });
  }
  return out;
}

// fromDrop collects the uploads of a drop, walking dropped folders. It must
// be called from the drop handler itself: the browser forgets what was
// dropped once the handler returns, so the entries are taken before the
// first await. Browsers without webkitGetAsEntry give the dropped files.
export async function fromDrop(dataTransfer) {
  const entries = [];
  for (const item of Array.from(dataTransfer.items || [])) {
    const entry = item.kind === "file" && item.webkitGetAsEntry ? item.webkitGetAsEntry() : null;
    if (entry) entries.push(entry);
  }
  if (entries.length === 0) return fromPicked(dataTransfer.files);
  const out = [];
  for (const entry of entries) await walk(entry, out);
  return out;
}

// walk appends the uploads under a FileSystemEntry to out, depth first.
export async function walk(entry, out) {
  if (entry.name.startsWith(".")) return;
  if (entry.isFile) {
    const file = await new Promise((resolve, reject) => entry.file(resolve, reject));
    out.push({ file, path: entry.fullPath.replace(/^\//, "") });
  } else if (entry.isDirectory) {
    const reader = entry.createReader();
    // readEntries answers in batches (100 at a time in Chrome) until empty.
    for (;;) {
      const batch = await new Promise((resolve, reject) => reader.readEntries(resolve, reject));
      if (batch.length === 0) break;
      for (const child of batch) await walk(child, out);
    }
  }
}
