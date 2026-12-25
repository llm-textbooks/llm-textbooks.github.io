// The EPUB downloads are built by hand (`npm run build:epub`), the site on every
// push. This file is the one place that says which manuscript an EPUB came from,
// so the site can tell readers when a download is older than the pages.
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";

export const EDITIONS_FILE = "public/downloads/epub-editions.json";

// The deployed volume 3 download is copied from its dist folder, so that file
// and the one in public/downloads are always written together.
export const EPUB_OUTPUTS = {
  "volume-1": ["public/downloads/volume-1-cuda-llm-serving-ko.epub"],
  "volume-2": ["public/downloads/volume-2-finetuning-mechanisms-ko.epub"],
  "volume-3": [
    "content/volume-3/dist/llm-multi-agent-mechanisms-ko-draft.epub",
    "public/downloads/volume-3-multi-agent-mechanisms-ko-draft.epub",
  ],
};

export const sha256 = data => crypto.createHash("sha256").update(data).digest("hex");

// Every manuscript file of the book in reading order, plus its book.yaml.
export function manuscriptDigest(root, manifestPath, sources) {
  const hash = crypto.createHash("sha256");
  for (const file of [manifestPath, ...sources]) {
    const data = fs.readFileSync(path.join(root, file));
    hash.update(`${file}\0${data.length}\0`).update(data);
  }
  return hash.digest("hex");
}

export function readEditions(root) {
  const file = path.join(root, EDITIONS_FILE);
  return fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, "utf8")) : {};
}

export function epubLabel(edition, digest) {
  if (edition?.manuscriptSha256 === digest) return "EPUB 내려받기";
  return edition?.date ? `EPUB 내려받기 (이전 판, ${edition.date})` : "EPUB 내려받기 (이전 판)";
}
