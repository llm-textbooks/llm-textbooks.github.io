import fs from "node:fs";
import path from "node:path";
import { load } from "cheerio";
import YAML from "yaml";
import { EDITIONS_FILE, EPUB_OUTPUTS, epubLabel, manuscriptDigest, readEditions, sha256 } from "./epub-edition.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const SITE = path.join(ROOT, "_site");
const htmlFiles = [];
const walk = dir => {
  for (const item of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, item.name);
    if (item.isDirectory()) walk(p); else if (p.endsWith(".html")) htmlFiles.push(p);
  }
};
walk(SITE);

const errors = [];
const stats = { html: htmlFiles.length, links: 0, external: 0, tables: 0, code: 0, mermaid: 0, headings: 0, images: 0 };
const existsForUrl = href => {
  const clean = decodeURI(href.split(/[?#]/)[0]);
  if (!clean || clean === "/") return fs.existsSync(path.join(SITE, "index.html"));
  const rel = clean.replace(/^\//, "");
  return fs.existsSync(path.join(SITE, rel)) || fs.existsSync(path.join(SITE, rel, "index.html"));
};
const idCache = new Map();
const idsForUrl = href => {
  const clean = decodeURI(href.split(/[?#]/)[0]);
  const rel = clean.replace(/^\//, "");
  const target = clean === "/" ? path.join(SITE,"index.html") : fs.existsSync(path.join(SITE,rel)) && path.join(SITE,rel).endsWith(".html") ? path.join(SITE,rel) : path.join(SITE,rel,"index.html");
  if (!fs.existsSync(target)) return new Set();
  if (!idCache.has(target)) { const q=load(fs.readFileSync(target,"utf8")); idCache.set(target,new Set(q("[id]").map((_,e)=>q(e).attr("id")).get())); }
  return idCache.get(target);
};

for (const file of htmlFiles) {
  const rel = path.relative(SITE, file);
  const $ = load(fs.readFileSync(file, "utf8"));
  if ($("html").attr("lang") !== "ko-KR") errors.push(`${rel}: missing lang=ko-KR`);
  if ($("main#main").length !== 1) errors.push(`${rel}: missing unique main`);
  if (!$('meta[name="description"]').attr("content")) errors.push(`${rel}: missing description`);
  const ids = new Set();
  $("[id]").each((_, el) => { const id = $(el).attr("id"); if (ids.has(id)) errors.push(`${rel}: duplicate id ${id}`); ids.add(id); });
  stats.headings += $("h1,h2,h3,h4,h5,h6").length;
  stats.tables += $("table").length;
  stats.code += $(".code-block").length;
  stats.mermaid += $("pre.mermaid").length;
  stats.images += $("img,svg").length;
  $("table").each((_, el) => { if (!$(el).parent().hasClass("table-scroll")) errors.push(`${rel}: table without scroll wrapper`); });
  // The manuscripts never strike text out on purpose; a <del> means that "3~5" style ranges were misread.
  if ($("del").length) errors.push(`${rel}: ${$("del").length} accidental strikethrough(s), first: ${$("del").first().text().slice(0, 40)}`);
  // A formula that was not typeset reaches the reader as LaTeX source.
  const visible = $("article.chapter").clone();
  visible.find("pre,code,.katex").remove();
  const rawFormula = visible.text().match(/\\[a-zA-Z]{2,}.{0,30}/)?.[0];
  if (rawFormula) errors.push(`${rel}: formula shown as LaTeX source: ${rawFormula}`);
  if ($(".katex-error").length) errors.push(`${rel}: ${$(".katex-error").length} formula(s) KaTeX could not read`);
  // "$0.02, B $0.03" is prose about money, but the dollar signs turn it into a formula.
  $("annotation").each((_, el) => {
    const formula = $(el).text();
    if (/[가-힣]/.test(formula.replace(/\\[a-z]+\{[^{}]*\}/g, ""))) errors.push(`${rel}: sentence typeset as a formula: ${formula.slice(0, 40)}`);
  });
  const titled = $("article.chapter h1").first().text().match(/^(\d+)장/)?.[1];
  const labelled = $(".chapter-meta span").last().text().match(/^(\d+)장/)?.[1];
  if (titled && titled !== labelled) errors.push(`${rel}: title says chapter ${titled}, page label says ${labelled}`);
  $("img").each((_, el) => { if (!$(el).attr("alt")) errors.push(`${rel}: image without alt`); });
  $("a[href]").each((_, el) => {
    stats.links += 1;
    const href = $(el).attr("href");
    if (/^(https?:|mailto:|tel:)/.test(href)) { stats.external += 1; return; }
    if (href.startsWith("#")) { if (href.length > 1 && !ids.has(decodeURIComponent(href.slice(1)))) errors.push(`${rel}: broken local fragment ${href}`); return; }
    if (href.includes(".md")) errors.push(`${rel}: leaked markdown href ${href}`);
    if (href.startsWith("/") && !existsForUrl(href)) errors.push(`${rel}: broken internal href ${href}`);
    if (href.startsWith("/") && href.includes("#") && existsForUrl(href)) {
      const fragment = decodeURIComponent(href.split("#")[1]);
      if (fragment && !idsForUrl(href).has(fragment)) errors.push(`${rel}: broken cross-page fragment ${href}`);
    }
  });
}

for (const asset of ["assets/site.css","assets/site.js","assets/favicon.svg","assets/mermaid.min.js","assets/katex.min.css","pagefind/pagefind.js","pagefind/pagefind-ui.js","downloads/volume-1-cuda-llm-serving-ko.epub","downloads/volume-2-finetuning-mechanisms-ko.epub","downloads/volume-3-multi-agent-mechanisms-ko-draft.epub","sitemap.xml","robots.txt","site-manifest.json","source-link-report.json","volume2-editorial-report.json","volume3-preview-editorial-report.json","volume3-coherence-report.json"]) {
  if (!fs.existsSync(path.join(SITE, asset))) errors.push(`missing artifact ${asset}`);
}

// The reader navigation is generated from `parts`; other tools read `chapters`.
// Both lists must name the same documents once, in the same order.
const editions = readEditions(ROOT);
for (const entry of YAML.parse(fs.readFileSync(path.join(ROOT, "books.yaml"), "utf8")).books) {
  const book = YAML.parse(fs.readFileSync(path.join(ROOT, entry.manifest), "utf8"));
  const inParts = book.parts.flatMap(part => part.chapters);
  const listed = book.chapters;
  const repeated = inParts.filter((name, index) => inParts.indexOf(name) !== index);
  if (repeated.length) errors.push(`${entry.manifest}: listed twice in parts: ${repeated.join(", ")}`);
  // The download button must say whether the EPUB was built from this manuscript.
  const edition = editions[entry.id];
  const sources = [...new Set(inParts.map(name => `${entry.content_root}/${name.replace(/^next\//, "")}`))];
  const expected = epubLabel(edition, manuscriptDigest(ROOT, entry.manifest, sources));
  const shown = load(fs.readFileSync(path.join(SITE, "books", entry.id, "index.html"), "utf8"))(`a[href="${entry.download}"]`).text();
  if (shown !== expected) errors.push(`${entry.id}: download button says "${shown}", expected "${expected}"`);
  for (const file of edition ? EPUB_OUTPUTS[entry.id] : []) {
    if (sha256(fs.readFileSync(path.join(ROOT, file))) !== edition.epubSha256) errors.push(`${file}: not the file recorded in ${EDITIONS_FILE}; run npm run build:epub`);
  }
  const at = Array.from({ length: Math.max(inParts.length, listed.length) }, (_, i) => i).find(i => inParts[i] !== listed[i]);
  if (at !== undefined) errors.push(`${entry.manifest}: parts and chapters differ at item ${at + 1}: ${inParts[at]} vs ${listed[at]}`);
}

const manifest = JSON.parse(fs.readFileSync(path.join(SITE,"site-manifest.json"),"utf8"));
const sourceReport = JSON.parse(fs.readFileSync(path.join(SITE,"source-link-report.json"),"utf8"));
if (sourceReport.counts.fatal !== 0) errors.push(`source-link audit has ${sourceReport.counts.fatal} fatal finding(s)`);
const counts = Object.fromEntries(manifest.books.map(b => [b.id,b.documents]));
if (counts["volume-1"] !== 84) errors.push(`volume-1 expected 84 documents, got ${counts["volume-1"]}`);
if (counts["volume-2"] !== 60) errors.push(`volume-2 expected 60 documents, got ${counts["volume-2"]}`);
if (counts["volume-3"] !== 47) errors.push(`volume-3 expected 47 documents, got ${counts["volume-3"]}`);
if (stats.mermaid < 106) errors.push(`expected at least 106 Mermaid diagrams, got ${stats.mermaid}`);
if (stats.tables < 340) errors.push(`expected at least 340 rendered tables, got ${stats.tables}`);
if (stats.external < 1500) errors.push(`expected at least 1500 external links, got ${stats.external}`);

console.log(JSON.stringify({ ...stats, books: counts, errors: errors.length }, null, 2));
if (errors.length) {
  console.error(errors.slice(0, 100).join("\n"));
  process.exit(1);
}
console.log("site verification PASS");
