// Builds the EPUB downloads from the pages `npm run build:html` wrote to _site,
// so a downloaded book and the site always say the same thing.
//
//   npm run build:epub                 all volumes
//   npm run build:epub -- volume-1     one volume
//
// Diagrams are drawn by a real browser. Set BROWSER to a Chromium-compatible
// executable if none is installed in the usual place.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import zlib from "node:zlib";
import { spawnSync } from "node:child_process";
import { fileURLToPath, pathToFileURL } from "node:url";
import { load } from "cheerio";
import YAML from "yaml";
import { EDITIONS_FILE, EPUB_OUTPUTS, manuscriptDigest, readEditions, sha256 } from "./epub-edition.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SITE = path.join(ROOT, "_site");
const AUTHOR = "Jioh L. Jung";
// Identifiers of the first published EPUBs. Reading apps use them to recognise a
// new edition of a book they already have, so they must never change.
const IDENTIFIERS = {
  "volume-1": "urn:uuid:002372f7-040f-567f-bb59-dff7ee3419c6",
  "volume-2": "urn:uuid:92e95d7e-68b8-5ec3-9b7b-f8c064de1282",
  "volume-3": "urn:uuid:9a812e60-7963-5378-a261-a891e38f6049",
};

const config = YAML.parse(fs.readFileSync(path.join(ROOT, "books.yaml"), "utf8"));
const SITE_URL = config.site.url;
const esc = (s = "") => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pad = n => String(n).padStart(2, "0");

// ---------------------------------------------------------------- ZIP archive

function zip(files) {
  const local = [], central = [];
  let offset = 0;
  for (const [name, content] of files) {
    const nameBytes = Buffer.from(name, "utf8");
    const data = Buffer.isBuffer(content) ? content : Buffer.from(content, "utf8");
    const stored = name === "mimetype";
    const body = stored ? data : zlib.deflateRawSync(data, { level: 9 });
    // Fields shared by the local and central headers. The timestamp is fixed at
    // 1980-01-01 so the same manuscript gives the same bytes.
    const common = Buffer.alloc(26);
    common.writeUInt16LE(20, 0);
    common.writeUInt16LE(0x0800, 2);
    common.writeUInt16LE(stored ? 0 : 8, 4);
    common.writeUInt16LE(0, 6);
    common.writeUInt16LE(0x21, 8);
    common.writeUInt32LE(zlib.crc32(data), 10);
    common.writeUInt32LE(body.length, 14);
    common.writeUInt32LE(data.length, 18);
    common.writeUInt16LE(nameBytes.length, 22);
    local.push(Buffer.from([0x50, 0x4b, 3, 4]), common, nameBytes, body);
    const tail = Buffer.alloc(14);
    tail.writeUInt32LE(offset, 10);
    central.push(Buffer.from([0x50, 0x4b, 1, 2, 20, 0]), common, tail, nameBytes);
    offset += 4 + common.length + nameBytes.length + body.length;
  }
  const directory = Buffer.concat(central);
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(files.length, 8);
  end.writeUInt16LE(files.length, 10);
  end.writeUInt32LE(directory.length, 12);
  end.writeUInt32LE(offset, 16);
  return Buffer.concat([...local, directory, end]);
}

// ------------------------------------------------------------------- diagrams

function findBrowser() {
  const candidates = [process.env.BROWSER, "/usr/bin/chromium", "/usr/bin/chromium-browser", "/usr/bin/google-chrome"];
  const found = candidates.find(candidate => candidate && fs.existsSync(candidate));
  if (!found) throw new Error("diagrams need a Chromium-compatible browser; set BROWSER to its path");
  return found;
}

// Runs inside the browser page.
async function drawAll(sources) {
  const fontFamily = '"Noto Sans KR", "Noto Sans", sans-serif';
  await document.fonts.load(`16px ${fontFamily}`, "가A");
  mermaid.initialize({
    startOnLoad: false, securityLevel: "strict", theme: "neutral", fontFamily,
    deterministicIds: true, htmlLabels: false, flowchart: { htmlLabels: false, useMaxWidth: true },
  });
  // A page is about 640 by 860 px. A long left-to-right chain shrinks until its
  // labels cannot be read, so such a chart is also drawn top-down and the more
  // legible drawing is kept.
  const draw = async (id, source) => {
    const { svg } = await mermaid.render(id, source);
    const node = new DOMParser().parseFromString(svg, "text/html").querySelector("svg");
    const [, , width, height] = node.getAttribute("viewBox").split(/[\s,]+/).map(Number);
    return { node, width, height, scale: Math.min(1, 640 / width, 860 / height) };
  };
  const results = [];
  for (const [index, source] of sources.entries()) {
    try {
      let drawing = await draw(`diagram-${index + 1}`, source);
      const turned = source.replace(/^(\s*(?:flowchart|graph)\s+)LR\b/, "$1TB");
      if (drawing.scale < 0.7 && turned !== source) {
        const other = await draw(`diagram-${index + 1}-tb`, turned);
        if (other.scale > drawing.scale) drawing = other;
      }
      const { node, width, height } = drawing;
      // A gantt chart marks the moment it was drawn, which would change the file on every build.
      node.querySelectorAll("g.today").forEach(line => line.remove());
      node.removeAttribute("style");
      node.setAttribute("width", Math.ceil(width));
      node.setAttribute("height", Math.ceil(height));
      const labels = [...node.querySelectorAll("text")].map(text => {
        const rows = [...text.children].map(row => row.textContent);
        return (rows.length ? rows.join(" ") : text.textContent).replace(/\s+/g, " ").trim();
      });
      results.push({ svg: new XMLSerializer().serializeToString(node), labels: [...new Set(labels.filter(Boolean))], scale: drawing.scale });
    } catch (error) {
      results.push({ error: String(error?.message || error) });
    }
  }
  return results;
}

function renderDiagrams(sources) {
  if (!sources.length) return [];
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "epub-diagrams-"));
  try {
    const asset = rel => pathToFileURL(path.join(ROOT, rel)).href;
    const page = path.join(dir, "page.html");
    fs.writeFileSync(page, `<!doctype html><meta charset="utf-8">
<style>@font-face{font-family:"Noto Sans KR";src:url("${asset("public/fonts/NotoSansKR-VF.ttf")}")}</style>
<script src="${asset("node_modules/mermaid/dist/mermaid.min.js")}"></script>
<body><script>
const sources = ${JSON.stringify(sources).replace(/</g, "\\u003c")};
${drawAll.toString()}
drawAll(sources).then(results => {
  const bytes = new TextEncoder().encode(JSON.stringify(results));
  let binary = "";
  for (const byte of bytes) binary += String.fromCharCode(byte);
  document.body.innerHTML = '<pre id="result">' + btoa(binary) + "</pre>";
});
</script></body>`);
    const run = spawnSync(findBrowser(), [
      "--headless", "--disable-gpu", "--allow-file-access-from-files", `--user-data-dir=${path.join(dir, "profile")}`,
      "--virtual-time-budget=3600000", "--dump-dom", pathToFileURL(page).href,
    ], { encoding: "utf8", maxBuffer: 1 << 30, timeout: 15 * 60 * 1000 });
    const encoded = run.stdout?.match(/<pre id="result">([^<]*)<\/pre>/)?.[1];
    if (!encoded) throw new Error(`the browser drew nothing (exit ${run.status}): ${(run.stderr || "").slice(-800)}`);
    const results = JSON.parse(Buffer.from(encoded, "base64").toString("utf8"));
    const failures = results.flatMap((result, index) => result.error ? [`${sources[index].split("\n")[0]} …: ${result.error}`] : []);
    if (failures.length) throw new Error(`${failures.length} diagrams failed\n${failures.join("\n")}`);
    return results;
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

// ------------------------------------------------------- site HTML -> XHTML

const DROP = ["heading-anchor", "external-mark", "code-toolbar", "chapter-meta", "origin-references", "chapter-source", "pager"];
const UNWRAP = ["code-block", "table-scroll"];
const VOID = new Set(["br", "hr", "img"]);
const ALLOWED = new Set(("a b blockquote br code dd del details div dl dt em figcaption figure h1 h2 h3 h4 h5 h6 hr i img kbd li ol p pre " +
  "s section small span strong sub summary sup table tbody td tfoot th thead tr ul").split(" "));
const ATTRIBUTES = new Set(["id", "href", "src", "alt", "title", "start", "colspan", "rowspan", "class", "style"]);
const MATH_CHARACTERS = new Set(["mi", "mn", "mo", "mtext"]);
const MATH_PLACES = { msub: 2, msup: 2, munder: 2, mover: 2, mfrac: 2, mroot: 2, msubsup: 3, munderover: 3 };
const classes = node => (node.attribs?.class || "").split(/\s+/);

function xhtmlConverter(chapter) {
  const { resolveHref, diagrams } = chapter;
  const children = node => node.children.map(convert).join("");
  const element = (name, attributes, inner) => {
    const list = Object.entries(attributes).filter(([key, value]) => ATTRIBUTES.has(key) && value !== undefined)
      .map(([key, value]) => ` ${key}="${esc(value)}"`).join("");
    return VOID.has(name) ? `<${name}${list}/>` : `<${name}${list}>${inner}</${name}>`;
  };
  // MathML goes through as it is: reading apps draw it themselves. Two repairs,
  // because strict readers reject the whole page: for T_{\max} KaTeX puts an
  // invisible "apply function" sign into an element with a fixed number of
  // places, and for \bmod it puts elements where only characters may stand.
  const verbatim = node => {
    if (node.type === "text") return esc(node.data);
    if (MATH_CHARACTERS.has(node.name)) node.children = [{ type: "text", data: text(node) }];
    const places = MATH_PLACES[node.name];
    const parts = places && node.children.length > places
      ? node.children.filter(child => !(child.name === "mo" && text(child) === "⁡")) : node.children;
    if (places && parts.length !== places) throw new Error(`${chapter.source}: <${node.name}> has ${parts.length} parts, not ${places}`);
    return `<${node.name}${Object.entries(node.attribs).map(([k, v]) => ` ${k}="${esc(v)}"`).join("")}>${parts.map(verbatim).join("")}</${node.name}>`;
  };
  const find = (node, name) => node.name === name ? node : (node.children || []).map(child => find(child, name)).find(Boolean);
  const text = node => node.type === "text" ? node.data : (node.children || []).map(text).join("");

  function convert(node) {
    if (node.type === "text") return esc(node.data);
    if (node.type !== "tag") return "";
    const own = classes(node);
    if (node.name === "button" || own.some(name => DROP.includes(name))) return "";
    if (own.some(name => UNWRAP.includes(name))) return children(node);
    if (own.includes("katex-display")) return `<span class="math-block">${verbatim(find(node, "math"))}</span>`;
    if (own.includes("katex")) return verbatim(find(node, "math"));
    if (own.includes("diagram")) return diagram(text(find(node, "pre")));
    if (node.name === "input" && node.attribs.type === "checkbox") return "checked" in node.attribs ? "☑ " : "☐ ";
    if (node.name === "code") return element("code", {}, esc(text(node)));
    if (!ALLOWED.has(node.name)) throw new Error(`${chapter.source}: <${node.name}> has no EPUB form`);
    const { class: _class, align, href, id, ...rest } = node.attribs;
    if (id) rest.id = chapter.shortId(id);
    if (href !== undefined) rest.href = resolveHref(href);
    if (align) rest.style = `text-align:${align}`;
    // A checklist item already starts with its box.
    if (node.name === "li" && node.children.some(child => child.name === "input" || child.name === "p" && child.children[0]?.name === "input")) rest.style = "list-style:none";
    return element(node.name, rest, VOID.has(node.name) ? "" : children(node));
  }

  function diagram(source) {
    const drawn = diagrams.get(source);
    chapter.diagramCount += 1;
    const labels = drawn.labels.join(", ");
    const alt = `도식 ${chapter.diagramCount}. 적힌 말: ${labels.length > 300 ? `${labels.slice(0, 300)}…` : labels}`;
    return `<figure class="inline-diagram"><img src="diagrams/${drawn.file}" alt="${esc(alt)}"/><figcaption>도식 ${chapter.diagramCount}</figcaption></figure>`
      + `<details class="diagram-source"><summary>도식의 글 원본</summary><pre><code>${esc(source)}</code></pre></details>`;
  }
  return convert;
}

const page = (title, body, extra = "") => `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml"${extra} xml:lang="ko-KR" lang="ko-KR">
<head><meta charset="UTF-8"/><title>${esc(title)}</title><link rel="stylesheet" type="text/css" href="epub.css"/></head>
<body>
${body}
</body>
</html>
`;

// ---------------------------------------------------------------------- book

const SHARED_CSS = `
/* Shared by all volumes; added by scripts/build-epub.mjs. */
.title-page { text-align: center; margin: 15% 0; }
.title-page .edition { color: #52606d; font-size: 0.9em; margin-top: 3em; }
.math-block { display: block; margin: 1em 0; overflow-x: auto; text-align: center; }
.inline-diagram { margin: 1.25em 0; break-inside: avoid; }
.inline-diagram img { display: block; width: auto; max-width: 100%; max-height: 75vh; margin: 0 auto; object-fit: contain; }
.inline-diagram figcaption { margin-top: 0.4em; font-size: 0.9em; }
.diagram-source { font-size: 0.82em; margin: 0 0 1.25em; }
`;

function readBook(entry) {
  const manifest = YAML.parse(fs.readFileSync(path.join(ROOT, entry.manifest), "utf8"));
  const seen = new Set(), chapters = [];
  const parts = manifest.parts.map((part, index) => ({ ...part, file: `part-${pad(index + 1)}.xhtml`, route: `/books/${entry.id}/part-${index + 1}/`,
    chapters: part.chapters.map(name => name.replace(/^next\//, "")).filter(name => !seen.has(name) && seen.add(name)).map(name => {
      const slug = path.basename(name, ".md"), kind = name.split("/")[0];
      const chapter = { source: `${entry.content_root}/${name}`, slug, file: `chapter-${pad(chapters.length)}.xhtml`, route: `/books/${entry.id}/${kind}/${slug}/`, diagramCount: 0 };
      const html = path.join(SITE, chapter.route, "index.html");
      if (!fs.existsSync(html)) throw new Error(`${html} is missing; run npm run build:html first`);
      const $ = load(fs.readFileSync(html, "utf8"));
      chapter.root = $("article.chapter").get(0);
      chapter.diagramSources = $("pre.mermaid").toArray().map(node => $(node).text());
      // Site ids carry the whole heading; inside one file its number is enough.
      const prefix = `${entry.id}-${slug}-`;
      chapter.shortId = id => {
        const number = id.startsWith(prefix) && id.slice(prefix.length).match(/^s\d{3,}/)?.[0];
        if (!number) throw new Error(`${chapter.source}: unexpected id ${id}`);
        return number;
      };
      const plain = node => { const copy = $(node).clone(); copy.find(".heading-anchor,.katex-html,annotation").remove(); return copy.text().replace(/\s+/g, " ").trim(); };
      chapter.title = plain($("article.chapter h1").get(0));
      chapter.sections = $("article.chapter > h2").toArray().map(node => ({ id: chapter.shortId(node.attribs.id), title: plain(node) }));
      chapter.ids = new Set($("article.chapter [id]").toArray().map(node => node.attribs.id));
      chapters.push(chapter);
      return chapter;
    }) }));
  return { entry, manifest, parts, chapters };
}

function partPage(part) {
  const list = items => `<ul>${items.map(item => `<li>${esc(item)}</li>`).join("")}</ul>`;
  const section = (name, title, inner) => `<section class="part-${name}"><h2>${title}</h2>${inner}</section>`;
  const routes = [["straight", "처음부터 곧게 읽기"], ["operations", "운영에서 거꾸로 읽기"], ["source_digging", "소스를 파고들기"]];
  return page(part.title, `<article class="part-opener"><p class="part-kicker">이 부의 약속</p><h1>${esc(part.title)}</h1>
${part.question ? section("question", "이 부의 질문", `<p>${esc(part.question)}</p>`) : ""}
${part.promise ? section("promise", "읽고 나면 할 수 있는 일", `<p>${esc(part.promise)}</p>`) : ""}
${part.prerequisites?.length ? section("prerequisites", "먼저 알고 오면 좋은 것", list(part.prerequisites)) : ""}
${part.routes ? section("routes", "세 가지 독서 경로", routes.filter(([key]) => part.routes[key]).map(([key, title]) => `<section class="part-route"><h3>${title}</h3><p>${esc(part.routes[key])}</p></section>`).join("")) : ""}
${part.exit_artifact ? section("exit-artifact", "남길 산출물", `<p>${esc(part.exit_artifact)}</p>`) : ""}
${part.next_handoff ? section("handoff", "다음 연결", `<p>${esc(part.next_handoff)}</p>`) : ""}</article>`);
}

function buildBook(entry) {
  const book = readBook(entry);
  const { manifest, parts, chapters } = book;
  const date = manifest.date instanceof Date ? manifest.date.toISOString().slice(0, 10) : String(manifest.date);
  const byRoute = new Map([...parts, ...chapters].map(item => [item.route, item]));

  const sources = [...new Set(chapters.flatMap(chapter => chapter.diagramSources))];
  const drawn = renderDiagrams(sources);
  const diagrams = new Map(sources.map((source, index) => [source, { ...drawn[index], file: `diagram-${sha256(source).slice(0, 16)}.svg` }]));

  for (const chapter of chapters) {
    chapter.diagrams = diagrams;
    chapter.resolveHref = href => {
      if (/^(mailto|tel):/.test(href)) return href;
      const url = new URL(href, SITE_URL + chapter.route);
      const target = url.origin === SITE_URL && byRoute.get(url.pathname);
      if (!target) return /^https?:/.test(href) ? href : url.href;
      const id = decodeURIComponent(url.hash.slice(1));
      if (id && !target.ids?.has(id)) throw new Error(`${chapter.source}: ${href} points to a missing section`);
      return id ? `${target === chapter ? "" : target.file}#${target.shortId(id)}` : target.file;
    };
    chapter.xhtml = page(chapter.title, chapter.root.children.map(xhtmlConverter(chapter)).join("").trim());
  }

  const css = fs.readFileSync(path.join(ROOT, path.dirname(entry.manifest), "epub.css"), "utf8") + SHARED_CSS;
  // A font nobody names in the stylesheet would only make the download bigger.
  const fonts = (manifest.fonts || []).filter(font => css.includes(font.href));
  const titlePage = page(manifest.title, `<section class="title-page"><h1>${esc(manifest.title)}</h1><p>${esc(manifest.subtitle)}</p><p>${esc(manifest.series)} ${manifest.volume}권</p><p>${AUTHOR}</p>
<p class="edition">${date} 원고로 만든 전자책입니다. 책은 계속 고쳐집니다.<br/>최신 내용: <a href="${SITE_URL}/books/${entry.id}/">${SITE_URL}/books/${entry.id}/</a></p></section>`);
  const nav = page(manifest.toc_title || "목차", `<nav epub:type="toc" id="toc"><h1>${esc(manifest.toc_title || "목차")}</h1><ol>
${parts.map(part => `<li><a href="${part.file}">${esc(part.title)}</a><ol>
${part.chapters.map(chapter => `<li><a href="${chapter.file}">${esc(chapter.title)}</a>${chapter.sections.length ? `<ol>${chapter.sections.map(section => `<li><a href="${chapter.file}#${section.id}">${esc(section.title)}</a></li>`).join("")}</ol>` : ""}</li>`).join("\n")}
</ol></li>`).join("\n")}
</ol></nav>
<nav epub:type="landmarks" id="landmarks" hidden="hidden"><h2>길잡이</h2><ol><li><a epub:type="toc" href="nav.xhtml">목차</a></li><li><a epub:type="bodymatter" href="${parts[0].file}">본문 시작</a></li></ol></nav>`, ' xmlns:epub="http://www.idpf.org/2007/ops"');

  const spine = [{ id: "title-page", file: "title.xhtml", xhtml: titlePage }, ...parts.flatMap(part => [
    { id: part.file.replace(".xhtml", ""), file: part.file, xhtml: partPage(part) },
    ...part.chapters.map(chapter => ({ id: chapter.file.replace(".xhtml", ""), file: chapter.file, xhtml: chapter.xhtml })),
  ])];
  const meta = (property, value) => `    <meta property="${property}">${esc(value)}</meta>`;
  const opf = `<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" unique-identifier="book-id" version="3.0" xml:lang="ko-KR">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="book-id">${IDENTIFIERS[entry.id]}</dc:identifier>
    <dc:title id="main-title">${esc(manifest.title)}</dc:title>
    <meta refines="#main-title" property="title-type">main</meta>
    <dc:title id="subtitle">${esc(manifest.subtitle)}</dc:title>
    <meta refines="#subtitle" property="title-type">subtitle</meta>
    <dc:creator>${AUTHOR}</dc:creator>
    <meta property="belongs-to-collection" id="series">${esc(manifest.series)}</meta>
    <meta refines="#series" property="collection-type">series</meta>
    <meta refines="#series" property="group-position">${manifest.volume}</meta>
${meta("schema:version", manifest.edition)}
    <dc:language>${esc(manifest.lang)}</dc:language>
    <dc:date>${date}</dc:date>
    <dc:rights>${esc(manifest.rights)}</dc:rights>
    <dc:description>${esc(manifest.description)}</dc:description>
${manifest.subjects.map(subject => `    <dc:subject>${esc(subject)}</dc:subject>`).join("\n")}
${["textual", "visual"].map(mode => meta("schema:accessMode", mode)).join("\n")}
${meta("schema:accessModeSufficient", "textual")}
${["tableOfContents", "structuralNavigation", "alternativeText", "MathML"].map(feature => meta("schema:accessibilityFeature", feature)).join("\n")}
${meta("schema:accessibilityHazard", "none")}
${meta("schema:accessibilitySummary", "본문은 글 중심이며 목차와 제목 계층을 제공한다. 수식은 MathML이고, 도식에는 대체 텍스트와 글 원본이 있다. 넓은 표와 코드 블록은 화면 폭에 따라 가로 스크롤이 필요할 수 있다.")}
${meta("dcterms:modified", `${date}T00:00:00Z`)}
  </metadata>
  <manifest>
    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
    <item id="css" href="epub.css" media-type="text/css"/>
${spine.map(item => `    <item id="${item.id}" href="${item.file}" media-type="application/xhtml+xml"${item.xhtml.includes("<math ") ? ' properties="mathml"' : ""}/>`).join("\n")}
${[...diagrams.values()].map(diagram => `    <item id="${diagram.file.replace(".svg", "")}" href="diagrams/${diagram.file}" media-type="image/svg+xml"/>`).join("\n")}
${fonts.map(font => `    <item id="${font.id}" href="${font.href}" media-type="${font.media_type}"/>`).join("\n")}
  </manifest>
  <spine>
${[spine[0].id, "nav", ...spine.slice(1).map(item => item.id)].map(id => `    <itemref idref="${id}"/>`).join("\n")}
  </spine>
</package>
`;

  const archive = zip([
    ["mimetype", "application/epub+zip"],
    ["META-INF/container.xml", `<?xml version="1.0" encoding="UTF-8"?>\n<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>\n`],
    ["OEBPS/content.opf", opf],
    ["OEBPS/nav.xhtml", nav],
    ["OEBPS/epub.css", css],
    ...spine.map(item => [`OEBPS/${item.file}`, item.xhtml]),
    ...[...diagrams.values()].map(diagram => [`OEBPS/diagrams/${diagram.file}`, `<?xml version="1.0" encoding="UTF-8"?>\n${diagram.svg}\n`]),
    ...fonts.map(font => [`OEBPS/${font.href}`, fs.readFileSync(path.join(ROOT, path.dirname(entry.manifest), font.path))]),
  ]);
  for (const output of EPUB_OUTPUTS[entry.id]) {
    fs.mkdirSync(path.dirname(path.join(ROOT, output)), { recursive: true });
    fs.writeFileSync(path.join(ROOT, output), archive);
  }
  console.log(`${entry.id}: ${parts.length} parts, ${chapters.length} documents, ${diagrams.size} diagrams, ${(archive.length / 1e6).toFixed(1)} MB`);
  return { date, manuscriptSha256: manuscriptDigest(ROOT, entry.manifest, chapters.map(chapter => chapter.source)), epubSha256: sha256(archive) };
}

const wanted = process.argv.slice(2);
const unknown = wanted.filter(id => !EPUB_OUTPUTS[id]);
if (unknown.length) throw new Error(`unknown volume: ${unknown.join(", ")}`);
const editions = readEditions(ROOT);
for (const entry of config.books.filter(book => EPUB_OUTPUTS[book.id] && (!wanted.length || wanted.includes(book.id)))) editions[entry.id] = buildBook(entry);
fs.writeFileSync(path.join(ROOT, EDITIONS_FILE), `${JSON.stringify(editions, null, 2)}\n`);
