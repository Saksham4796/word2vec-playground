import { build, transform } from "esbuild";
import fs from "node:fs/promises";
import path from "node:path";
import { gzipSync } from "node:zlib";
import { createHash } from "node:crypto";
const publicOnly = process.argv.includes("--public-only");
const root = process.cwd(),
  read = (name) => fs.readFile(path.join(root, name), "utf8");
const dataDir = path.join(root, "data/prepared");
const manifest = JSON.parse(await read("data/prepared/manifest.json"));
const workers = {};
for (const [name, file] of [
  ["__EMBEDDING_WORKER__", "src/embedding-worker.js"],
  ["__TRAINING_WORKER__", "src/training-worker.js"],
]) {
  const result = await build({
    entryPoints: [file],
    bundle: true,
    format: "iife",
    target: "es2020",
    minify: true,
    write: false,
  });
  workers[name] = JSON.stringify(result.outputFiles[0].text);
}
const app = await build({
  entryPoints: ["src/main.js"],
  bundle: true,
  format: "iife",
  target: "es2020",
  minify: true,
  write: false,
  define: workers,
});
const js = app.outputFiles[0].text;
let css = await read("src/styles.css");
for (const file of ["src/explorer.css", "src/learning.css"]) {
  try {
    css += "\n" + (await read(file));
  } catch {}
}
css = (await transform(css, { loader: "css", minify: true, target: "es2020" }))
  .code;
const katexCss = await read("node_modules/katex/dist/katex.min.css");
await fs.mkdir("docs/assets/data", { recursive: true });
await fs.mkdir("docs/assets/fonts", { recursive: true });
await fs.mkdir("dist", { recursive: true });
await fs.writeFile("docs/assets/app.js", js);
await fs.writeFile("docs/assets/style.css", css + "\n" + katexCss);
for (const name of await fs.readdir("node_modules/katex/dist/fonts"))
  if (name.endsWith(".woff2"))
    await fs.copyFile(
      "node_modules/katex/dist/fonts/" + name,
      "docs/assets/fonts/" + name,
    );
// KaTeX CSS font declarations list WOFF2 first. Only the supported modern-browser format is needed.
const projectionForValidation = JSON.parse(
  await read("data/prepared/projection.json"),
);
const vocabularyForValidation = JSON.parse(
  await read("data/prepared/vocab.json"),
);
const round6 = (value) => Math.round(value * 1e6) / 1e6;
const basisFingerprint = JSON.stringify({
  mean: projectionForValidation.mean.map(round6),
  components: projectionForValidation.components.map((row) => row.map(round6)),
  explainedVariance: projectionForValidation.explainedVariance.map(round6),
});
const hash = (value) => createHash("sha256").update(value).digest("hex");
const publicManifest = {
  format: manifest.format,
  model: manifest.model,
  sourceModel: manifest.sourceModel,
  count: manifest.count,
  vocabularyCount: manifest.vocabularyCount,
  dimensions: manifest.dimensions,
  dtype: manifest.dtype,
  byteOrder: manifest.byteOrder,
  vectorBytes: manifest.vectorBytes,
  vectorsSha256: manifest.vectorsSha256,
  vocabularySha256: hash(JSON.stringify(vocabularyForValidation)),
  projectionValidation: {
    basisSha256: hash(basisFingerprint),
    decimalPlaces: 6,
    coordinateTolerance: 1e-5,
  },
  source: manifest.source,
  selection: manifest.selection,
  license: manifest.license,
  benchmark: { ...manifest.benchmark },
  text8: manifest.text8,
  files: Object.fromEntries(
    ["benchmark.json", "google-news.w2v", "text8.json"].map((name) => [
      name,
      manifest.files[name],
    ]),
  ),
  publicDistribution: {
    vectorsIncluded: false,
    corpusIncluded: false,
    projectionsIncluded: false,
    computedBenchmarkIncluded: false,
  },
};
delete publicManifest.benchmark.precomputedResults;
await fs.writeFile(
  "docs/assets/data/manifest.json",
  JSON.stringify(publicManifest),
);
await fs.copyFile(
  "data/prepared/benchmark.json",
  "docs/assets/data/benchmark.json",
);
await fs.rm("docs/assets/data/benchmark-results.json", { force: true });
await fs.copyFile(
  "node_modules/katex/LICENSE",
  "docs/assets/KATEX-LICENSE.txt",
);
for (const name of ["THIRD_PARTY_NOTICES.md", "DATA_PROVENANCE.md"]) {
  try {
    await fs.copyFile(name, "docs/" + name);
  } catch {}
}
await fs.mkdir("docs/data/licenses", { recursive: true });
for (const name of await fs.readdir("data/licenses"))
  await fs.copyFile("data/licenses/" + name, "docs/data/licenses/" + name);
await fs.copyFile("LICENSE", "docs/LICENSE");
await fs.writeFile("docs/.nojekyll", "");
const safeJSON = (x) => JSON.stringify(x).replaceAll("<", "\\u003c");
const tag = (id, value) =>
  `<script id="${id}" type="application/json">${safeJSON(value)}</script>`;
const head = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="description" content="Discover the geometry of language. An interactive, mathematically rigorous Word2Vec playground: context windows, genuine Google News embeddings, analogy arithmetic, and controlled Text8 training."><meta name="theme-color" content="#f7f9fc"><title>Word2Vec Playground — Discover the Geometry of Language</title><link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 40 40'%3E%3Crect rx='8' width='40' height='40' fill='%236250bd'/%3E%3Ctext x='20' y='28' text-anchor='middle' font-size='28' fill='white' font-family='Georgia'%3Ev%3C/text%3E%3C/svg%3E">`;
const body =
  '<body><div id="app"></div><noscript>This interactive Word2Vec playground requires JavaScript. All computations run locally.</noscript>';
await fs.writeFile(
  "docs/index.html",
  head +
    '<link rel="stylesheet" href="./assets/style.css"></head>' +
    body +
    tag("app-config", { mode: "public" }) +
    '<script src="./assets/app.js" defer></script></body></html>',
);
if (publicOnly) {
  const treeBytes = async (dir) => {
    let total = 0;
    for (const entry of await fs.readdir(dir, { withFileTypes: true })) {
      const file = path.join(dir, entry.name);
      total += entry.isDirectory()
        ? await treeBytes(file)
        : (await fs.stat(file)).size;
    }
    return total;
  };
  const report = {
    build: "public-only",
    publicBytes: await treeBytes("docs"),
    appJavaScriptBytes: Buffer.byteLength(js),
    restrictedAssetsIncluded: false,
    standaloneRewritten: false,
  };
  await fs.mkdir(".local/deployment", { recursive: true });
  await fs.writeFile(
    ".local/deployment/public-build.json",
    JSON.stringify(report, null, 2),
  );
  console.log(JSON.stringify(report, null, 2));
  process.exit(0);
}
// Offline font resources are inlined. No network requests, including workers.
let offlineKatex = katexCss;
const urls = [
  ...new Set([...katexCss.matchAll(/url\((fonts\/[^)]+)\)/g)].map((m) => m[1])),
];
for (const url of urls) {
  const file = path.join(root, "node_modules/katex/dist", url);
  const ext = path.extname(file).slice(1),
    mime =
      ext === "woff2"
        ? "font/woff2"
        : ext === "woff"
          ? "font/woff"
          : "font/ttf";
  offlineKatex = offlineKatex.replaceAll(
    `url(${url})`,
    `url(data:${mime};base64,${(await fs.readFile(file)).toString("base64")})`,
  );
}
const vocab = JSON.parse(await read("data/prepared/vocab.json")),
  projection = JSON.parse(await read("data/prepared/projection.json"));
const heroWords = [
  "France",
  "Paris",
  "Germany",
  "Berlin",
  "Italy",
  "Rome",
  "Japan",
  "Tokyo",
  "China",
  "Beijing",
  "Spain",
  "Madrid",
  "England",
  "London",
  "Canada",
  "Ottawa",
  "India",
  "Delhi",
  "cat",
  "dog",
  "horse",
  "lion",
  "tiger",
  "elephant",
  "mouse",
  "rabbit",
  "wolf",
  "bear",
  "bird",
  "fish",
  "dolphin",
  "whale",
  "monkey",
  "apple",
  "orange",
  "banana",
  "pear",
  "peach",
  "grape",
  "potato",
  "tomato",
  "carrot",
  "bread",
  "rice",
  "cheese",
  "milk",
  "coffee",
  "tea",
  "doctor",
  "nurse",
  "teacher",
  "engineer",
  "scientist",
  "lawyer",
  "professor",
  "artist",
  "writer",
  "chef",
  "farmer",
].filter((w) => vocab.includes(w));
const hero = {
  vocabulary: heroWords,
  projection: {
    coordinates: heroWords.map((w) => projection.coordinates[vocab.indexOf(w)]),
    explainedVariance: projection.explainedVariance,
  },
};
let assets =
  tag("app-config", {
    mode: "offline",
    modelSha256: manifest.files["google-news.w2v"].sha256,
  }) + tag("hero-data", hero);
for (const name of ["manifest", "benchmark", "benchmark-results", "text8"])
  assets += tag(
    `asset-${name}`,
    JSON.parse(await read(`data/prepared/${name}.json`)),
  );
let notices = await read("THIRD_PARTY_NOTICES.md");
notices += "\n\n" + (await read("node_modules/katex/LICENSE"));
for (const name of await fs.readdir("data/licenses"))
  notices += "\n\n" + name + "\n" + (await read("data/licenses/" + name));
assets += tag("asset-notices", notices);
const packed = await fs.readFile("data/prepared/google-news.w2v");
const compressed = gzipSync(packed, { level: 9 });
assets += `<script id="model-data" type="application/octet-stream">${compressed.toString("base64")}</script>`;
await fs.writeFile(
  "dist/word2vec-playground.html",
  head +
    `<style>${css}\n${offlineKatex}</style></head>` +
    body +
    assets +
    `<script>${js.replaceAll("</script", "<\\/script")}</script></body></html>`,
);
const size = async (dir) =>
  (await fs.readdir(dir, { withFileTypes: true })).reduce(
    async (total, f) =>
      (await total) +
      (f.isDirectory()
        ? await size(path.join(dir, f.name))
        : (await fs.stat(path.join(dir, f.name))).size),
    Promise.resolve(0),
  );
const report = {
  build: "offline and public-safe GitHub Pages",
  offlineBytes: (await fs.stat("dist/word2vec-playground.html")).size,
  publicBytes: await size("docs"),
  rawVectorBytes: 60000000,
  compressedPackageBytes: compressed.length,
  appJavaScriptBytes: Buffer.byteLength(js),
  publicModelDataIncluded: false,
  publicText8Included: false,
};
await fs.writeFile(
  "dist/build-report.json",
  JSON.stringify(report, null, 2) + "\n",
);
console.log(JSON.stringify(report, null, 2));
