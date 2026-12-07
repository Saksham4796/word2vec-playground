import { createLocalAssetCache } from "./data-access.js";
import {
  ScatterPlot,
  COLLECTIONS,
  PALETTE,
  wordCategory,
  drawCoordinates,
  mountCosineGeometry,
} from "./plots.js";
const esc = (v) =>
  String(v).replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const f = (v, n = 4) =>
  v === null || v === undefined ? "undefined" : Number(v).toFixed(n);
const pct = (n, d) => (d ? `${((100 * n) / d).toFixed(1)}%` : "—");
const wordInput = (id, label, value) =>
  `<label class="field" for="${id}">${label}<input id="${id}" data-word list="vocabulary-suggestions" value="${value}" autocomplete="off" spellcheck="false" maxlength="160"></label>`;
const section = (id, kicker, title, description, body) =>
  `<section id="${id}" class="lab-section chapter"><div class="section-heading"><p class="eyebrow">${kicker}</p><h2>${title}</h2><p class="section-intro">${description}</p></div>${body}</section>`;
const metrics = (items) =>
  `<div class="metric-row">${items.map(([label, value]) => `<div class="metric"><span>${label}</span><strong>${value}</strong></div>`).join("")}</div>`;
function validateProjection(p, n = 50000) {
  if (
    !p ||
    p.coordinates?.length !== n ||
    p.mean?.length !== 300 ||
    p.components?.length !== 3 ||
    p.components.some((c) => c.length !== 300) ||
    p.coordinates.some(
      (c) => c.length !== 3 || c.some((x) => !Number.isFinite(x)),
    ) ||
    p.mean.some((x) => !Number.isFinite(x)) ||
    p.components.some((c) => c.some((x) => !Number.isFinite(x))) ||
    p.explainedVariance?.length !== 3 ||
    p.explainedVariance.some((x) => !Number.isFinite(x) || x < 0 || x > 1)
  )
    throw new Error(
      "This model file has missing or invalid map data. Create google-news.w2v again using the setup guide below.",
    );
}
export async function parseOriginalSubset(
  buffer,
  expectedVectorsSha256 = null,
  expectedModelSha256 = null,
  validation = {},
) {
  const digestOf = async (bytes) =>
    Array.from(
      new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)),
      (b) => b.toString(16).padStart(2, "0"),
    ).join("");
  if (
    (expectedVectorsSha256 || expectedModelSha256) &&
    !globalThis.crypto?.subtle
  )
    throw new Error(
      "This browser cannot check the model file. Try opening this page in an up-to-date Chrome, Edge, Firefox, or Safari browser.",
    );
  const wholePackageMatches = expectedModelSha256
    ? (await digestOf(buffer)) === expectedModelSha256
    : false;
  if (buffer.byteLength < 4)
    throw new Error(
      "This file is not a Word2Vec Playground model. Choose google-news.w2v, or follow the setup guide below to create it.",
    );
  const length = new DataView(buffer).getUint32(0, true);
  if (length < 100 || length > 20000000 || length + 4 > buffer.byteLength)
    throw new Error(
      "This file cannot be read as a Word2Vec Playground model. Choose google-news.w2v; a downloaded .gz or .bin file will not work here.",
    );
  let header;
  try {
    header = JSON.parse(
      new TextDecoder().decode(new Uint8Array(buffer, 4, length)),
    );
  } catch {
    throw new Error(
      "This model file appears to be damaged. Create google-news.w2v again using the setup guide below.",
    );
  }
  if (
    header.format !== "word2vec-playground-v1" ||
    header.sourceModel !== "GoogleNews-vectors-negative300" ||
    header.dimensions !== 300 ||
    header.count !== 50000 ||
    header.vocabulary?.length !== 50000
  )
    throw new Error(
      "Choose google-news.w2v created by the tools in the setup guide. It contains the required 50,000 original Google News entries with 300 coordinates each.",
    );
  if (buffer.byteLength !== 4 + length + 50000 * 300 * 4)
    throw new Error(
      "This model file is incomplete or has the wrong size. Create google-news.w2v again using the setup guide below.",
    );
  if (
    new Set(header.vocabulary).size !== 50000 ||
    header.vocabulary.some((w) => typeof w !== "string" || !w)
  )
    throw new Error(
      "This model file does not contain the required 50,000 unique entries. Choose google-news.w2v created using the setup guide below.",
    );
  validateProjection(header.projection);
  if (!/^[a-f0-9]{64}$/.test(header.vectorsSha256 || ""))
    throw new Error(
      "This file is missing information needed to check its contents. Create google-news.w2v again using the setup guide below.",
    );
  if (expectedVectorsSha256 && header.vectorsSha256 !== expectedVectorsSha256)
    throw new Error(
      "This file does not contain the required original Google News vectors. Choose google-news.w2v created using the setup guide below.",
    );
  const bytes = buffer.slice(4 + length);
  if (header.vectorsSha256 && globalThis.crypto?.subtle) {
    const digest = Array.from(
      new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)),
      (b) => b.toString(16).padStart(2, "0"),
    ).join("");
    if (digest !== header.vectorsSha256)
      throw new Error(
        "The original-vector integrity check failed: some model data is damaged or changed. Create google-news.w2v again using the setup guide below.",
      );
  }
  const { expectedVocabularySha256, expectedProjectionBasisSha256 } =
    validation;
  if (expectedModelSha256 && !wholePackageMatches) {
    if (
      !expectedVectorsSha256 ||
      !expectedVocabularySha256 ||
      !expectedProjectionBasisSha256
    )
      throw new Error(
        "This model file does not match the required original Google News data. Create google-news.w2v again using the setup guide below.",
      );
    const vocabularyBytes = new TextEncoder().encode(
      JSON.stringify(header.vocabulary),
    );
    if ((await digestOf(vocabularyBytes)) !== expectedVocabularySha256)
      throw new Error(
        "The vocabulary does not match the required 50,000 words and phrases. Create google-news.w2v again using the setup guide below.",
      );
    const round = (x) => Math.round(x * 1e6) / 1e6;
    const p = header.projection;
    const canonicalBasis = JSON.stringify({
      mean: p.mean.map(round),
      components: p.components.map((c) => c.map(round)),
      explainedVariance: p.explainedVariance.map(round),
    });
    if (
      (await digestOf(new TextEncoder().encode(canonicalBasis))) !==
      expectedProjectionBasisSha256
    )
      throw new Error(
        "The PCA basis does not match the original model’s map. Create google-news.w2v again using the setup guide below.",
      );
  }
  return {
    vocabulary: header.vocabulary,
    vectors: new Float32Array(bytes),
    projection: header.projection,
    manifest: header,
    projectionNeedsValidation: Boolean(
      expectedModelSha256 && !wholePackageMatches,
    ),
  };
}

export function mountExplorer(root, options = {}) {
  root.innerHTML =
    `<datalist id="vocabulary-suggestions"></datalist>` +
    section(
      "explore",
      "Explore / original Google News vectors",
      "A map of meaning. A world to explore.",
      "Every point is a word. Every neighborhood is learned from context. Explore the original 300-dimensional Word2Vec vectors through a shared PCA lens.",
      `
    <div class="model-loader panel" id="model-access"><div><span class="tag">ORIGINAL GOOGLE NEWS · 2013</span><h3>Bring the language landscape into view</h3><p>Explore 50,000 words and phrases from the original Google News model. All 300 float32 coordinates are preserved, and every search includes all 50,000 entries.</p><p class="muted">Choose <strong>google-news.w2v</strong> to explore the model. This file holds the word vectors and their map coordinates. Your browser reads it on this device. Nothing is sent to a server. <a href="#model-setup-guide">Learn how to get the file.</a></p></div><div class="controls"><button class="button" id="load-embeddings">Load original vectors</button><label class="button secondary file-button">Browse files…<input id="model-file" type="file" accept=".w2v" aria-label="Choose your google-news.w2v model file"></label></div><progress id="model-progress" max="100" value="0" hidden aria-label="Loading original model"></progress><p id="model-status" class="status" role="status">The lessons work immediately. Loading the model enables the word map, neighbors, similarity, analogies, benchmark, relationship comparisons, and coordinate inspector.</p>
    <div id="model-local-storage" class="local-storage-controls"><label class="remember-choice"><input type="checkbox" id="remember-model"> Remember this model for future visits</label><p class="caption">Check this before choosing your file to save a copy in this browser (about 64 MB). On your next visit, choose “Load saved model”. Keep the original file in case your browser clears its storage.</p><div class="controls"><button id="load-saved-model" class="button secondary" hidden>Load saved model</button><button id="forget-saved-model" class="button secondary" hidden>Remove saved copy</button></div><p id="model-storage-status" class="caption" role="status"></p></div>
    <details id="model-setup-guide" class="data-setup-guide"><summary>Model preparation guide</summary>
    <p><strong>Already have google-news.w2v?</strong> <a href="#load-embeddings">Go to the upload button</a> and select your file. The word map will open as soon as your browser checks it.</p>
    <p><strong>Need the file?</strong> Follow steps 1–4 on a computer to create it, then return here for step 5. Allow about 1.74 GB for the model download and several GB of free disk space.</p><ol><li><strong>Install Python.</strong> Use 64-bit Python 3.9–3.12. The commands below use <a href="https://www.python.org/downloads/" target="_blank" rel="noreferrer">Python 3.12</a>. If you already have a supported version, replace <code>3.12</code> in the command with your version. On Windows, include the Python launcher when installing.</li><li><strong>Download and extract the tools.</strong> <a href="https://github.com/Saksham4796/word2vec-playground/archive/refs/heads/main.zip" target="_blank" rel="noreferrer">Download the tools ZIP</a>, then extract it. The extracted folder is named <code>word2vec-playground-main</code>. Work from that folder, not from inside the ZIP.</li><li><strong>Open a terminal in that folder.</strong> On Mac or Linux, open Terminal, type <code>cd</code> followed by a space, drag the extracted folder into the window, and press Enter. On Windows, open that folder in File Explorer, type <code>powershell</code> in its address bar, and press Enter. In either case, use the folder that contains <strong>scripts</strong>.</li><li><strong>Run the preparation command below for your system.</strong> Run the command for your computer. It downloads the original Google News model and Text8, checks both sources, and creates the two files used here. It installs its Python dependency (NumPy) automatically. The model download can take a while. Wait for “Preparation complete.”
<p>Mac or Linux</p><code>python3.12 scripts/prepare_local.py</code>
<p>Windows</p><code>py -3.12 scripts/prepare_local.py</code></li><li><strong>Choose the finished files on this website.</strong> Open the extracted folder, then <code>data</code>, then <code>prepared</code>. <a href="#load-embeddings">Go to the upload button</a>, select <strong>Upload Word2Vec (.w2v) File</strong>, and choose <code>google-news.w2v</code> (about 64 MB). When the status says “Ready”, try typing <strong>cat</strong> in <strong>Find a word</strong> and selecting <strong>Add to selection</strong>. For the training lessons, choose <code>text8.json</code> in the <a href="#text8-access">Text8 file section</a>. Both files are read in your browser and are never uploaded.</li></ol><p class="caption"><code>.w2v</code> is this website’s model-file format. Choose the generated <code>google-news.w2v</code>; the original <code>.gz</code> download, an uncompressed <code>.bin</code> file, or a file that has only been renamed will not work in the file picker. If the Python command is not found, check the version you installed and reopen Terminal or PowerShell.</p><p class="caption">Already downloaded the model? The script can use the exact file from the <a href="https://github.com/RaRe-Technologies/gensim-data/releases/download/word2vec-google-news-300/word2vec-google-news-300.gz" target="_blank" rel="noreferrer">Gensim original-model download (1.74 GB)</a>. Run the appropriate command below from the extracted tools folder, replacing the quoted path with the full path to your downloaded file. The script checks it before using it.</p><pre><code># macOS or Linux:
python3.12 scripts/prepare_local.py --model "/Users/YOUR_NAME/Downloads/word2vec-google-news-300.gz"

# Windows PowerShell:
py -3.12 scripts/prepare_local.py --model "C:/Users/YOUR_NAME/Downloads/word2vec-google-news-300.gz"</code></pre><p class="caption">Permission to redistribute the Google News vectors has not been established, so this website asks you to prepare and open your own copy. The download and preparation happen on your computer. <a href="https://code.google.com/archive/p/word2vec/" target="_blank" rel="noreferrer">Original Word2Vec project</a> · <a href="https://github.com/Saksham4796/word2vec-playground/blob/main/DATA_PROVENANCE.md" target="_blank" rel="noreferrer">Data sources and detailed preparation instructions</a>.</p></details></div>
    <div id="map-setup" class="model-required-notice"><p><strong>The map is waiting for a model.</strong> If you have <code>google-news.w2v</code>, <a href="#model-access">go to the model upload</a> and choose it. If you need the file, <a href="#model-setup-guide">open the model preparation guide</a>. The search and map controls turn on when the file is ready.</p></div>
    <fieldset class="model-controls" disabled><div class="panel"><div class="controls">${wordInput("space-word", "Find a word · case-sensitive", "king")}<button class="button" id="space-add">Add to selection</button><label class="field">Collection<select id="space-collection"><option value="all">All 50,000 entries</option><option value="selection">My selection</option>${Object.keys(
      COLLECTIONS,
    )
      .map((c) => `<option>${esc(c)}</option>`)
      .join(
        "",
      )}</select></label><label class="field">View<select id="space-dimension"><option value="2">2D · PC1 / PC2</option><option value="3">3D · PC1 / PC2 / PC3</option></select></label></div><div class="plot-toolbar"><span id="space-caption" class="muted">One point per original vocabulary entry</span><div class="controls"><button class="button secondary small" id="space-reset">Reset view</button><button class="button secondary small" id="space-export">Save PNG</button></div></div><div id="embedding-space" class="space-scene"></div><div id="space-selected" class="selected-words"></div><p id="pca-variance" class="caption"></p><p class="caption">Drag to pan in 2D or rotate in 3D. Scroll or use +/− to zoom. Select a point to inspect it. PCA is a lossy view: proximity here is not a similarity score. Every reported similarity is computed in 300 dimensions. All axes use an equal geometric scale.</p><p id="space-error" class="error" role="alert"></p></div></fieldset>`,
    ) +
    section(
      "neighbors",
      "Explore / neighborhoods",
      "Who keeps similar company?",
      "Search every included word, then compare the closest directions. Related contexts can bring synonyms, antonyms, and topical associates into the same neighborhood.",
      `
    <fieldset class="model-controls" disabled><div class="panel"><div class="controls">${wordInput("neighbor-word", "Query word", "cat")}<label class="field">Neighbors<select id="neighbor-count"><option>5</option><option selected>10</option><option>20</option><option>40</option></select></label><label class="field">Ranking<select id="neighbor-order"><option value="nearest">Most cosine-similar</option><option value="least">Least cosine-similar</option></select></label><button class="button" id="find-neighbors">Find neighbors</button></div><p id="neighbor-error" class="error" role="alert"></p><div class="grid-two"><div id="neighbor-results" class="results-area"><p class="empty-state"><a href="#model-access">Load your Google News model</a>, then enter a word and select “Find neighbors.”</p></div><div><div id="neighbor-plot" class="space-scene compact-scene"></div><p class="caption">Global PCA, focused on the returned neighborhood. The query itself is excluded from the ranking.</p></div></div><p class="caption">Least-similar words are not reliable “opposites.” In particular, <em>good</em> and <em>bad</em> can share contexts and therefore point in similar directions.</p></div></fieldset>`,
    ) +
    section(
      "similarity",
      "Explore / cosine laboratory",
      "Similar direction. Different meaning.",
      "Cosine compares orientation, not length. Measure an actual pair in 300 dimensions, then separate the geometry from the language in a draggable illustration.",
      `
    <div class="grid-two"><fieldset class="model-controls" disabled><div class="panel"><h3>Original-vector comparison</h3><div class="controls">${wordInput("similarity-a", "First word", "cat")}${wordInput("similarity-b", "Second word", "dog")}<button class="button" id="compare-vectors">Compare</button></div><div class="formula">\\(\\operatorname{cos}(u,v)=\\frac{u^\\top v}{\\lVert u\\rVert_2\\lVert v\\rVert_2}\\)</div><div id="similarity-results" class="results-area"><p class="empty-state"><a href="#model-access">Load your Google News model</a>, then enter two words and select “Compare.”</p></div><p id="similarity-error" class="error" role="alert"></p><p class="caption">For unit vectors, squared Euclidean distance is \\(2-2\\cos\\theta\\). Raw-vector Euclidean distance also depends on vector length.</p></div></fieldset><div class="panel"><span class="tag">ILLUSTRATIVE GEOMETRY · NOT PRETRAINED DATA</span><h3>A direction you can feel</h3><p class="muted">Drag either endpoint, or adjust its coordinates below.</p><div id="cosine-illustration"></div></div></div>
    <fieldset class="model-controls" disabled><div class="panel"><h3>Pairwise similarity</h3><div class="controls"><label class="field wide">Words, separated by commas<input id="matrix-words" value="cat, dog, car, king, queen, man, woman" maxlength="1200"></label><button id="compute-matrix" class="button secondary">Compare word set</button></div><div id="similarity-matrix" class="table-scroll"></div><p id="matrix-error" class="error" role="alert"></p></div></fieldset>`,
    ) +
    section(
      "analogies",
      "Explore / vector arithmetic",
      "Can a relationship become a direction?",
      "Build a candidate direction by subtracting one word vector and adding another. The answer is the nearest eligible vector in the original 300-dimensional space.",
      `
    <div class="model-required-notice"><p>To try an analogy, first <a href="#model-access">upload your Word2Vec model</a>. If you need <strong>google-news.w2v</strong>, follow the <a href="#model-setup-guide">model preparation guide</a>. The file stays in your browser.</p></div><fieldset class="model-controls" disabled><div class="panel analogy-panel"><div class="controls analogy-equation">${wordInput("analogy-a", "Start with", "king")}<span class="math-operator">−</span>${wordInput("analogy-b", "Subtract", "man")}<span class="math-operator">+</span>${wordInput("analogy-c", "Add", "woman")}<span class="math-operator">≈</span><div class="analogy-answer" id="analogy-answer">?</div></div><div class="controls"><label class="field">Input arithmetic<select id="analogy-normalization"><option value="normalized">Unit-normalized input vectors</option><option value="raw">Original raw input vectors</option></select></label><label class="field">View<select id="analogy-dimension"><option value="2">2D projection</option><option value="3">3D projection</option></select></label><button class="button" id="solve-analogy">Compute analogy</button><button class="button secondary" id="animate-analogy">Show steps</button><button class="button secondary" data-analogy="Paris,France,Germany">Capital / country</button><button class="button secondary" data-analogy="bigger,big,small">Comparative</button><button class="button secondary" data-analogy="king,banana,woman">Try a mismatch</button></div><p id="analogy-error" class="error" role="alert"></p><div class="grid-two"><div><div id="analogy-plot" class="space-scene"></div><div id="analogy-legend" class="plot-legend"></div><p id="analogy-step" class="caption" aria-live="polite">Choose three words and select “Compute analogy.” Then select “Show steps” to follow the arrows.</p></div><div><div id="analogy-results" class="results-area"><p class="empty-state">After the model is loaded, select “Compute analogy” to see its closest matches.</p></div></div></div><details><summary>How the arithmetic and projection work</summary><p>For an expression <em>a − b + c</em>, raw arithmetic uses \\(q=v_a-v_b+v_c\\). Normalized-input arithmetic replaces each input with its own unit vector first. Candidates are ranked by \\(\\cos(q,v_w)\\), excluding the three input entries. This normalization choice can change the answer.</p><p>The three arrows are the actual PCA-projected displacement vectors. A point uses \\(P^\\top(v-\\mu)\\); a displacement uses \\(P^\\top\\Delta v\\) with no second subtraction of the mean. The two-dimensional drawing uses one global PCA basis and an equal scale on both axes. Candidate points show their original raw vectors, while normalized-input arithmetic operates on unit inputs. Cosine ranks directions and does not require the query endpoint to coincide with a candidate, even in the full 300-dimensional space: their lengths can differ. PCA discards most information and can further change their apparent proximity.</p><p>Analogies are an empirical regularity, not an identity. A famous example can fail; so can a relationship that makes sense to a person. Read the <a href="https://arxiv.org/abs/1310.4546" target="_blank" rel="noreferrer">original compositionality paper</a>.</p></details></div></fieldset>`,
    ) +
    section(
      "benchmark",
      "Explore / original analogy benchmark",
      "Let the benchmark challenge the intuition.",
      "Explore the original semantic and syntactic questions. Evaluate actual predictions against the published answers, including the failures.",
      `
    <fieldset class="model-controls" disabled><div class="panel"><div class="controls"><label class="field">Category<select id="benchmark-category"></select></label><label class="field">Question<select id="benchmark-question"></select></label></div><div id="benchmark-prompt" class="benchmark-prompt"></div><div class="controls"><label class="field">Your prediction<input id="benchmark-guess" data-word list="vocabulary-suggestions" spellcheck="false"></label><button class="button" id="benchmark-check">Reveal and compute</button><button class="button secondary" id="benchmark-visualize">Show vector arithmetic</button></div><div id="benchmark-single"></div><p id="benchmark-error" class="error" role="alert"></p><hr><div class="controls"><label class="field">Evaluation scope<select id="benchmark-scope"><option value="25">First 25 questions in category</option><option value="100">First 100 questions in category</option><option value="category">Complete selected category</option><option value="all">All benchmark categories</option></select></label><button class="button" id="benchmark-run">Evaluate</button><button class="button secondary" id="benchmark-cancel" disabled>Cancel</button><button class="button secondary" id="benchmark-precomputed">View full verified evaluation</button></div><p id="benchmark-coverage" class="caption"><a href="#model-access">Load your Google News model</a> to evaluate the benchmark questions.</p><progress id="benchmark-progress" max="100" value="0" hidden aria-label="Benchmark progress"></progress><p id="benchmark-evaluation-source" class="caption"></p><div id="benchmark-results" aria-live="polite"></div><div id="benchmark-examples"></div><p class="caption">Scoring uses unit-normalized inputs and exact cosine across all 50,000 candidates. Inputs are excluded. Case is preserved with no lowercase fallback; a question is eligible only if all four entries are present. Top-1 and top-5 accuracy divide by eligible evaluated questions. Benchmark vocabulary was deliberately prioritized during subset construction. These scores are not comparable to evaluation over the complete three-million-entry model. Unlike the <a href="https://github.com/tmikolov/word2vec/blob/master/compute-accuracy.c" target="_blank" rel="noreferrer">original evaluator</a>, this interface preserves original capitalization.</p></div></fieldset>`,
    ) +
    section(
      "relationships",
      "Explore / relational structure",
      "Do transformations point the same way?",
      "Compare differences between actual word vectors. Approximately parallel directions can reveal a shared relationship, while a weak match is useful evidence too.",
      `
    <fieldset class="model-controls" disabled><div class="panel"><div class="controls"><label class="field wide">Pairs · one source → target per line<textarea id="relationship-pairs" rows="4" spellcheck="false">France, Paris\nGermany, Berlin\nItaly, Rome\nJapan, Tokyo</textarea></label><button class="button" id="compare-relationships">Compare directions</button></div><p id="relationship-error" class="error" role="alert"></p><div class="grid-two"><div id="relationship-plot" class="space-scene compact-scene"></div><div><div id="relationship-matrix" class="table-scroll"><p class="caption"><a href="#model-access">Load your Google News model</a> to compare these pairs.</p></div><p class="caption">Matrix entries are cosines between the original 300-dimensional displacement vectors. Arrows share an origin to compare directions. Global PCA may hide or exaggerate their apparent parallelism.</p></div></div></div></fieldset>`,
    ) +
    section(
      "inspector",
      "Explore / look inside a vector",
      "Three hundred coordinates. No secret labels.",
      "Inspect every original value. Meaning is distributed across dimensions; a coordinate is not a universal “royalty,” “gender,” or “animal” axis.",
      `
    <fieldset class="model-controls" disabled><div class="panel"><div class="controls">${wordInput("inspector-word", "Inspect word", "king")}${wordInput("inspector-compare", "Optional comparison", "queen")}<button class="button" id="inspect-vector">Inspect coordinates</button></div><p id="inspector-error" class="error" role="alert"></p><div id="inspector-stats"><p class="caption"><a href="#model-access">Load your Google News model</a> to inspect a word’s 300 coordinates.</p></div><canvas id="coordinate-chart" class="coordinate-chart" height="210" role="img" aria-label="All 300 original coordinates, also available in the accessible table below"></canvas><div id="coordinate-legend" class="caption"></div><details><summary>Coordinate distribution</summary><div id="coordinate-distribution" class="histogram"></div></details><details><summary>All 300 original float32 values</summary><div id="coordinate-values" class="table-scroll coordinate-table"></div></details></div></fieldset>`,
    );
  const $ = (s) => root.querySelector(s),
    $$ = (s) => [...root.querySelectorAll(s)];
  let worker = null,
    requestId = 0,
    model = null,
    loading = null,
    benchmarkRequest = null,
    analogyResult = null,
    animation = null,
    selected = new Set([
      "king",
      "queen",
      "man",
      "woman",
      "France",
      "Paris",
      "Germany",
      "Berlin",
      "cat",
      "dog",
    ]),
    showAll = false;
  const pending = new Map();
  const publicMode =
    options.publicMode ?? !document.getElementById("model-data");
  const cache = createLocalAssetCache(
    `google-news-${(options.expectedVectorsSha256 || "original").slice(0, 12)}`,
  );
  let importedFile = null;
  $("#model-local-storage").hidden = !publicMode;
  $("#benchmark-precomputed").hidden = !options.loadBenchmarkResults;
  if (publicMode)
    $("#load-embeddings").textContent = "Upload Word2Vec (.w2v) File";

  async function refreshSavedState() {
    if (!publicMode) return;
    if (!cache.available) {
      $("#remember-model").disabled = true;
      $("#model-storage-status").textContent =
        "This browser cannot save the model between visits. You can still choose google-news.w2v each time you open the site.";
      return;
    }
    try {
      const info = await cache.info();
      $("#load-saved-model").hidden = !info;
      $("#load-saved-model").disabled = Boolean(model);
      $("#forget-saved-model").hidden = !info;
      $("#model-storage-status").textContent = info
        ? `Saved in this browser · ${(info.bytes / 1000000).toFixed(1)} MB. Select “Load saved model” on a future visit. The file is checked again each time.`
        : "No model is saved in this browser.";
    } catch (error) {
      $("#remember-model").disabled = true;
      $("#model-storage-status").textContent =
        `This browser could not save a copy: ${error.message} You can still choose the model file each visit.`;
    }
  }
  async function saveImportedFile() {
    if (!importedFile || !$("#remember-model").checked) return;
    $("#model-storage-status").textContent =
      "Saving a copy in this browser for future visits…";
    try {
      await cache.save(importedFile);
      await refreshSavedState();
    } catch (error) {
      $("#model-storage-status").textContent =
        `You can use the model now, but this browser could not save a copy for next time: ${error.message}`;
    }
  }
  refreshSavedState();
  function rpc(type, payload = {}, progress) {
    if (!worker)
      throw new Error(
        "Choose google-news.w2v in Explore before using this tool.",
      );
    const id = ++requestId;
    const promise = new Promise((resolve, reject) =>
      pending.set(id, { resolve, reject, progress }),
    );
    worker.postMessage({ id, type, payload });
    promise.requestId = id;
    return promise;
  }
  const rpcInit = (data) => {
    worker?.terminate();
    worker = options.createEmbeddingWorker();
    worker.onmessage = ({ data }) => {
      const p = pending.get(data.id);
      if (!p) return;
      if (data.progress) p.progress?.(data.progress);
      else {
        pending.delete(data.id);
        data.error ? p.reject(new Error(data.error)) : p.resolve(data.result);
      }
    };
    worker.onerror = (e) => {
      for (const p of pending.values())
        p.reject(
          new Error(e.message || "The browser stopped the calculation. Refresh the page and choose the model file again."),
        );
      pending.clear();
    };
    const id = ++requestId;
    const promise = new Promise((resolve, reject) =>
      pending.set(id, { resolve, reject }),
    );
    worker.postMessage(
      {
        id,
        type: "init",
        payload: {
          vocabulary: data.vocabulary,
          vectors: data.vectors.buffer,
          dimensions: 300,
          projection: data.projection,
          verifyProjection: data.projectionNeedsValidation,
        },
      },
      [data.vectors.buffer],
    );
    return promise;
  };
  const spacePlot = new ScatterPlot($("#embedding-space"), {
    onSelect: (word) => {
      addWord(word);
      $("#neighbor-word").value = word;
      $("#inspector-word").value = word;
      findNeighbors();
      inspect();
    },
  });
  const neighborPlot = new ScatterPlot($("#neighbor-plot"), {
    onSelect: (word) => {
      $("#neighbor-word").value = word;
      findNeighbors();
    },
  });
  const analogyPlot = new ScatterPlot($("#analogy-plot"));
  const relationPlot = new ScatterPlot($("#relationship-plot"));
  mountCosineGeometry($("#cosine-illustration"));
  function setStatus(message, loaded = 0, total = 0) {
    $("#model-status").textContent = message;
    $("#model-progress").hidden = !total;
    $("#model-progress").value = total ? (loaded / total) * 100 : 0;
  }
  async function install(data) {
    if (data.vocabulary?.length !== 50000 || data.vectors?.length !== 15000000)
      throw new Error(
        "Choose google-news.w2v created using the setup guide. The explorer needs all 50,000 original entries and their 300 coordinates.",
      );
    validateProjection(data.projection);
    setStatus(
      "Checking the model file and getting the explorer ready…",
      99,
      100,
    );
    await rpcInit(data);
    model = {
      vocabulary: data.vocabulary,
      projection: data.projection,
      manifest: data.manifest,
      index: new Map(data.vocabulary.map((w, i) => [w, i])),
    };
    $$(".model-controls").forEach((el) => (el.disabled = false));
    $("#load-embeddings").textContent = "Original vectors loaded";
    $("#load-embeddings").disabled = true;
    $("#model-file").disabled = true;
    $("#load-saved-model").disabled = true;
    $$(".model-required-notice").forEach((el) => (el.hidden = true));
    $("#model-progress").hidden = true;
    setStatus(
      "Ready · 50,000 original entries · 300 dimensions. Every search uses all 50,000 entries. Your file stays in this browser.",
    );
    selected = new Set([...selected].filter((w) => model.index.has(w)));
    showAll = true;
    renderSpace();
    renderSelected();
    const ev = data.projection.explainedVariance || [];
    $("#pca-variance").textContent =
      `Global PCA explained variance: ${ev.map((v, i) => `PC${i + 1} ${(100 * v).toFixed(2)}%`).join(" · ")}. ${ev.length ? `The first two components retain ${(100 * (ev[0] + ev[1])).toFixed(2)}% of total variance.` : ""}`;
    options.onModelLoaded?.(model);
    updateBenchmarkCoverage();
    await Promise.allSettled([
      findNeighbors(),
      compareVectors(),
      solveAnalogy(),
      inspect(),
      compareRelations(),
      computeMatrix(),
    ]);
  }
  async function load() {
    if (model) return model;
    if (loading) return loading;
    loading = (async () => {
      try {
        $("#load-embeddings").disabled = true;
        setStatus("Opening the Google News model…");
        if (!options.loadPreparedData)
          throw new Error(
            "Choose google-news.w2v from your computer to use the explorer. If you need the file, follow “First time? Create the model file” below.",
          );
        const data = await options.loadPreparedData((p) =>
          setStatus(
            p.message || "Loading original vectors…",
            p.loaded,
            p.total,
          ),
        );
        await install(data);
        return model;
      } catch (e) {
        setStatus(e.message);
        $("#load-embeddings").disabled = false;
        throw e;
      } finally {
        loading = null;
      }
    })();
    return loading;
  }
  $("#load-embeddings").addEventListener("click", () => {
    if (publicMode) $("#model-file").click();
    else load().catch(() => {});
  });
  $("#model-file").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    try {
      setStatus("Checking your model file. It stays in this browser…");
      await install(
        await parseOriginalSubset(
          await file.arrayBuffer(),
          options.expectedVectorsSha256,
          options.expectedModelSha256,
          options,
        ),
      );
      importedFile = file;
      await saveImportedFile();
    } catch (error) {
      setStatus(error.message);
    }
  });
  $("#remember-model").addEventListener("change", async () => {
    if ($("#remember-model").checked) await saveImportedFile();
    else {
      try {
        await cache.remove();
        await refreshSavedState();
      } catch (error) {
        $("#model-storage-status").textContent = error.message;
      }
    }
  });
  $("#load-saved-model").addEventListener("click", async () => {
    $("#load-saved-model").disabled = true;
    try {
      setStatus("Checking the model saved in this browser…");
      const saved = await cache.read();
      if (!saved)
        throw new Error(
          "This browser no longer has a saved copy. Choose your google-news.w2v file again.",
        );
      await install(
        await parseOriginalSubset(
          saved.buffer,
          options.expectedVectorsSha256,
          options.expectedModelSha256,
          options,
        ),
      );
    } catch (error) {
      setStatus(error.message);
      $("#load-saved-model").disabled = false;
    }
  });
  $("#forget-saved-model").addEventListener("click", async () => {
    try {
      await cache.remove();
      $("#remember-model").checked = false;
      await refreshSavedState();
    } catch (error) {
      $("#model-storage-status").textContent = error.message;
    }
  });
  function autocomplete(el) {
    if (!model) return;
    const q = el.value;
    const matches = [];
    for (const word of model.vocabulary) {
      if (word.startsWith(q)) {
        matches.push(word);
        if (matches.length === 30) break;
      }
    }
    $("#vocabulary-suggestions").innerHTML = matches
      .map((w) => `<option value="${esc(w)}"></option>`)
      .join("");
  }
  $$("[data-word]").forEach((el) => {
    el.addEventListener("input", () => autocomplete(el));
    el.addEventListener("focus", () => autocomplete(el));
  });
  function point(word, group = 0, label = false) {
    const index = model.index.get(word);
    return index === undefined
      ? null
      : { word, point: model.projection.coordinates[index], group, label };
  }
  function renderSpace() {
    if (!model) return;
    const collection = $("#space-collection").value;
    let words =
      collection === "all"
        ? model.vocabulary
        : collection === "selection"
          ? [...selected]
          : COLLECTIONS[collection] || [];
    const points = words
      .map((w) =>
        point(
          w,
          Math.max(0, Object.keys(COLLECTIONS).indexOf(wordCategory(w))) %
            PALETTE.length,
        ),
      )
      .filter(Boolean);
    spacePlot.setData(points, { selected: [...selected] });
    $("#space-caption").textContent =
      `${points.length.toLocaleString()} points · ${collection === "all" ? "complete included vocabulary" : collection === "selection" ? "selected words" : "curated " + collection.toLowerCase() + " collection"}`;
  }
  function renderSelected() {
    $("#space-selected").innerHTML = [...selected]
      .map(
        (w) =>
          `<button class="word-chip" data-remove-word="${esc(w)}" aria-label="Remove ${esc(w)} from selection">${esc(w)} <span aria-hidden="true">×</span></button>`,
      )
      .join("");
    $$("[data-remove-word]").forEach(
      (b) =>
        (b.onclick = () => {
          selected.delete(b.dataset.removeWord);
          renderSelected();
          renderSpace();
        }),
    );
  }
  function addWord(word) {
    if (!model?.index.has(word))
      throw new Error(
        `“${word}” is not in this model’s vocabulary. Capitalization matters: try a suggestion from the search box.`,
      );
    selected.add(word);
    $("#space-collection").value = "selection";
    renderSelected();
    renderSpace();
  }
  const run = async (errorId, fn, button) => {
    const el = $(errorId),
      version = (el.requestVersion || 0) + 1;
    el.requestVersion = version;
    el.textContent = "";
    if (button) button.disabled = true;
    try {
      return await fn();
    } catch (e) {
      if (el.requestVersion === version) el.textContent = e.message;
      return null;
    } finally {
      if (button && el.requestVersion === version) button.disabled = false;
    }
  };
  $("#space-add").onclick = () =>
    run("#space-error", () => addWord($("#space-word").value.trim()));
  $("#space-word").addEventListener("keydown", (e) => {
    if (e.key === "Enter") $("#space-add").click();
  });
  $("#space-collection").onchange = renderSpace;
  $("#space-dimension").onchange = (e) =>
    spacePlot.setDimension(e.target.value);
  $("#space-reset").onclick = () => spacePlot.reset();
  $("#space-export").onclick = () => spacePlot.export();
  function rankingTable(rows) {
    return `<div class="table-scroll"><table class="ranking-table"><thead><tr><th scope="col">Rank / word</th><th scope="col">Cosine</th><th scope="col">Distance</th><th scope="col">‖v‖</th></tr></thead><tbody>${rows.map((r, i) => `<tr><th scope="row"><span class="rank-number">${i + 1}</span> ${esc(r.word)}<small>${esc(wordCategory(r.word))}</small></th><td><span class="score-bar" style="--score:${Math.max(0, r.cosine) * 100}%">${f(r.cosine)}</span></td><td>${f(r.distance, 3)}</td><td>${f(r.norm, 3)}</td></tr>`).join("")}</tbody></table></div>`;
  }
  async function findNeighbors() {
    return run(
      "#neighbor-error",
      async () => {
        const word = $("#neighbor-word").value.trim(),
          k = Number($("#neighbor-count").value),
          least = $("#neighbor-order").value === "least";
        $("#neighbor-results").innerHTML =
          '<p class="muted">Comparing all 50,000 entries…</p>';
        const results = await rpc("neighbors", { word, k, least });
        $("#neighbor-results").innerHTML = rankingTable(results);
        neighborPlot.setData(
          [point(word, 1, true), ...results.map((r) => point(r.word))],
          { selected: [word] },
        );
      },
      $("#find-neighbors"),
    );
  }
  $("#find-neighbors").onclick = findNeighbors;
  $("#neighbor-count").onchange = findNeighbors;
  $("#neighbor-order").onchange = findNeighbors;
  $("#neighbor-word").addEventListener("keydown", (e) => {
    if (e.key === "Enter") findNeighbors();
  });
  async function compareVectors() {
    return run(
      "#similarity-error",
      async () => {
        const result = await rpc("similarity", {
          a: $("#similarity-a").value.trim(),
          b: $("#similarity-b").value.trim(),
        });
        $("#similarity-results").innerHTML =
          metrics([
            ["Cosine similarity", f(result.cosine)],
            ["Angle", f(result.angle, 1) + "°"],
            ["Dot product", f(result.dot)],
            ["Euclidean distance", f(result.distance)],
            ["‖" + esc(result.a) + "‖", f(result.norms[0])],
            ["‖" + esc(result.b) + "‖", f(result.norms[1])],
          ]) +
          `<p class="numerical-substitution">${f(result.dot)} / (${f(result.norms[0])} × ${f(result.norms[1])}) = ${f(result.cosine)}</p>`;
      },
      $("#compare-vectors"),
    );
  }
  $("#compare-vectors").onclick = compareVectors;
  function heatmap(words, values) {
    return `<table class="similarity-heatmap"><thead><tr><th></th>${words.map((w) => `<th scope="col">${esc(w)}</th>`).join("")}</tr></thead><tbody>${values.map((row, i) => `<tr><th scope="row">${esc(words[i])}</th>${row.map((v) => `<td style="background:color-mix(in srgb, ${v < 0 ? "#bc6754" : "#5c77ba"} ${Math.abs(v || 0) * 42}%, transparent)" title="${esc(words[i])}: ${f(v)}">${f(v, 3)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  }
  async function computeMatrix() {
    return run(
      "#matrix-error",
      async () => {
        const words = [
          ...new Set(
            $("#matrix-words")
              .value.split(",")
              .map((w) => w.trim())
              .filter(Boolean),
          ),
        ];
        if (words.length < 2 || words.length > 12)
          throw new Error("Choose between 2 and 12 unique words.");
        const data = await rpc("matrix", { words });
        $("#similarity-matrix").innerHTML = heatmap(data.words, data.values);
      },
      $("#compute-matrix"),
    );
  }
  $("#compute-matrix").onclick = computeMatrix;
  function drawAnalogy(step = 3) {
    if (!analogyResult) return;
    const r = analogyResult,
      colors = [PALETTE[0], PALETTE[2], PALETTE[1]],
      labels = [r.a, "− " + r.b, "+ " + r.c];
    const chain = [r.origin, ...r.points],
      arrows = [];
    for (let i = 0; i < Math.min(step, 3); i++)
      arrows.push({
        from: chain[i],
        to: chain[i + 1],
        color: colors[i],
        label: String(i + 1),
      });
    const points = r.candidates.slice(0, 5).map((c, i) => ({
      ...point(c.word, 3, i === 0),
      color: i === 0 ? PALETTE[3] : "#a4a9b9",
    }));
    for (let i = 0; i < Math.min(step, 3); i++)
      points.push({
        word: i === 2 ? "computed q" : i === 1 ? `${r.a} − ${r.b}` : r.a,
        point: r.points[i],
        color: colors[i],
        label: true,
      });
    points.push({
      word: "vector origin",
      point: r.origin,
      color: "#a4a9b9",
      label: true,
    });
    analogyPlot.setData(points, {
      selected: step >= 3 ? ["computed q", r.candidates[0]?.word] : [],
      arrows,
    });
    $("#analogy-legend").innerHTML = labels
      .map(
        (label, i) =>
          `<span><i style="background:${colors[i]}"></i>${i + 1} · ${esc(label)}</span>`,
      )
      .join("");
    $("#analogy-step").textContent = [
      "Start at the projected vector origin.",
      "1 · Look up " +
        r.a +
        (r.normalized ? " and normalize its input vector." : "."),
      "2 · Subtract " + r.b + " using its actual projected displacement.",
      "3 · Add " +
        r.c +
        ". Rank the resulting direction against all 50,000 vectors.",
    ][step];
  }
  async function solveAnalogy() {
    return run(
      "#analogy-error",
      async () => {
        if (animation) clearInterval(animation);
        const a = $("#analogy-a").value.trim(),
          b = $("#analogy-b").value.trim(),
          c = $("#analogy-c").value.trim(),
          normalized = $("#analogy-normalization").value === "normalized";
        $("#analogy-answer").textContent = "…";
        const result = await rpc("analogy", { a, b, c, normalized, k: 10 });
        analogyResult = result;
        $("#analogy-answer").textContent =
          result.candidates[0]?.word || "undefined";
        $("#analogy-results").innerHTML =
          `<p class="caption">Actual candidates · inputs excluded · ${normalized ? "normalized-input" : "raw-vector"} arithmetic</p>` +
          rankingTable(result.candidates);
        drawAnalogy();
      },
      $("#solve-analogy"),
    );
  }
  $("#solve-analogy").onclick = solveAnalogy;
  $("#analogy-normalization").onchange = solveAnalogy;
  $("#analogy-dimension").onchange = (e) =>
    analogyPlot.setDimension(e.target.value);
  $("#animate-analogy").onclick = async () => {
    if (!analogyResult) await solveAnalogy();
    if (!analogyResult) return;
    if (animation) clearInterval(animation);
    let step = 0;
    drawAnalogy(step);
    animation = setInterval(() => {
      drawAnalogy(++step);
      if (step === 3) {
        clearInterval(animation);
        animation = null;
      }
    }, 1000);
  };
  $$("[data-analogy]").forEach(
    (b) =>
      (b.onclick = () => {
        const values = b.dataset.analogy.split(",");
        ["a", "b", "c"].forEach(
          (key, i) => ($("#analogy-" + key).value = values[i]),
        );
        solveAnalogy();
      }),
  );
  const categories = options.benchmark?.categories || [];
  $("#benchmark-category").innerHTML = categories
    .map(
      (c, i) =>
        `<option value="${i}">${esc(c.name)} · ${c.questions.length} questions</option>`,
    )
    .join("");
  const category = () =>
    categories[Number($("#benchmark-category").value)] || {
      name: "Unavailable",
      kind: "semantic",
      questions: [],
    };
  const question = () =>
    category().questions[Number($("#benchmark-question").value)] || null;
  function renderQuestion() {
    const q = question();
    $("#benchmark-prompt").innerHTML = q
      ? `<span>${esc(q[0])}</span><small>is to</small><span>${esc(q[1])}</span><small>as</small><span>${esc(q[2])}</span><small>is to</small><span class="unknown-word">?</span>`
      : "The analogy questions could not be loaded. Refresh the page to try again.";
    $("#benchmark-single").textContent = "";
    $("#benchmark-guess").value = "";
  }
  function changeCategory() {
    $("#benchmark-question").innerHTML = category()
      .questions.map(
        (q, i) =>
          `<option value="${i}">${i + 1} · ${esc(q[0])} : ${esc(q[1])} :: ${esc(q[2])} : ?</option>`,
      )
      .join("");
    renderQuestion();
    updateBenchmarkCoverage();
  }
  function updateBenchmarkCoverage() {
    if (!model) return;
    const all = categories.flatMap((c) => c.questions),
      eligible = all.filter((q) => q.every((w) => model.index.has(w))).length;
    const cat = category(),
      ce = cat.questions.filter((q) =>
        q.every((w) => model.index.has(w)),
      ).length;
    $("#benchmark-coverage").textContent =
      `Original benchmark: ${all.length.toLocaleString()} questions · ${eligible.toLocaleString()} eligible · ${(all.length - eligible).toLocaleString()} missing-vocabulary exclusions · ${pct(eligible, all.length)} question coverage. Selected category: ${ce}/${cat.questions.length} eligible. Results below apply only to the requested scope.`;
  }
  $("#benchmark-category").onchange = changeCategory;
  $("#benchmark-question").onchange = renderQuestion;
  changeCategory();
  $("#benchmark-check").onclick = () =>
    run(
      "#benchmark-error",
      async () => {
        const q = question();
        if (!q)
          throw new Error(
            "Choose an analogy category and question. If none appear, refresh the page to try again.",
          );
        const result = await rpc("analogy", {
          a: q[1],
          b: q[0],
          c: q[2],
          normalized: true,
          k: 5,
        });
        const guess = $("#benchmark-guess").value.trim();
        $("#benchmark-single").innerHTML =
          `<p class="benchmark-feedback">Published answer: <strong>${esc(q[3])}</strong> · actual prediction: <strong>${esc(result.candidates[0].word)}</strong>${guess ? ` · your answer ${guess === q[3] ? "matches" : "does not match"} the published answer` : ""}.</p>` +
          rankingTable(result.candidates);
      },
      $("#benchmark-check"),
    );
  $("#benchmark-visualize").onclick = () => {
    const q = question();
    if (!q) return;
    $("#analogy-a").value = q[1];
    $("#analogy-b").value = q[0];
    $("#analogy-c").value = q[2];
    $("#analogy-normalization").value = "normalized";
    solveAnalogy();
    document.getElementById("analogies").scrollIntoView({
      behavior: matchMedia("(prefers-reduced-motion: reduce)").matches
        ? "auto"
        : "smooth",
    });
  };
  function renderBenchmark(r) {
    const sem = Object.values(r.categories || {}).filter(
        (c) => c.kind === "semantic",
      ),
      syn = Object.values(r.categories || {}).filter(
        (c) => c.kind === "syntactic",
      );
    const accuracy = (rows) =>
      pct(
        rows.reduce((s, c) => s + c.top1, 0),
        rows.reduce((s, c) => s + c.eligible, 0),
      );
    $("#benchmark-results").innerHTML =
      metrics([
        ["Evaluated / requested", `${r.processed} / ${r.total}`],
        ["Eligible", r.eligible],
        ["Excluded", r.skipped],
        ["Top-1 accuracy", pct(r.top1, r.eligible)],
        ["Top-5 accuracy", pct(r.top5, r.eligible)],
        ["Semantic top-1", accuracy(sem)],
        ["Syntactic top-1", accuracy(syn)],
        [
          "Elapsed",
          r.elapsed == null ? "Not recorded" : f(r.elapsed / 1000, 1) + " s",
        ],
      ]) +
      `<div class="table-scroll"><table><thead><tr><th>Category</th><th>Eligible</th><th>Excluded</th><th>Top-1</th><th>Top-5</th></tr></thead><tbody>${Object.entries(
        r.categories || {},
      )
        .map(
          ([name, c]) =>
            `<tr><th>${esc(name)}</th><td>${c.eligible}</td><td>${c.skipped}</td><td>${pct(c.top1, c.eligible)}</td><td>${pct(c.top5, c.eligible)}</td></tr>`,
        )
        .join(
          "",
        )}</tbody></table></div>${r.cancelled ? '<p class="caption">Cancelled. These are partial results for the completed questions only.</p>' : ""}`;
  }
  $("#benchmark-run").onclick = () =>
    run(
      "#benchmark-error",
      async () => {
        $("#benchmark-evaluation-source").textContent =
          "Computed live in this browser from the loaded original vectors.";
        const scope = $("#benchmark-scope").value;
        const cats = scope === "all" ? categories : [category()];
        let questions = cats.flatMap((c) =>
          c.questions.map((words) => ({
            words,
            category: c.name,
            kind:
              c.kind || (c.name.startsWith("gram") ? "syntactic" : "semantic"),
          })),
        );
        if (Number.isFinite(Number(scope)))
          questions = questions.slice(0, Number(scope));
        if (!questions.length)
          throw new Error(
            "The analogy questions could not be loaded. Refresh the page to try again.",
          );
        $("#benchmark-cancel").disabled = false;
        $("#benchmark-progress").hidden = false;
        $("#benchmark-examples").textContent = "";
        const promise = rpc(
          "benchmark",
          { questions, normalized: true },
          (p) => {
            $("#benchmark-progress").value = (100 * p.processed) / p.total;
            renderBenchmark(p);
          },
        );
        benchmarkRequest = promise.requestId;
        try {
          const result = await promise;
          renderBenchmark(result);
          $("#benchmark-examples").innerHTML =
            `<details><summary>Inspect computed successes and failures (${result.examples.length} shown)</summary><div class="table-scroll"><table><thead><tr><th>Question</th><th>Expected</th><th>Actual top-1</th><th>Expected rank</th></tr></thead><tbody>${result.examples.map((e) => `<tr><td>${e.words.slice(0, 3).map(esc).join(" : ")} : ?</td><td>${esc(e.words[3])}</td><td>${esc(e.predicted)}</td><td>${e.rank || "Outside top 5"}</td></tr>`).join("")}</tbody></table></div></details>`;
        } finally {
          benchmarkRequest = null;
          $("#benchmark-cancel").disabled = true;
          $("#benchmark-progress").hidden = true;
        }
      },
      $("#benchmark-run"),
    );
  $("#benchmark-cancel").onclick = () => {
    if (benchmarkRequest) rpc("cancel", { id: benchmarkRequest });
  };
  $("#benchmark-precomputed").onclick = () =>
    run(
      "#benchmark-error",
      async () => {
        if (!options.loadBenchmarkResults)
          throw new Error(
            "Saved benchmark results are not available here. Choose a category and select “Evaluate” to calculate results in your browser.",
          );
        const result = await options.loadBenchmarkResults();
        if (
          options.expectedVectorsSha256 &&
          result.vectorsSha256 !== options.expectedVectorsSha256
        )
          throw new Error(
            "These saved benchmark results do not match your model. Select “Evaluate” to calculate fresh results in your browser.",
          );
        const cats = Object.fromEntries(
          result.categories.map((c) => [
            c.name,
            {
              kind: c.kind,
              total: c.questions,
              eligible: c.eligible,
              skipped: c.excluded,
              top1: c.correct1,
              top5: c.correct5,
            },
          ]),
        );
        renderBenchmark({
          total: result.summary.questions,
          processed: result.summary.questions,
          eligible: result.summary.eligible,
          skipped: result.summary.excluded,
          top1: result.summary.correct1,
          top5: result.summary.correct5,
          categories: cats,
          elapsed: Number.isFinite(result.seconds)
            ? result.seconds * 1000
            : null,
        });
        $("#benchmark-evaluation-source").textContent =
          "Reproducibly precomputed by the independent Python evaluator using these exact 50,000 original vectors, unit-normalized inputs and exhaustive cosine ranking. Recompute any question or category above. Elapsed time is shown only when recorded by the evaluator.";
        const examples = result.categories
            .flatMap((c) => c.results.map((r) => ({ ...r, category: c.name })))
            .filter((r) => r.eligible),
          chosen = [
            ...examples.filter((r) => r.top1).slice(0, 20),
            ...examples.filter((r) => !r.top1).slice(0, 20),
          ];
        $("#benchmark-examples").innerHTML =
          `<details open><summary>Computed successes and failures · 20 of each, in benchmark order</summary><div class="table-scroll"><table><thead><tr><th>Question</th><th>Expected</th><th>Actual top-1</th><th>Outcome</th></tr></thead><tbody>${chosen.map((e) => `<tr><td>${e.question.slice(0, 3).map(esc).join(" : ")} : ?</td><td>${esc(e.question[3])}</td><td>${esc(e.top[0].word)}</td><td>${e.top1 ? "Correct" : "Incorrect"}</td></tr>`).join("")}</tbody></table></div></details>`;
      },
      $("#benchmark-precomputed"),
    );

  async function compareRelations() {
    return run(
      "#relationship-error",
      async () => {
        const pairs = $("#relationship-pairs")
          .value.split("\n")
          .filter((s) => s.trim())
          .map((s) => s.split(/,|→|->/).map((w) => w.trim()));
        if (
          pairs.length < 2 ||
          pairs.length > 8 ||
          pairs.some((p) => p.length !== 2 || !p[0] || !p[1])
        )
          throw new Error(
            "Enter 2–8 pairs, with source and target separated by a comma or →.",
          );
        const result = await rpc("relationships", { pairs });
        $("#relationship-matrix").innerHTML = heatmap(
          pairs.map((p) => p.join(" → ")),
          result.matrix,
        );
        const points = result.vectors.map((v, i) => ({
          word: pairs[i].join(" → "),
          point: v,
          group: i % 6,
          label: true,
        }));
        points.push({
          word: "shared origin",
          point: [0, 0, 0],
          color: "#98a0b2",
        });
        relationPlot.setData(points, {
          arrows: result.vectors.map((v, i) => ({
            from: [0, 0, 0],
            to: v,
            color: PALETTE[i % 6],
          })),
        });
      },
      $("#compare-relationships"),
    );
  }
  $("#compare-relationships").onclick = compareRelations;
  async function inspect() {
    return run(
      "#inspector-error",
      async () => {
        const words = [
          $("#inspector-word").value.trim(),
          $("#inspector-compare").value.trim(),
        ].filter(Boolean);
        if (!words.length)
          throw new Error(
            "Enter a word from the model. Use a search suggestion if you are unsure of its spelling or capitalization.",
          );
        const data = await Promise.all(
          [...new Set(words)].map((word) => rpc("inspect", { word })),
        );
        $("#inspector-stats").innerHTML = data
          .map(
            (d) =>
              `<h4>${esc(d.word)}</h4>` +
              metrics([
                ["Magnitude", f(d.norm)],
                ["Mean", f(d.mean, 6)],
                ["Minimum", f(d.minimum, 6)],
                ["Maximum", f(d.maximum, 6)],
              ]),
          )
          .join("");
        drawCoordinates($("#coordinate-chart"), data);
        $("#coordinate-legend").innerHTML =
          data
            .map(
              (d, i) =>
                `<span style="color:${PALETTE[i]}">■ ${esc(d.word)}</span>`,
            )
            .join(" · ") + " · raw coordinates, shared vertical scale";
        $("#coordinate-distribution").innerHTML = data
          .map(
            (d, k) =>
              `<div><h4>${esc(d.word)}</h4><div class="histogram-bars">${d.histogram.map((n, i) => `<span title="Bin ${i + 1}: ${n} coordinates" style="height:${Math.max(2, (n / Math.max(...d.histogram)) * 90)}px;background:${PALETTE[k]}"></span>`).join("")}</div><p class="caption">20 equal-width bins from ${f(d.minimum)} to ${f(d.maximum)}. Counts: ${d.histogram.join(", ")}.</p></div>`,
          )
          .join("");
        $("#coordinate-values").innerHTML =
          `<table><thead><tr><th>Coordinate</th>${data.map((d) => `<th>${esc(d.word)}</th>`).join("")}</tr></thead><tbody>${data[0].values.map((v, i) => `<tr><th>${i + 1}</th>${data.map((d) => `<td>${d.values[i]}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
      },
      $("#inspect-vector"),
    );
  }
  $("#inspect-vector").onclick = inspect;
  return {
    load,
    getModel: () => model,
    destroy() {
      worker?.terminate();
      spacePlot.destroy();
      neighborPlot.destroy();
      analogyPlot.destroy();
      relationPlot.destroy();
      clearInterval(animation);
    },
  };
}
