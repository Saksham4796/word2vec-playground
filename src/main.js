import renderMathInElement from "katex/contrib/auto-render";
import { mountContext } from "./context.js";
import { createLocalAssetCache } from "./data-access.js";
import {
  intro,
  theory,
  misconceptions,
  references,
  mountQuiz,
} from "./content.js";
import { mountExplorer } from "./explorer.js";
import { mountLearning } from "./learning.js";
import { ScatterPlot, COLLECTIONS, PALETTE } from "./plots.js";
const $ = (s) => document.querySelector(s);
const embedded = (id) => {
  const el = document.getElementById(id);
  return el ? JSON.parse(el.textContent) : null;
};
const config = embedded("app-config") || { mode: "public" };
const icon = `<svg viewBox="0 0 32 32" aria-hidden="true"><path d="M6 23 15 6l11 18M6 23l20 1M15 6l1 18"/><circle cx="6" cy="23" r="3"/><circle cx="15" cy="6" r="3"/><circle cx="26" cy="24" r="3"/><circle cx="16" cy="24" r="2"/></svg>`;
$("#app").innerHTML =
  `<a class="skip-link" href="#main">Skip to content</a><div class="reading-progress" id="reading-progress"></div><header class="site-header"><a class="brand" href="#home">${icon}<span>Word2Vec<span class="brand-light"> Playground</span></span></a><nav class="main-nav" aria-label="Main navigation"><a href="#understand">Understand</a><a href="#explore">Explore</a><a href="#experiment">Experiment</a><a href="#assessment">Self-check</a></nav><button class="theme-toggle" id="theme-toggle" aria-label="Switch to dark mode" title="Switch color theme"><span>◐</span></button></header>
<main id="main"><section class="hero" id="home"><div class="hero-copy"><div class="eyebrow"><span class="eyebrow-line"></span>AN INTERACTIVE FIELD GUIDE TO WORD2VEC</div><h1>Discover the<br><em>geometry</em><br>of language.</h1><p>Words become vectors. Context becomes structure.<br>Explore the beautiful mathematics in between.</p><div class="hero-actions"><a class="button" href="#explore">Enter the embedding space</a><a class="text-link" href="#context">Start with a context window</a></div><div class="hero-footnote"><span>50,000 words</span><i></i><span>300 dimensions</span><i></i><span>One original model</span></div></div><div class="hero-visual"><div class="hero-chart-label"><span id="hero-chart-title">LANGUAGE, IN RELATION</span><span class="micro-tag" id="hero-chart-mode">CONCEPTUAL VIEW</span></div><div id="hero-plot" class="hero-plot"></div><div class="hero-chart-footer"><span id="hero-chart-caption">Words sharing context can learn related representations.</span><button class="quiet" id="hero-reset" hidden>Reset view</button></div></div></section>
<div class="path-cards"><a href="#understand"><span class="path-icon">⌁</span><div><span class="eyebrow">UNDERSTAND</span><h2>From context to meaning</h2><p>Build the intuition. Follow the mathematics.</p></div></a><a href="#explore"><span class="path-icon">⌘</span><div><span class="eyebrow">EXPLORE</span><h2>A space of 50,000 words</h2><p>Find neighbors. Put analogies to the test.</p></div></a><a href="#experiment"><span class="path-icon">∿</span><div><span class="eyebrow">EXPERIMENT</span><h2>Watch a model learn</h2><p>Train on Text8. Compare real outcomes.</p></div></a></div>
<div class="quick-nav" aria-label="Laboratory shortcuts"><span>IN THE PLAYGROUND</span><a href="#context">Context window</a><a href="#analogies">Vector analogies</a><a href="#mathematics">The mathematics</a><a href="#negative-sampling">Negative sampling</a><a href="#benchmark">Benchmark</a><a href="#provenance">Data & sources</a></div>
<div class="article-body">${intro}<div id="context-root"></div>${theory}<div id="explorer-labs"></div><div id="learning-labs"></div>${misconceptions}<div id="quiz-root"></div>${references}</div></main><footer><a class="brand" href="#home">${icon}<span>Word2Vec Playground</span></a><p>An independent educational project.<br>All computations stay in your browser.</p><a href="#references">Sources & acknowledgments</a><a href="#home">Back to the beginning</a></footer><div id="app-status" class="sr-only" role="status" aria-live="polite"></div>`;
let theme;
try {
  theme = localStorage.getItem("w2v-theme");
} catch {}
if (!theme)
  theme = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
function setTheme(value) {
  document.documentElement.dataset.theme = value;
  $("#theme-toggle").setAttribute(
    "aria-label",
    `Switch to ${value === "dark" ? "light" : "dark"} mode`,
  );
  try {
    localStorage.setItem("w2v-theme", value);
  } catch {}
}
setTheme(theme);
$("#theme-toggle").onclick = () =>
  setTheme(
    document.documentElement.dataset.theme === "dark" ? "light" : "dark",
  );
window.addEventListener(
  "scroll",
  () => {
    const d = document.documentElement;
    $("#reading-progress").style.width =
      `${(100 * d.scrollTop) / Math.max(1, d.scrollHeight - d.clientHeight)}%`;
  },
  { passive: true },
);
mountContext($("#context-root"));
mountQuiz($("#quiz-root"));
let heroPlot;
function conceptualHero() {
  $("#hero-plot").innerHTML =
    `<svg viewBox="0 0 600 430" role="img" aria-label="Conceptual context network: cat and dog share the words the, sleeps, and on. This is an illustrative diagram, not pretrained embeddings."><defs><pattern id="dot-grid" width="28" height="28" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1" fill="currentColor" opacity=".14"/></pattern></defs><rect width="600" height="430" fill="url(#dot-grid)"/><g class="network-lines"><path d="M170 143 330 73M170 143 378 210M170 143 302 330M170 280 330 73M170 280 378 210M170 280 302 330"/></g><g class="network-outer"><circle cx="330" cy="73" r="34"/><circle cx="378" cy="210" r="44"/><circle cx="302" cy="330" r="31"/></g><g class="network-node"><circle cx="170" cy="143" r="40"/><circle cx="170" cy="280" r="40"/></g><g class="network-label"><text x="170" y="149">cat</text><text x="170" y="286">dog</text><text x="330" y="79">the</text><text x="378" y="216">sleeps</text><text x="302" y="336">on</text></g><text class="network-note" x="428" y="126">shared</text><text class="network-note" x="428" y="148">contexts</text></svg>`;
}
function showHero(data) {
  if (!data?.vocabulary) return;
  heroPlot?.destroy();
  $("#hero-plot").innerHTML = "";
  heroPlot = new ScatterPlot($("#hero-plot"), {
    label: "Genuine Google News embeddings in a global PCA projection",
    onSelect: () => {
      location.hash = "explore";
    },
  });
  const index = new Map(data.vocabulary.map((w, i) => [w, i]));
  const points = [];
  Object.values(COLLECTIONS)
    .slice(0, 4)
    .forEach((words, k) =>
      words.forEach((w) => {
        const i = index.get(w);
        if (i !== undefined)
          points.push({
            word: w,
            point: data.projection.coordinates[i],
            color: PALETTE[k],
            label: true,
          });
      }),
    );
  heroPlot.setData(points);
  $("#hero-chart-title").textContent = "THE ORIGINAL WORD2VEC · GLOBAL PCA";
  $("#hero-chart-mode").textContent = "300D → 2D";
  $("#hero-chart-caption").textContent =
    "Real coordinates. Drag to pan · scroll to zoom. Similarity is measured in 300D.";
  $("#hero-reset").hidden = false;
  $("#hero-reset").onclick = () => heroPlot.reset();
}
conceptualHero();
const hero = embedded("hero-data");
if (hero) showHero(hero);
function representation(dense = false) {
  $("#onehot-tab").classList.toggle("active", !dense);
  $("#dense-tab").classList.toggle("active", dense);
  $("#onehot-tab").setAttribute("aria-pressed", !dense);
  $("#dense-tab").setAttribute("aria-pressed", dense);
  $("#representation-output").innerHTML = dense
    ? `<div class="dense-lookup"><span class="vector-word">cat</span><div class="dense-cells">${Array.from({ length: 12 }, (_, i) => `<span style="opacity:${0.3 + (i % 5) / 7}"></span>`).join("")}</div><span class="vector-word">300 coordinates</span></div><p>Learned, real-valued coordinates. Cosine can now vary across word pairs.</p><small>The colored cells are an illustrative representation, not fabricated model values. <a href="#inspector">Inspect all 300 original coordinates</a> and <a href="#similarity">compute actual similarities</a>.</small>`
    : `<div class="onehot-row"><span class="vector-word">cat</span>${[1, 0, 0, 0, 0, 0].map((v) => `<span class="binary-cell ${v ? "one" : ""}">${v}</span>`).join("")}</div><div class="onehot-row"><span class="vector-word">dog</span>${[0, 1, 0, 0, 0, 0].map((v) => `<span class="binary-cell ${v ? "one" : ""}">${v}</span>`).join("")}</div><p>Different one-hot words are orthogonal: <strong>cos(cat, dog) = 0.</strong></p><small>Six-entry illustrative vocabulary. All distinct pairs have the same cosine.</small>`;
}
representation();
$("#onehot-tab").onclick = () => representation();
$("#dense-tab").onclick = () => representation(true);
function worker(source) {
  const url = URL.createObjectURL(
    new Blob([source], { type: "text/javascript" }),
  );
  const w = new Worker(url);
  URL.revokeObjectURL(url);
  return w;
}
async function jsonAsset(name) {
  const value = embedded(`asset-${name}`);
  if (value) return value;
  const r = await fetch(`./assets/data/${name}.json`);
  if (!r.ok) throw Error(`Cannot load ${name}: HTTP ${r.status}`);
  return r.json();
}
async function digest(bytes) {
  if (!crypto.subtle)
    throw Error(
      "This browser cannot verify data integrity. Use a modern browser.",
    );
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  return [...new Uint8Array(hash)]
    .map((x) => x.toString(16).padStart(2, "0"))
    .join("");
}
async function loadPreparedData(progress) {
  const el = $("#model-data");
  if (!el)
    throw Error(
      "Choose google-news.w2v in the model upload panel. Its preparation guide explains how to create the file from the original Google News download.",
    );
  progress({
    loaded: 0,
    total: 1,
    message: "Reading the Google News word vectors…",
  });
  await new Promise((r) => setTimeout(r, 30));
  const raw = atob(el.textContent.trim());
  const compressed = Uint8Array.from(raw, (c) => c.charCodeAt(0));
  const buffer = await new Response(
    new Blob([compressed])
      .stream()
      .pipeThrough(new DecompressionStream("gzip")),
  ).arrayBuffer();
  progress({
    loaded: 1,
    total: 1,
    message: "Checking the original word vectors…",
  });
  if (config.modelSha256 && (await digest(buffer)) !== config.modelSha256)
    throw Error(
      "The included model could not be verified. Choose google-news.w2v from the model preparation guide.",
    );
  const view = new DataView(buffer),
    length = view.getUint32(0, true);
  const header = JSON.parse(
    new TextDecoder().decode(new Uint8Array(buffer, 4, length)),
  );
  const vectors = new Float32Array(buffer.slice(4 + length));
  return {
    vocabulary: header.vocabulary,
    vectors,
    projection: header.projection,
    manifest: await jsonAsset("manifest"),
  };
}
function renderMath(root = document.body) {
  renderMathInElement(root, {
    delimiters: [
      { left: "$$", right: "$$", display: true },
      { left: "\\(", right: "\\)", display: false },
    ],
    throwOnError: false,
    strict: "ignore",
  });
}
async function boot() {
  const [benchmark, manifest] = await Promise.all([
    jsonAsset("benchmark"),
    jsonAsset("manifest"),
  ]);
  const api = mountExplorer($("#explorer-labs"), {
    createEmbeddingWorker: () => worker(__EMBEDDING_WORKER__),
    loadPreparedData,
    benchmark,
    publicMode: config.mode === "public",
    onModelLoaded: showHero,
    manifest,
    expectedVectorsSha256: manifest.vectorsSha256,
    expectedModelSha256: manifest.files["google-news.w2v"].sha256,
    loadBenchmarkResults:
      config.mode === "offline"
        ? () => jsonAsset("benchmark-results")
        : undefined,
    expectedVocabularySha256: manifest.vocabularySha256,
    expectedProjectionBasisSha256: manifest.projectionValidation?.basisSha256,
  });
  window.__playground = { explorer: api, mode: config.mode };
  let text8 = embedded("asset-text8");
  let learning = mountLearning($("#learning-labs"), {
    text8,
    createTrainingWorker: () => worker(__TRAINING_WORKER__),
  });
  if (!text8) {
    const corpusCache = createLocalAssetCache(
      "text8-fixed-prefix-v1",
      manifest.files["text8.json"].sha256,
    );
    const notice = document.createElement("div");
    notice.className = "panel corpus-loader";
    notice.id = "text8-access";
    notice.innerHTML =
      `<span class="eyebrow">THE TRAINING CORPUS</span><h3>Train with the Text8 excerpt.</h3>
      <p>Choose <strong>text8.json</strong> to try negative sampling, train a Word2Vec model, and compare two training settings. Each experiment uses the same first 20,000 words from Text8 so you can see what changes when you adjust a setting. Your browser reads the file on this device. Nothing is sent to a server.</p>
      <label class="field">Upload Text8 Corpus (.json)<input type="file" id="text8-file" accept=".json"></label>
      <div class="controls"><label class="inline-control"><input type="checkbox" id="text8-remember">Remember the corpus in this browser</label><button class="secondary" id="text8-load-saved" hidden>Load saved corpus</button><button class="quiet" id="text8-remove-saved" hidden>Remove saved corpus</button></div>
      <p class="muted" id="text8-status" role="status"></p>
      <details id="text8-setup-guide"><summary>How to get and prepare the Text8 corpus</summary>
      <p>If you followed the <a href="#model-setup-guide">Google News model guide</a>, you already have <strong>text8.json</strong>. Go straight to step 4. For training alone, follow these steps on a computer.</p>
      <ol>
        <li><a href="https://github.com/Saksham4796/word2vec-playground/archive/refs/heads/main.zip">Download the preparation tools (ZIP)</a> and extract the ZIP. Open the extracted <strong>word2vec-playground-main</strong> folder that contains <strong>scripts</strong>.</li>
        <li>Use <a href="https://www.python.org/downloads/" target="_blank" rel="noreferrer">Python 3</a> (3.12 works for both guides). On Mac or Linux, open Terminal, type <code>cd</code> followed by a space, drag the extracted folder into the window, and press Enter. On Windows, open that folder in File Explorer, type <code>powershell</code> in its address bar, and press Enter.</li>
        <li>Run the two commands for your computer, pressing Enter after each. The first downloads <a href="https://mattmahoney.net/dc/text8.zip">Matt Mahoney’s original Text8 ZIP (31 MB)</a> and small reference files. The second checks the corpus and saves the exact excerpt as JSON. This route skips the Google News model.
        <p>Mac or Linux</p><code>python3 scripts/download_data.py --skip-model</code><br><code>python3 scripts/prepare_text8.py</code>
        <p>Windows</p><code>py -3 scripts/download_data.py --skip-model</code><br><code>py -3 scripts/prepare_text8.py</code></li>
        <li>In the extracted folder, open <strong>data</strong>, then <strong>prepared</strong>. Return to <a href="#text8-access">Upload Text8 Corpus (.json)</a> and choose <strong>text8.json</strong>. The ZIP and plain text are source materials. The picker accepts the generated JSON exactly as saved.</li>
      </ol><p>To reuse the file later, select <strong>Remember the corpus in this browser</strong> before choosing it. On your next visit, choose <strong>Load saved corpus</strong>.</p></details>`;
    $("#learning-labs").before(notice);
    const refreshSaved = async () => {
      try {
        const saved = await corpusCache.info();
        $("#text8-load-saved").hidden = $("#text8-remove-saved").hidden =
          !saved;
      } catch {
        $("#text8-remember").disabled = true;
      }
    };
    const acceptCorpus = async (bytes, remember = false) => {
      if ((await digest(bytes)) !== manifest.files["text8.json"].sha256)
        throw Error(
          "This file is not the exact fixed Text8 excerpt. Follow “How to get and prepare the Text8 corpus” and select the text8.json it creates.",
        );
      text8 = JSON.parse(new TextDecoder().decode(bytes));
      learning?.destroy();
      learning = mountLearning($("#learning-labs"), {
        text8,
        createTrainingWorker: () => worker(__TRAINING_WORKER__),
      });
      renderMath($("#learning-labs"));
      $("#text8-status").textContent =
        "Text8 corpus verified and loaded. You can now try negative sampling, train a model, and compare settings.";
      $("#app-status").textContent = "Text8 corpus verified and loaded.";
      if (remember) {
        try {
          await corpusCache.save(new Blob([bytes]));
          $("#text8-status").textContent +=
            " Saved in this browser for later visits.";
        } catch (error) {
          $("#text8-status").textContent +=
            " Could not remember this copy: " + error.message;
        }
      }
      await refreshSaved();
    };
    $("#text8-file").onchange = async (e) => {
      try {
        const file = e.target.files[0];
        if (file)
          await acceptCorpus(
            await file.arrayBuffer(),
            $("#text8-remember").checked,
          );
      } catch (error) {
        $("#text8-status").textContent = error.message;
      }
    };
    $("#text8-load-saved").onclick = async () => {
      try {
        const saved = await corpusCache.read();
        if (!saved)
          throw Error("The saved corpus is unavailable. Choose text8.json again using Upload Text8 Corpus.");
        await acceptCorpus(saved.buffer);
      } catch (error) {
        $("#text8-status").textContent = error.message;
      }
    };
    $("#text8-remove-saved").onclick = async () => {
      try {
        await corpusCache.remove();
        await refreshSaved();
        $("#text8-status").textContent =
          "Saved corpus copy removed from this browser. Your original file is unchanged.";
      } catch (error) {
        $("#text8-status").textContent = error.message;
      }
    };
    await refreshSaved();
  }
  const notices = embedded("asset-notices");
  if (notices) {
    const box = document.createElement("details");
    box.innerHTML =
      "<summary>Full bundled third-party licenses</summary><pre></pre>";
    box.querySelector("pre").textContent = notices;
    $("#provenance").append(box);
  }
  $("#data-facts").innerHTML =
    `<span><strong>${manifest.count.toLocaleString()}</strong> exact entries</span><span><strong>${manifest.dimensions}</strong> original dimensions</span><span><strong>20,000</strong> fixed Text8 tokens</span><span><strong>${manifest.benchmark.questions.toLocaleString()}</strong> benchmark questions</span>`;
  renderMath();
  const observer = new IntersectionObserver(
    (entries) =>
      entries.forEach((e) => {
        if (e.isIntersecting) {
          document
            .querySelectorAll(".main-nav a")
            .forEach((a) =>
              a.classList.toggle("active", a.hash === `#${e.target.id}`),
            );
        }
      }),
    { rootMargin: "-10% 0px -70% 0px" },
  );
  ["home", "understand", "explore", "experiment", "assessment"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) observer.observe(el);
  });
  function expandGuide(hash) {
    if (hash !== "#model-setup-guide" && hash !== "#text8-setup-guide") return;
    const guide = document.getElementById(hash.slice(1));
    if (guide && !guide.open) {
      guide.open = true;
      return guide;
    }
  }

  // Open the disclosure before native fragment navigation measures its position.
  // A repeat click on the current fragment doesn't fire hashchange.
  document.addEventListener("click", (event) => {
    if (
      event.defaultPrevented || event.button !== 0 ||
      event.metaKey || event.ctrlKey || event.shiftKey || event.altKey
    ) return;
    const link = event.target.closest?.('a[href^="#"]');
    if (link) expandGuide(link.hash);
  });
  window.addEventListener("hashchange", () => {
    expandGuide(location.hash)?.scrollIntoView();
  });
  if (location.hash) {
    requestAnimationFrame(() => {
      expandGuide(location.hash);
      document.getElementById(location.hash.slice(1))?.scrollIntoView();
    });
  }
}
renderMath();
boot().catch((error) => {
  $("#app-status").textContent = error.message;
  const errorBox = document.createElement("div");
  errorBox.className = "panel error";
  errorBox.textContent = `The interactive labs could not open. Refresh the page to try again. Details: ${error.message}`;
  $("#explorer-labs").prepend(errorBox);
  console.error(error);
});
