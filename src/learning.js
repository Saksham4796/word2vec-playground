import {
  initializeModel,
  fullSoftmaxStep,
  negativeSamplingStep,
  noiseDistribution,
  makeSampler,
  seededRandom,
  norm,
  contextIndices,
} from "./math.js";
import { DEFAULT_CONFIG, validateConfig } from "./training-worker.js";
const esc = (s) =>
  String(s).replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const fixed = (x, n = 4) => (Number.isFinite(x) ? x.toFixed(n) : "—");
const fmt = (x) => Number(x || 0).toLocaleString();
function matrixHTML(values, words, d, active, gradient = false) {
  return `<div class="matrix-scroll"><table class="matrix-table"><caption>${gradient ? "Gradient · " : ""}${words.length} × ${d}</caption><thead><tr><th>word</th>${Array.from({ length: d }, (_, j) => `<th>d${j + 1}</th>`).join("")}</tr></thead><tbody>${words.map((w, i) => `<tr class="${active.includes(i) ? "active-row" : ""}"><th>${esc(w)}</th>${Array.from({ length: d }, (_, j) => `<td>${fixed(values[i * d + j], 3)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
function graphSVG(inputs, target, mode, stage) {
  const input = inputs.join(" + ");
  const labels = [
    input,
    mode === "cbow" ? "mean of lookups" : "embedding lookup",
    "output scores",
    "softmax",
    target,
  ];
  return `<svg class="architecture-diagram" role="img" aria-label="${esc(mode === "cbow" ? "Context embeddings are averaged" : "Center embedding is selected")}, multiplied by the output matrix, passed through softmax, and compared to target ${esc(target)}" viewBox="0 0 760 115"><defs><marker id="learn-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="currentColor"/></marker></defs>${labels.map((label, i) => `<g class="${stage > 0 && i < 4 ? "activated" : ""}"><rect x="${i * 152 + 5}" y="25" width="135" height="54" rx="9"/><text x="${i * 152 + 72}" y="56" text-anchor="middle">${esc(label)}</text>${i < 4 ? `<path d="M ${i * 152 + 140} 52 H ${i * 152 + 156}" marker-end="url(#learn-arrow)"/>` : ""}</g>`).join("")}<text x="228" y="102" text-anchor="middle">h ∈ ℝ³</text><text x="380" y="102" text-anchor="middle">z = Uh ∈ ℝ⁶</text><text x="533" y="102" text-anchor="middle">Σ p = 1</text></svg>`;
}
function lineChart(
  history,
  label = "Measured loss",
  color = "var(--teal, #11877c)",
) {
  if (!history?.length)
    return '<p class="muted chart-empty">The curve will appear as examples are processed.</p>';
  const points = history.filter((h) => Number.isFinite(h.loss));
  const lo = Math.min(...points.map((x) => x.loss)),
    hi = Math.max(...points.map((x) => x.loss)),
    span = Math.max(0.01, hi - lo),
    maxX = Math.max(1, ...points.map((x) => x.examples));
  return `<svg class="learning-line" role="img" aria-label="${esc(label)}: ${fixed(points[0].loss, 3)} initially, ${fixed(points.at(-1).loss, 3)} at latest report" viewBox="0 0 570 190"><path class="chart-axis" d="M 48 12 V 155 H 552"/><text x="42" y="22" text-anchor="end">${fixed(hi, 2)}</text><text x="42" y="155" text-anchor="end">${fixed(lo, 2)}</text><polyline fill="none" stroke="${color}" stroke-width="2.5" points="${points.map((p) => `${48 + (500 * p.examples) / maxX},${150 - (130 * (p.loss - lo)) / span}`).join(" ")}"/><text x="48" y="179">0 examples</text><text x="548" y="179" text-anchor="end">${fmt(maxX)} examples</text></svg>`;
}
function plotChart(plot) {
  if (!plot?.coordinates?.length)
    return '<p class="muted chart-empty">PCA of the learned input vectors will appear here.</p>';
  const co = plot.coordinates,
    xs = co.map((p) => p[0]),
    ys = co.map((p) => p[1]),
    minX = Math.min(...xs),
    maxX = Math.max(...xs),
    minY = Math.min(...ys),
    maxY = Math.max(...ys),
    spanX = Math.max(1e-10, maxX - minX),
    spanY = Math.max(1e-10, maxY - minY);
  return `<svg class="learning-plot" role="img" aria-label="PCA of ${co.length} most frequent words in this training run. Explained variance ${fixed(100 * plot.explainedVariance.reduce((a, b) => a + b, 0), 1)} percent." viewBox="0 0 570 260"><path class="chart-axis" d="M 32 12 V 225 H 552"/>${co
    .map((p, i) => {
      const x = 46 + ((p[0] - minX) / spanX) * 480,
        y = 215 - ((p[1] - minY) / spanY) * 190;
      return `<g><circle cx="${x}" cy="${y}" r="${i < 20 ? 3.8 : 2.4}" class="learning-point"/><title>${esc(plot.words[i])}: (${fixed(p[0])}, ${fixed(p[1])})</title>${i < 18 ? `<text x="${x + 5}" y="${y - 5}">${esc(plot.words[i])}</text>` : ""}</g>`;
    })
    .join(
      "",
    )}<text x="50" y="248">PC1 · ${fixed(100 * (plot.explainedVariance[0] || 0), 1)}%</text><text x="548" y="248" text-anchor="end">PC2 · ${fixed(100 * (plot.explainedVariance[1] || 0), 1)}%</text></svg>`;
}
function neighborhoodsHTML(data) {
  if (!data?.length)
    return '<p class="muted">Neighborhoods are computed from this run’s input matrix.</p>';
  return data
    .map(
      (x) =>
        `<div class="neighborhood"><strong>${esc(x.word)}</strong>${x.missing ? '<p class="muted">Not in this training vocabulary.</p>' : `<ol class="neighbor-list">${x.neighbors.map((n) => `<li><span>${esc(n.word)}</span><span class="mono">${fixed(n.similarity, 3)}</span></li>`).join("")}</ol>`}</div>`,
    )
    .join("");
}
function trainingOutput(data) {
  if (!data)
    return '<p class="muted">Select Start training to see the loss, progress, and learned word neighbors.</p>';
  return `<div class="metrics learning-metrics"><div class="metric"><span>Epoch</span><strong>${data.epoch} / ${data.config.epochs}</strong></div><div class="metric"><span>Recent mean loss</span><strong>${data.examples ? fixed(data.loss, 3) : "—"}</strong></div><div class="metric"><span>Examples</span><strong>${fmt(data.examples)}</strong></div><div class="metric"><span>Elapsed time</span><strong>${fixed(data.elapsed, 1)} s</strong></div></div><progress max="1" value="${data.progress}" aria-label="Training progress"></progress><p class="muted small">${fixed(data.progress * 100, 1)}% complete · ${fmt(data.vocabularySize)} words · input and output matrices each ${fmt(data.vocabularySize)} × ${data.dimensions} · ${fixed(data.coverage * 100, 1)}% corpus tokens retained before subsampling</p><div class="grid-two"><div><h4>Learning, measured</h4>${lineChart(data.history)}<p class="muted small">Mean binary logistic loss per example since the previous report. All-run mean: ${fixed(data.meanLoss, 4)}.</p></div><div><h4>The evolving input space</h4>${plotChart(data.plot)}<p class="muted small">Centered PCA of the 80 most frequent retained words, recomputed at each snapshot. Axes can rotate between snapshots.</p></div></div><div class="learning-neighbors">${neighborhoodsHTML(data.neighborhoods)}</div>${data.similarity !== null ? `<p class="muted small">cos(${data.similarityWords.map(esc).join(", ")}) = <span class="mono">${fixed(data.similarity, 4)}</span> in all ${data.dimensions} learned dimensions.</p>` : ""}`;
}
export function mountLearning(root, { text8, createTrainingWorker }) {
  const hasCorpus = Boolean(text8?.tokens?.length);
  text8 = text8 || { tokens: [], counts: {} };
  const tokens = text8.tokens || [],
    countEntries = Object.entries(text8.counts || {}).sort(
      (a, b) => b[1] - a[1] || a[0].localeCompare(b[0]),
    );
  root.innerHTML = `<section id="architecture" class="learning-section"><div class="section-heading"><span class="eyebrow">UNDERSTAND · INSIDE THE MODEL</span><h2>A shallow network. A visible calculation.</h2><p>Follow one example all the way from a word lookup to an actual gradient update. This six-word walkthrough is ready to use; no data file is needed.</p></div><div class="panel" id="mini-model"></div></section><section id="negative-sampling" class="learning-section"><div class="section-heading"><span class="eyebrow">UNDERSTAND · NEGATIVE SAMPLING</span><h2>Learn from a few well-chosen contrasts.</h2><p>A real Text8 pair, a frequency-based noise distribution, and an inspectable binary logistic objective.</p></div><div class="panel" id="negative-lab"></div></section><section id="experiment" class="learning-section"><div class="section-heading"><span class="eyebrow">EXPERIMENT · A FIXED TEXT8 LABORATORY</span><h2>Watch a representation take shape.</h2><p>Train a small Word2Vec model in your browser. Every run uses the same ${fmt(tokens.length)} Wikipedia-derived tokens. Keep the default settings for a first run, then select Start training.</p></div><div class="callout">These are freshly initialized educational models. They are entirely independent of the immutable Google News vectors, which were learned from roughly 100 billion news tokens.</div><div class="panel"><details class="corpus-details"><summary>Inspect the fixed corpus and its vocabulary</summary><p>${fmt(tokens.length)} tokens · ${fmt(countEntries.length)} unique words before minimum-frequency filtering · first ${fmt(tokens.length)} whitespace-delimited tokens of the original Text8 file, with no additional normalization.</p><label class="field">Corpus text<textarea rows="7" readonly aria-label="Fixed Text8 corpus">${esc(tokens.join(" "))}</textarea></label><label class="field">Find a corpus word<input id="corpus-search" placeholder="e.g. anarchism" type="search"></label><div id="corpus-frequencies"></div><h4>Training example preview</h4><div id="training-examples"></div><p class="muted small">Preview uses the selected fixed radius and retained vocabulary before optional random subsampling and dynamic window reduction.</p></details><form id="training-config" class="learning-config"><label class="field">Architecture<select name="architecture"><option value="skipgram">Skip-gram</option><option value="cbow">CBOW</option></select></label><label class="field">Dimensions<input name="dimensions" type="number" min="4" max="80" value="24"></label><label class="field">Window radius<input name="window" type="number" min="1" max="8" value="2"></label><label class="field">Initial learning rate<input name="learningRate" type="number" min="0.001" max="0.2" step="0.001" value="0.035"></label><label class="field">Epochs<input name="epochs" type="number" min="1" max="12" value="3"></label><label class="field">Negative samples<input name="negativeSamples" type="number" min="1" max="20" value="5"></label><label class="field">Minimum frequency<input name="minCount" type="number" min="1" max="30" value="3"></label><label class="field">Random seed<input name="seed" type="number" min="0" max="4294967295" value="42"></label><label class="check-field"><input name="subsampling" type="checkbox"> Frequent-word subsampling (t = 0.001)</label><label class="check-field"><input name="dynamic" type="checkbox" checked> Dynamic context windows</label></form><div class="controls"><button class="button" id="train-start">Start training</button><button class="button secondary" id="train-pause" disabled>Pause</button><button class="button secondary" id="train-stop" disabled>Stop</button><button class="button secondary" id="train-reset">Reset</button><span role="status" id="train-status">Ready. Select Start training.</span></div><label class="field inspect-field">Find word neighbors (up to five words, separated by commas)<div class="controls"><input id="train-words" value="anarchism, government, history"><button class="button secondary" id="train-inspect" disabled>Find neighbors</button></div></label><div id="training-output" aria-live="off">${trainingOutput(null)}</div><details><summary>How training works and how to repeat a run</summary><p>Input rows start uniformly in [−0.5/d, 0.5/d]; output rows start at zero. Training uses averaged context embeddings for CBOW and one center–context pair at a time for Skip-gram. Both optimize binary logistic loss with negative sampling.</p><p>Noise words are independent draws with replacement from f(w)<sup>3/4</sup>/Σf(u)<sup>3/4</sup>. Positive collisions are allowed and remain noise terms; repeated row gradients are accumulated before the update. This explicit K-draw policy differs from the original C implementation’s skipped positive collision. The initial learning rate decays linearly over processed corpus positions to 0.0001 times its initial value.</p><p>Dynamic windows draw a radius uniformly from 1 through the configured maximum for each center. Optional subsampling retains a token of frequency f with probability min(1, (√(f/t)+1)t/f), t = 0.001. Contexts are taken after filtering and subsampling. The seed controls initialization, subsampling, window radii, and noise draws. Training yields between batches of 500 examples for responsive playback. Execution timing changes report spacing, not training examples or final parameters.</p><p>PCA is fitted only to the displayed 80 most frequent words. Similarities and nearest neighbors use every retained word and every learned dimension. The small corpus cannot reproduce Google News semantic quality. <a href="https://github.com/tmikolov/word2vec/blob/master/word2vec.c" target="_blank" rel="noreferrer">Original implementation</a> · <a href="https://arxiv.org/abs/1310.4546" target="_blank" rel="noreferrer">Negative sampling paper</a>.</p></details></div></section><section id="comparison" class="learning-section"><div class="section-heading"><span class="eyebrow">EXPERIMENT · CHANGE ONE THING</span><h2>Two configurations. One corpus.</h2><p>Hold the seed, corpus, and all other settings fixed. See what a single choice changes.</p></div><div class="panel"><div class="controls"><label class="field">Setting to compare<select id="compare-variable"><option value="architecture">Architecture</option><option value="window">Window radius</option><option value="dimensions">Embedding dimensions</option><option value="learningRate">Learning rate</option><option value="negativeSamples">Negative samples</option><option value="epochs">Epochs</option></select></label><div id="compare-values" class="controls"></div><button class="button" id="compare-start">Run comparison</button><button class="button secondary" id="compare-stop" disabled>Stop comparison</button></div><p class="muted small">The remaining settings are copied from the training controls above when you start. Runs execute simultaneously, so elapsed time includes competition for your device’s CPU. Different objectives or negative-sample counts produce losses on different scales.</p><p id="compare-status" role="status">Choose a setting and values for Run A and Run B, then select Run comparison.</p><div id="comparison-output" class="comparison-grid"></div><p class="muted small">Each plot has its own centered PCA basis. Positions across independently learned spaces are not directly comparable; compare their neighborhoods and full-dimensional cosine scores.</p></div></section>`;
  const $ = (s) => root.querySelector(s);
  // Miniature full-softmax model.
  const miniWords = ["the", "cat", "sat", "on", "mat", "dog"],
    miniSequence = [0, 1, 2, 3, 0, 4, 0, 5, 2, 3, 0, 4];
  let miniMode = "skipgram",
    miniPosition = 1,
    miniPair = 0,
    miniStage = 0,
    miniModel,
    miniResult,
    miniBefore = null;
  function resetMini() {
    miniModel = initializeModel(6, 3, 19, true);
    for (let i = 0; i < miniModel.input.length; i++) {
      miniModel.input[i] *= 3;
      miniModel.output[i] *= 3;
    }
    miniPosition = 1;
    miniPair = 0;
    miniStage = 0;
    miniBefore = null;
    renderMini();
  }
  function miniExample() {
    const contexts = contextIndices(miniSequence.length, miniPosition, 1).map(
      (i) => miniSequence[i],
    );
    return miniMode === "cbow"
      ? { inputs: contexts, target: miniSequence[miniPosition] }
      : {
          inputs: [miniSequence[miniPosition]],
          target: contexts[miniPair % contexts.length],
        };
  }
  function renderMini() {
    const ex = miniExample();
    miniResult = fullSoftmaxStep(
      miniModel.input,
      miniModel.output,
      ex.inputs,
      ex.target,
      3,
    );
    const currentLoss = miniResult.loss;
    $("#mini-model").innerHTML =
      `<div class="controls"><label class="field">Architecture<select id="mini-mode"><option value="skipgram" ${miniMode === "skipgram" ? "selected" : ""}>Skip-gram</option><option value="cbow" ${miniMode === "cbow" ? "selected" : ""}>CBOW</option></select></label><span class="badge">Educational miniature · 6 words · 3 dimensions</span></div><p>Input: <strong>${ex.inputs.map((i) => miniWords[i]).join(" + ")}</strong> · target: <strong>${miniWords[ex.target]}</strong> · full softmax over all six words.</p>${graphSVG(
        ex.inputs.map((i) => miniWords[i]),
        miniWords[ex.target],
        miniMode,
        miniStage,
      )}<div class="controls mini-steps">${[
        ["forward", "Forward pass", miniStage !== 0],
        ["loss", "Compute loss", miniStage !== 1],
        ["backward", "Inspect gradients", miniStage !== 2],
        ["update", "Update weights", miniStage !== 3],
        ["next", "Next example", false],
        ["reset", "Reset", false],
      ]
        .map(
          ([action, label, disabled]) =>
            `<button class="button ${["next", "reset"].includes(action) ? "secondary" : ""}" data-mini="${action}" ${disabled ? "disabled" : ""}>${label}</button>`,
        )
        .join(
          "",
        )}</div><p class="mini-status" role="status">${["Choose Forward pass to look up the input rows.", "The input is looked up, averaged if CBOW, then multiplied by U.", "Cross-entropy is the negative log probability of the target.", "Gradients use the current parameter values. Repeated input rows add their contributions.", "A real gradient-descent update with learning rate 0.2 has been applied."][miniStage]}</p><details><summary>One-hot input representations</summary><p>Each selected word has a 1 at its vocabulary index and 0 elsewhere; Eᵀx performs a row lookup.</p><div class="mono">${ex.inputs.map((i) => `${miniWords[i]}: [${miniWords.map((_, j) => (i === j ? 1 : 0)).join(", ")}]`).join("<br>")}</div></details><div class="grid-two"><div><h4>Input matrix E</h4>${matrixHTML(miniModel.input, miniWords, 3, ex.inputs)}</div><div><h4>Output matrix U</h4>${matrixHTML(miniModel.output, miniWords, 3, miniStage ? [0, 1, 2, 3, 4, 5] : [])}</div></div>${
        miniStage > 0
          ? `<div class="computation-strip"><strong>h</strong> = [${Array.from(miniResult.h, (x) => fixed(x, 4)).join(", ")}] <span class="muted">${miniMode === "cbow" ? `mean of ${ex.inputs.length} input rows` : "selected input row"}</span></div><div class="matrix-scroll"><table><thead><tr><th>Output word</th><th>Logit uᵀh</th><th>Softmax p</th><th>Target</th></tr></thead><tbody>${miniWords.map((w, j) => `<tr class="${j === ex.target ? "active-row" : ""}"><th>${w}</th><td class="mono">${fixed(miniResult.logits[j], 5)}</td><td class="mono">${fixed(miniResult.probabilities[j], 5)}</td><td>${j === ex.target ? "1" : "0"}</td></tr>`).join("")}</tbody></table></div><p class="muted small">Probability sum = ${fixed(
              Array.from(miniResult.probabilities).reduce((a, b) => a + b, 0),
              8,
            )}</p>`
          : ""
      }${miniStage > 1 ? `<div class="computation-strip"><strong>Loss = −log p(${miniWords[ex.target]}) = ${fixed(currentLoss, 6)}</strong>${miniBefore !== null ? `<span class="muted"> Before update: ${fixed(miniBefore, 6)} · change ${fixed(currentLoss - miniBefore, 6)}</span>` : ""}</div>` : ""}${miniStage === 3 ? `<div class="grid-two"><div><h4>∂L / ∂E</h4>${matrixHTML(miniResult.inputGradient, miniWords, 3, ex.inputs, true)}</div><div><h4>∂L / ∂U</h4>${matrixHTML(miniResult.outputGradient, miniWords, 3, [0, 1, 2, 3, 4, 5], true)}</div></div><p class="mono">∂L / ∂h = [${Array.from(miniResult.hiddenGradient, (x) => fixed(x, 5)).join(", ")}]</p><p>Output gradient: (pⱼ − yⱼ)h. Input gradient: Uᵀ(p − y), divided by the number of context inputs in CBOW and added for repeated indices.</p>` : ""}`;
    $("#mini-mode").onchange = (e) => {
      miniMode = e.target.value;
      miniStage = 0;
      miniBefore = null;
      renderMini();
    };
  }
  $("#mini-model").addEventListener("click", (e) => {
    const b = e.target.closest("[data-mini]");
    if (!b) return;
    const action = b.dataset.mini;
    if (action === "reset") {
      resetMini();
      return;
    }
    if (action === "next") {
      miniPair++;
      if (miniMode === "cbow" || miniPair % 2 === 0)
        miniPosition = (miniPosition + 1) % miniSequence.length;
      miniStage = 0;
      miniBefore = null;
    } else if (action === "update") {
      const ex = miniExample();
      miniBefore = miniResult.loss;
      fullSoftmaxStep(
        miniModel.input,
        miniModel.output,
        ex.inputs,
        ex.target,
        3,
        0.2,
        true,
      );
      miniStage = 4;
    } else miniStage = { forward: 1, loss: 2, backward: 3 }[action];
    renderMini();
  });
  resetMini();
  if (!hasCorpus) {
    $("#negative-lab").innerHTML =
      '<div class="callout">To use this lab, <a href="#text8-setup-guide">prepare the Text8 JSON file</a>, then <a href="#text8-access">choose text8.json from your device</a>. Its word frequencies, training pairs, and sampling controls will appear here. The six-word architecture walkthrough above needs no file.</div>';
    $("#experiment").innerHTML =
      '<div class="section-heading"><span class="eyebrow">EXPERIMENT · FIXED TEXT8</span><h2>Start with the fixed Text8 excerpt.</h2><p>Training uses text8.json, a prepared file containing the first 20,000 tokens of Text8. Follow the <a href="#text8-setup-guide">Text8 setup instructions</a>, then <a href="#text8-access">load the file from your device</a>. Only this fixed excerpt is accepted. Once it loads, choose your settings and select Start training. Your file is read in your browser and is never uploaded to a server.</p></div>';
    $("#comparison").innerHTML =
      '<div class="panel"><h2>Two configurations. One corpus.</h2><p><a href="#text8-access">Load text8.json</a> to compare two training runs. You can then choose a setting to vary, enter values for Run A and Run B, and select Run comparison. If you need the file, follow the <a href="#text8-setup-guide">Text8 setup instructions</a>.</p></div>';
    return { destroy() {} };
  }
  // Negative-sampling laboratory: actual corpus vocabulary and probabilities, miniature parameters.
  const noiseWords = countEntries.map((x) => x[0]),
    noiseCounts = countEntries.map((x) => x[1]),
    noiseIndex = new Map(noiseWords.map((w, i) => [w, i])),
    noise = noiseDistribution(noiseCounts),
    draw = makeSampler(noise);
  let noiseModel = initializeModel(noiseWords.length, 4, 37, true);
  for (let i = 0; i < noiseModel.input.length; i++) {
    noiseModel.input[i] *= 4;
    noiseModel.output[i] *= 4;
  }
  let noiseRng = seededRandom(99),
    negativeCount = 5,
    pairIndex = 2,
    negatives = [],
    noiseBefore = null;
  const pairChoices = tokens
    .slice(0, 64)
    .map((w, i) => ({
      a: noiseIndex.get(w),
      b: noiseIndex.get(tokens[i + 1]),
      position: i,
    }))
    .filter((x) => x.b !== undefined);
  function resampleNoise() {
    negatives = Array.from({ length: negativeCount }, () => draw(noiseRng));
    noiseBefore = null;
  }
  function renderNoise() {
    const pair = pairChoices[pairIndex],
      r = negativeSamplingStep(
        noiseModel.input,
        noiseModel.output,
        [pair.a],
        pair.b,
        negatives,
        4,
      ),
      total = noiseCounts.reduce((a, b) => a + b, 0),
      top = noiseCounts.slice(0, 10),
      maxP = Math.max(top[0] / total, noise[0]);
    $("#negative-lab").innerHTML =
      `<div class="controls"><label class="field">Text8 word pair<select id="noise-pair">${pairChoices.map((p, i) => `<option value="${i}" ${i === pairIndex ? "selected" : ""}>${p.position}: ${esc(noiseWords[p.a])} → ${esc(noiseWords[p.b])}</option>`).join("")}</select></label><label class="field">Negative samples (K)<input id="noise-count" type="number" min="1" max="20" value="${negativeCount}"></label><button class="button secondary" id="noise-draw">Draw negative samples</button><button class="button" id="noise-update">Apply gradient update</button><button class="button secondary" id="noise-reset">Reset</button></div><p class="muted small">The pair and frequencies come from the fixed Text8 corpus. The 4-dimensional parameters here form an educational miniature, not Google News embeddings.</p><div class="grid-two"><div><h4>Why raise frequency to ¾?</h4><p class="small">The transformed distribution gives less frequent words relatively more weight. Teal: token probability. Violet: noise probability.</p><div class="frequency-chart">${top.map((c, i) => `<div class="frequency-row"><span>${esc(noiseWords[i])}</span><div><i style="width:${(100 * (c / total)) / maxP}%" class="frequency-bar unigram"></i><i style="width:${(100 * noise[i]) / maxP}%" class="frequency-bar noise"></i></div><span class="mono">${fixed((100 * c) / total, 2)} / ${fixed(100 * noise[i], 2)}%</span></div>`).join("")}</div></div><div><h4>The current objective</h4><div class="equation">L = −log σ(uₒᵀh) − Σₖ log σ(−uₙₖᵀh)</div><p>For each term, ∂L/∂s = σ(s) − y. Here y = 1 for the observed pair and y = 0 for a noise draw.</p><div class="metric"><span>Total loss, all K + 1 terms</span><strong>${fixed(r.loss, 6)}</strong></div>${noiseBefore ? `<p role="status">Before: ${fixed(noiseBefore.loss, 6)} · change: <strong>${fixed(r.loss - noiseBefore.loss, 6)}</strong></p><p class="mono">Δh = [${Array.from(r.h, (x, j) => fixed(x - noiseBefore.h[j], 5)).join(", ")}]</p>` : ""}<p class="muted small">Full softmax scores V words in O(Vd). This step scores K + 1 words in O((K + 1)d), after the input lookup or averaging.</p></div></div><div class="matrix-scroll"><table><thead><tr><th>Term</th><th>Word</th><th>Noise probability</th><th>Dot product s</th><th>σ(s)</th><th>Loss</th>${noiseBefore ? "<th>Previous s</th>" : ""}</tr></thead><tbody>${r.terms.map((t, i) => `<tr class="${t.label ? "active-row" : ""}"><th>${t.label ? "Observed" : "Noise " + i}</th><td>${esc(noiseWords[t.index])}</td><td class="mono">${fixed(noise[t.index], 6)}</td><td class="mono">${fixed(t.score, 5)}</td><td class="mono">${fixed(t.probability, 5)}</td><td class="mono">${fixed(t.loss, 5)}</td>${noiseBefore ? `<td class="mono">${fixed(noiseBefore.terms[i].score, 5)}</td>` : ""}</tr>`).join("")}</tbody></table></div><details><summary>Sampling policy, vector values, and gradients</summary><p>Draws are independent with replacement. Repeated words remain repeated loss terms. A draw equal to the positive target is allowed and contributes a conflicting noise term. All gradients are accumulated from the same pre-update parameters, then applied once. This explicit policy differs from the original C implementation’s skip-on-positive-collision policy.</p><p class="mono">h = [${Array.from(r.h, (x) => fixed(x, 5)).join(", ")}]<br>∂L/∂h = [${Array.from(r.hiddenGradient, (x) => fixed(x, 5)).join(", ")}]</p><div class="matrix-scroll"><table><thead><tr><th>Output row</th><th>u before next update</th><th>Accumulated ∂L/∂u</th></tr></thead><tbody>${Array.from(r.outputGradients, ([i, g]) => `<tr><th>${esc(noiseWords[i])}</th><td class="mono">[${Array.from(noiseModel.output.subarray(i * 4, i * 4 + 4), (x) => fixed(x, 4)).join(", ")}]</td><td class="mono">[${Array.from(g, (x) => fixed(x, 4)).join(", ")}]</td></tr>`).join("")}</tbody></table></div><p>Updates use learning rate 0.1. Noise probabilities use all ${fmt(noiseWords.length)} corpus vocabulary entries. Sampling is seeded and reset restores exactly the same parameters and draws.</p></details>`;
    $("#noise-pair").onchange = (e) => {
      pairIndex = +e.target.value;
      noiseBefore = null;
      renderNoise();
    };
    $("#noise-count").onchange = (e) => {
      const n = +e.target.value;
      if (!Number.isInteger(n) || n < 1 || n > 20) {
        e.target.value = negativeCount;
        return;
      }
      negativeCount = n;
      resampleNoise();
      renderNoise();
    };
    $("#noise-draw").onclick = () => {
      resampleNoise();
      renderNoise();
    };
    $("#noise-update").onclick = () => {
      noiseBefore = negativeSamplingStep(
        noiseModel.input,
        noiseModel.output,
        [pair.a],
        pair.b,
        negatives,
        4,
        0.1,
        true,
      );
      renderNoise();
    };
    $("#noise-reset").onclick = () => {
      noiseModel = initializeModel(noiseWords.length, 4, 37, true);
      for (let i = 0; i < noiseModel.input.length; i++) {
        noiseModel.input[i] *= 4;
        noiseModel.output[i] *= 4;
      }
      noiseRng = seededRandom(99);
      pairIndex = 2;
      negativeCount = 5;
      resampleNoise();
      renderNoise();
    };
  }
  resampleNoise();
  renderNoise();
  function readConfig() {
    const form = $("#training-config"),
      data = Object.fromEntries(
        Object.keys(DEFAULT_CONFIG).map((key) => [
          key,
          form.elements[key].value,
        ]),
      );
    data.subsampling = form.elements.subsampling.checked;
    data.dynamic = form.elements.dynamic.checked;
    return validateConfig(data);
  }
  function renderFrequencies() {
    const q = $("#corpus-search").value.toLowerCase(),
      matches = countEntries.filter(([w]) => w.includes(q));
    $("#corpus-frequencies").innerHTML =
      `<p class="muted small">${fmt(matches.length)} matching words. Showing up to 20.</p><div class="corpus-word-list">${matches
        .slice(0, 20)
        .map(
          ([w, c]) =>
            `<span class="token-chip">${esc(w)} <b>${fmt(c)}</b></span>`,
        )
        .join("")}</div>`;
  }
  function renderExamples() {
    let c;
    try {
      c = readConfig();
    } catch {
      return;
    }
    const kept = new Set(
        countEntries.filter((x) => x[1] >= c.minCount).map((x) => x[0]),
      ),
      seq = tokens.filter((w) => kept.has(w));
    $("#training-examples").innerHTML = seq
      .slice(0, 5)
      .map((w, i) => {
        const ctx = contextIndices(seq.length, i, c.window).map((j) => seq[j]);
        return `<p class="mono small">${c.architecture === "cbow" ? `[${ctx.map(esc).join(", ")}] → ${esc(w)}` : ctx.map((t) => `${esc(w)} → ${esc(t)}`).join(" · ")}</p>`;
      })
      .join("");
  }
  $("#corpus-search").oninput = renderFrequencies;
  $("#training-config").addEventListener("change", renderExamples);
  $("#training-config").onsubmit = (e) => e.preventDefault();
  renderFrequencies();
  renderExamples();
  let worker = null,
    trainState = "idle",
    latest = null;
  const configFields = () => Array.from($("#training-config").elements);
  function setTrainState(state, message) {
    trainState = state;
    const running = ["running", "paused"].includes(state);
    $("#train-start").disabled = running;
    $("#train-pause").disabled = !running;
    $("#train-pause").textContent = state === "paused" ? "Resume" : "Pause";
    $("#train-stop").disabled = !running;
    $("#train-inspect").disabled = !worker;
    configFields().forEach((x) => (x.disabled = running));
    $("#train-status").textContent = message;
  }
  $("#train-start").onclick = () => {
    try {
      const config = readConfig();
      worker?.terminate();
      worker = createTrainingWorker();
      latest = null;
      setTrainState("running", "Training in your browser… You can pause or stop this run.");
      worker.onmessage = ({ data }) => {
        if (
          ["progress", "complete", "stopped", "inspection"].includes(data.type)
        ) {
          latest = data;
          $("#training-output").innerHTML = trainingOutput(data);
          if (data.type === "complete")
            setTrainState("complete", "Training complete.");
          else if (data.type === "stopped")
            setTrainState(
              "stopped",
              "Training stopped. You can still inspect word neighbors from this run.",
            );
        } else if (data.type === "paused")
          setTrainState(
            "paused",
            "Paused. Select Resume to continue from the same point.",
          );
        else if (data.type === "resumed")
          setTrainState("running", "Training resumed.");
        else if (data.type === "error") setTrainState("error", data.message);
      };
      worker.onerror = (e) =>
        setTrainState(
          "error",
          e.message || "Training could not start in this browser. Reload the page, load Text8 again, and retry.",
        );
      worker.postMessage({
        type: "start",
        tokens,
        config,
        queries: $("#train-words")
          .value.split(",")
          .map((x) => x.trim())
          .filter(Boolean)
          .slice(0, 5),
      });
    } catch (e) {
      setTrainState("error", e.message);
    }
  };
  $("#train-pause").onclick = () =>
    worker?.postMessage({ type: trainState === "paused" ? "resume" : "pause" });
  $("#train-stop").onclick = () => worker?.postMessage({ type: "stop" });
  $("#train-reset").onclick = () => {
    worker?.terminate();
    worker = null;
    latest = null;
    setTrainState("idle", "Ready. Select Start training.");
    $("#training-output").innerHTML = trainingOutput(null);
  };
  $("#train-inspect").onclick = () =>
    worker?.postMessage({
      type: "inspect",
      words: $("#train-words")
        .value.split(",")
        .map((x) => x.trim())
        .filter(Boolean)
        .slice(0, 5),
    });
  // Matched, concurrently trained comparisons.
  const variants = {
    architecture: ["skipgram", "cbow"],
    window: [1, 5],
    dimensions: [12, 48],
    learningRate: [0.015, 0.06],
    negativeSamples: [2, 10],
    epochs: [1, 4],
  };
  let compareWorkers = [],
    compareResults = [null, null],
    compareDone = [false, false];
  function renderComparisonValues() {
    const key = $("#compare-variable").value,
      values = variants[key];
    $("#compare-values").innerHTML = values
      .map(
        (v, i) =>
          `<label class="field">Run ${i ? "B" : "A"}${key === "architecture" ? `<select id="compare-${i}"><option value="skipgram" ${v === "skipgram" ? "selected" : ""}>Skip-gram</option><option value="cbow" ${v === "cbow" ? "selected" : ""}>CBOW</option></select>` : `<input id="compare-${i}" type="number" value="${v}" step="${key === "learningRate" ? ".001" : "1"}">`}</label>`,
      )
      .join("");
  }
  function comparisonHTML(i) {
    const data = compareResults[i];
    return `<article class="comparison-run"><h3>Run ${i ? "B" : "A"}</h3>${data ? `<p class="muted small">${data.config.architecture === "cbow" ? "CBOW" : "Skip-gram"} · d ${data.config.dimensions} · radius ${data.config.window} · η ${data.config.learningRate} · K ${data.config.negativeSamples} · ${data.config.epochs} epochs · seed ${data.config.seed}</p>${trainingOutput(data)}` : '<p class="muted">Preparing the Text8 training text…</p>'}</article>`;
  }
  function stopComparisons() {
    compareWorkers.forEach((w) => w.terminate());
    compareWorkers = [];
    $("#compare-start").disabled = false;
    $("#compare-stop").disabled = true;
    $("#compare-variable").disabled = false;
    $("#compare-values")
      .querySelectorAll("input,select")
      .forEach((x) => (x.disabled = false));
  }
  $("#compare-variable").onchange = renderComparisonValues;
  renderComparisonValues();
  $("#compare-start").onclick = () => {
    try {
      const base = readConfig(),
        key = $("#compare-variable").value,
        configs = [0, 1].map((i) =>
          validateConfig({ ...base, [key]: $("#compare-" + i).value }),
        );
      stopComparisons();
      compareResults = [null, null];
      compareDone = [false, false];
      $("#comparison-output").innerHTML = comparisonHTML(0) + comparisonHTML(1);
      $("#compare-start").disabled = true;
      $("#compare-stop").disabled = false;
      $("#compare-variable").disabled = true;
      $("#compare-values")
        .querySelectorAll("input,select")
        .forEach((x) => (x.disabled = true));
      $("#compare-status").textContent =
        "Training Run A and Run B in your browser…";
      compareWorkers = configs.map((config, i) => {
        const w = createTrainingWorker();
        w.onmessage = ({ data }) => {
          if (["progress", "complete"].includes(data.type)) {
            compareResults[i] = data;
            $("#comparison-output").children[i].outerHTML = comparisonHTML(i);
            if (data.type === "complete") {
              compareDone[i] = true;
              if (compareDone.every(Boolean)) {
                stopComparisons();
                $("#compare-status").textContent =
                  "Both runs completed. Compare measured results below.";
              }
            }
          } else if (data.type === "error") {
            stopComparisons();
            $("#compare-status").textContent = data.message;
          }
        };
        w.onerror = (e) => {
          stopComparisons();
          $("#compare-status").textContent =
            e.message || "The comparison could not run in this browser. Reload the page, load Text8 again, and retry.";
        };
        w.postMessage({
          type: "start",
          tokens,
          config,
          queries: $("#train-words")
            .value.split(",")
            .map((x) => x.trim())
            .filter(Boolean)
            .slice(0, 3),
        });
        return w;
      });
    } catch (e) {
      $("#compare-status").textContent = e.message;
    }
  };
  $("#compare-stop").onclick = () => {
    stopComparisons();
    $("#compare-status").textContent =
      "Comparison stopped. Results measured so far remain below.";
  };
  return {
    destroy() {
      worker?.terminate();
      compareWorkers.forEach((w) => w.terminate());
    },
  };
}
