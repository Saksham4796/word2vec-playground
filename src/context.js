export function tokenize(sentence) {
  return sentence.match(/[\p{L}\p{N}]+(?:['’-][\p{L}\p{N}]+)*/gu) || [];
}
export function windowIndices(length, center, radius) {
  if (!Number.isInteger(center) || center < 0 || center >= length) return [];
  const result = [];
  for (
    let i = Math.max(0, center - radius);
    i <= Math.min(length - 1, center + radius);
    i++
  )
    if (i !== center) result.push(i);
  return result;
}
export function effectiveRadius(radius, index, seed = 42) {
  let x = (seed ^ Math.imul(index + 1, 0x9e3779b9)) >>> 0;
  x ^= x << 13;
  x ^= x >>> 17;
  x ^= x << 5;
  return 1 + ((x >>> 0) % radius);
}
export function examples(
  tokens,
  radius,
  mode = "skipgram",
  dynamic = false,
  seed = 42,
) {
  return tokens.flatMap((word, i) => {
    const ids = windowIndices(
      tokens.length,
      i,
      dynamic ? effectiveRadius(radius, i, seed) : radius,
    );
    return mode === "cbow"
      ? ids.length
        ? [{ input: ids.map((j) => tokens[j]), target: word }]
        : []
      : ids.map((j) => ({ input: [word], target: tokens[j] }));
  });
}
const esc = (s) =>
  String(s).replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
export function mountContext(root) {
  root.innerHTML = `<section id="context" class="chapter context-section"><div class="section-heading"><div><span class="eyebrow">UNDERSTAND · CONTEXT WINDOWS</span><h2>A little context changes everything.</h2></div><span class="section-tag">Interactive window</span></div><p class="section-intro">Slide across a sentence. Every position becomes a small prediction problem. Repeat this across a corpus, and a useful geometry begins to emerge. Select a word to center the window, or choose Play window to move automatically. No data file is needed.</p>
  <div class="panel window-panel"><div class="controls spread"><div class="segmented" aria-label="Training architecture"><button class="active" data-mode="skipgram" aria-pressed="true">Skip-gram</button><button data-mode="cbow" aria-pressed="false">CBOW</button></div><label class="inline-control">Example sentence <select id="sentence-preset"><option value="The quick brown fox jumps over the lazy dog.">The quick brown fox</option><option value="The cat sleeps on the soft bed while the dog sleeps on the warm rug.">Similar contexts</option><option value="Paris is the capital of France and Berlin is the capital of Germany.">Places & relationships</option></select></label></div>
  <label class="field sentence-field">Try your own sentence <input id="context-sentence" value="The quick brown fox jumps over the lazy dog." maxlength="600" spellcheck="false"></label>
  <div class="controls spread"><label class="inline-control">Window radius <input id="window-radius" type="range" min="1" max="5" value="2"><output id="radius-value">2</output></label><label class="inline-control"><input id="dynamic-window" type="checkbox"> Dynamic window (vary radius)</label></div>
  <div id="sentence-tokens" class="sentence-tokens" aria-label="Select a center word"></div>
  <div class="window-legend"><span><i class="swatch center"></i>Center word</span><span><i class="swatch context"></i>Context words</span><span><i class="swatch outside"></i>Outside the window</span></div>
  <div class="window-bottom"><div><span class="eyebrow" id="pair-label">ONE INPUT · MULTIPLE TARGETS</span><div id="window-pairs" class="window-pairs" aria-live="polite"></div></div><div class="transport"><div class="controls"><button class="secondary" id="window-prev" aria-label="Previous center word">Previous</button><button class="button" id="window-play">Play window</button><button class="secondary" id="window-next" aria-label="Next center word">Next</button><button class="quiet" id="window-reset">Reset</button></div><label class="inline-control speed">Time per word <input id="window-speed" type="range" min="250" max="2000" step="50" value="900"><output id="speed-value">900 ms</output></label><p id="window-position" class="muted"></p></div></div>
  <details><summary>See every training example in this sentence <span id="example-count"></span></summary><div id="all-examples" class="example-grid"></div></details></div>
  <div class="aside-note"><strong>Why a window?</strong> It is a local definition of context, not a sentence parser. At the edges, fewer neighbors exist. Our optional dynamic mode draws a reproducible radius from 1 to R for each position; the original implementation resamples during training, making nearby words more likely to be included. Your sentence changes this window demonstration only. To train a model, use the <a href="#experiment">fixed Text8 training lab</a>.</div></section>`;
  let tokens = tokenize(root.querySelector("#context-sentence").value),
    center = 3,
    radius = 2,
    mode = "skipgram",
    dynamic = false,
    timer = null;
  const $ = (s) => root.querySelector(s);
  function render() {
    center = Math.max(0, Math.min(center, tokens.length - 1));
    const r = dynamic ? effectiveRadius(radius, center) : radius,
      ids = windowIndices(tokens.length, center, r);
    $("#sentence-tokens").innerHTML = tokens.length
      ? tokens
          .map(
            (word, i) =>
              `<button class="word-token ${i === center ? "is-center" : ids.includes(i) ? "is-context" : "is-outside"}" data-index="${i}" aria-pressed="${i === center}"><span>${esc(word)}</span><small>${i === center ? "center" : ids.includes(i) ? "context" : i + 1}</small></button>`,
          )
          .join("")
      : '<p class="muted">Enter at least two words above to see training examples.</p>';
    root.querySelectorAll("[data-index]").forEach(
      (b) =>
        (b.onclick = () => {
          center = +b.dataset.index;
          render();
        }),
    );
    const pairs =
      mode === "skipgram"
        ? ids.map((i) => ({ input: [tokens[center]], target: tokens[i] }))
        : ids.length
          ? [{ input: ids.map((i) => tokens[i]), target: tokens[center] }]
          : [];
    $("#window-pairs").innerHTML =
      pairs
        .map(
          (p) =>
            `<div class="pair"><span>${p.input.map(esc).join(" + ")}</span><span class="pair-arrow" aria-label="predicts">→</span><strong>${esc(p.target)}</strong></div>`,
        )
        .join("") || '<p class="muted">Add another word to the sentence to form a center–context pair.</p>';
    $("#pair-label").textContent =
      mode === "skipgram"
        ? "CENTER INPUT · CONTEXT TARGETS"
        : "AVERAGED CONTEXT INPUT · CENTER TARGET";
    $("#window-position").textContent =
      `Position ${tokens.length ? center + 1 : 0} of ${tokens.length} · effective radius ${r} · ${pairs.length} prediction${pairs.length === 1 ? "" : "s"}`;
    const all = examples(tokens, radius, mode, dynamic);
    $("#example-count").textContent = `(${all.length})`;
    $("#all-examples").innerHTML = all
      .map(
        (p) =>
          `<div><span>${p.input.map(esc).join(" + ")}</span><b> → </b>${esc(p.target)}</div>`,
      )
      .join("");
    $("#radius-value").textContent = radius;
  }
  function pause() {
    clearInterval(timer);
    timer = null;
    $("#window-play").textContent = "Play window";
  }
  function play() {
    if (timer) {
      pause();
      return;
    }
    if (tokens.length < 2) return;
    $("#window-play").textContent = "Pause";
    timer = setInterval(() => {
      center = (center + 1) % tokens.length;
      render();
    }, +$("#window-speed").value);
  }
  root.querySelectorAll("[data-mode]").forEach(
    (b) =>
      (b.onclick = () => {
        mode = b.dataset.mode;
        root.querySelectorAll("[data-mode]").forEach((x) => {
          x.classList.toggle("active", x === b);
          x.setAttribute("aria-pressed", x === b);
        });
        render();
      }),
  );
  $("#context-sentence").oninput = () => {
    tokens = tokenize($("#context-sentence").value);
    center = 0;
    render();
  };
  $("#sentence-preset").onchange = () => {
    $("#context-sentence").value = $("#sentence-preset").value;
    tokens = tokenize($("#context-sentence").value);
    center = 0;
    render();
  };
  $("#window-radius").oninput = (e) => {
    radius = +e.target.value;
    render();
  };
  $("#dynamic-window").onchange = (e) => {
    dynamic = e.target.checked;
    render();
  };
  $("#window-prev").onclick = () => {
    center = Math.max(0, center - 1);
    render();
  };
  $("#window-next").onclick = () => {
    center = Math.min(tokens.length - 1, center + 1);
    render();
  };
  $("#window-play").onclick = play;
  $("#window-reset").onclick = () => {
    pause();
    center = 0;
    render();
  };
  $("#window-speed").oninput = () => {
    $("#speed-value").textContent = `${$("#window-speed").value} ms`;
    if (timer) {
      pause();
      play();
    }
  };
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) pause();
  });
  render();
}
