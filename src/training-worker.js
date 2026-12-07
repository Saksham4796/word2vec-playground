import {
  seededRandom,
  initializeModel,
  contextIndices,
  noiseDistribution,
  makeSampler,
  negativeSamplingStep,
  pca,
  nearestRows,
  cosine,
} from "./math.js";
export const DEFAULT_CONFIG = {
  architecture: "skipgram",
  dimensions: 24,
  window: 2,
  learningRate: 0.035,
  epochs: 3,
  negativeSamples: 5,
  minCount: 3,
  seed: 42,
  subsampling: false,
  dynamic: true,
};
export function validateConfig(raw = {}) {
  const c = { ...DEFAULT_CONFIG, ...raw };
  for (const [k, label, min, max, integer] of [
    ["dimensions", "Dimensions", 4, 80, true],
    ["window", "Window radius", 1, 8, true],
    ["learningRate", "Initial learning rate", 0.001, 0.2, false],
    ["epochs", "Epochs", 1, 12, true],
    ["negativeSamples", "Negative samples", 1, 20, true],
    ["minCount", "Minimum frequency", 1, 30, true],
    ["seed", "Random seed", 0, 4294967295, true],
  ]) {
    c[k] = Number(c[k]);
    if (
      !Number.isFinite(c[k]) ||
      c[k] < min ||
      c[k] > max ||
      (integer && !Number.isInteger(c[k]))
    )
      throw Error(
        `${label} must be ${integer ? "an integer " : ""}between ${min} and ${max}.`,
      );
  }
  if (!["skipgram", "cbow"].includes(c.architecture))
    throw Error("Choose CBOW or Skip-gram.");
  c.subsampling = Boolean(c.subsampling);
  c.dynamic = Boolean(c.dynamic);
  return c;
}
export function createTrainingState(tokens, raw) {
  const config = validateConfig(raw);
  if (
    !Array.isArray(tokens) ||
    tokens.length < 10 ||
    tokens.length > 50000 ||
    tokens.some((w) => typeof w !== "string")
  )
    throw Error("Choose the text8.json file from the Text8 preparation guide to start training.");
  const counts = new Map();
  for (const w of tokens) counts.set(w, (counts.get(w) || 0) + 1);
  const words = Array.from(counts.keys())
    .filter((w) => counts.get(w) >= config.minCount)
    .sort((a, b) => counts.get(b) - counts.get(a) || a.localeCompare(b));
  if (words.length < 3)
    throw Error("Too few words meet the minimum frequency. Lower Minimum frequency and try again.");
  const index = new Map(words.map((w, i) => [w, i])),
    ids = tokens.filter((w) => index.has(w)).map((w) => index.get(w)),
    frequencies = words.map((w) => counts.get(w)),
    rng = seededRandom(config.seed),
    model = initializeModel(words.length, config.dimensions, config.seed),
    sampler = makeSampler(noiseDistribution(frequencies));
  const s = {
    config,
    words,
    frequencies,
    ids,
    rng,
    model,
    sampler,
    epoch: 0,
    cursor: 0,
    pending: [],
    examples: 0,
    totalLoss: 0,
    windowLoss: 0,
    windowExamples: 0,
    history: [],
    done: false,
    tokenCount: tokens.length,
    filteredTokenCount: ids.length,
    epochExamples: 0,
  };
  prepareEpoch(s);
  return s;
}
function prepareEpoch(s) {
  s.epoch++;
  s.cursor = 0;
  s.pending = [];
  s.epochExamples = 0;
  s.epochIds = s.config.subsampling
    ? s.ids.filter((i) => {
        const f = s.frequencies[i] / s.tokenCount,
          t = 0.001,
          p = Math.min(1, ((Math.sqrt(f / t) + 1) * t) / f);
        return s.rng() < p;
      })
    : s.ids;
  if (s.epochIds.length < 2)
    throw Error(
      "Subsampling left too few tokens; disable it or lower minimum frequency.",
    );
}
export function trainChunk(s, maxExamples = 500) {
  let processed = 0;
  while (processed < maxExamples && !s.done) {
    if (!s.pending.length) {
      if (s.cursor >= s.epochIds.length) {
        if (s.epoch >= s.config.epochs) {
          s.done = true;
          break;
        }
        prepareEpoch(s);
      }
      const i = s.cursor++,
        contexts = contextIndices(
          s.epochIds.length,
          i,
          s.config.window,
          s.config.dynamic ? s.rng : null,
        ).map((j) => s.epochIds[j]);
      if (!contexts.length) continue;
      const center = s.epochIds[i];
      s.pending =
        s.config.architecture === "cbow"
          ? [{ inputs: contexts, target: center }]
          : contexts.map((target) => ({ inputs: [center], target }));
    }
    const example = s.pending.shift(),
      negative = Array.from({ length: s.config.negativeSamples }, () =>
        s.sampler(s.rng),
      );
    const fraction =
        (s.epoch - 1 + s.cursor / s.epochIds.length) / s.config.epochs,
      rate = Math.max(
        s.config.learningRate * 0.0001,
        s.config.learningRate * (1 - fraction),
      );
    const result = negativeSamplingStep(
      s.model.input,
      s.model.output,
      example.inputs,
      example.target,
      negative,
      s.config.dimensions,
      rate,
      true,
      false,
    );
    if (!Number.isFinite(result.loss))
      throw Error("Numerical overflow: reduce the learning rate.");
    s.examples++;
    s.epochExamples++;
    s.totalLoss += result.loss;
    s.windowLoss += result.loss;
    s.windowExamples++;
    processed++;
  }
  return s;
}
export function snapshot(
  s,
  elapsed = 0,
  includeGeometry = true,
  queries = ["anarchism", "government", "history"],
) {
  const hasNewExamples = s.windowExamples > 0,
    loss = hasNewExamples
      ? s.windowLoss / s.windowExamples
      : s.history.at(-1)?.loss || 0;
  const progress = s.done
    ? 1
    : (s.epoch - 1 + s.cursor / s.epochIds.length) / s.config.epochs;
  const sample = {
    examples: s.examples,
    loss,
    progress,
    elapsed,
    epoch: s.epoch,
  };
  if (hasNewExamples) s.history.push(sample);
  s.windowExamples = 0;
  s.windowLoss = 0;
  const payload = {
    ...sample,
    vocabularySize: s.words.length,
    dimensions: s.config.dimensions,
    config: s.config,
    history: s.history.slice(-500),
    tokenCount: s.tokenCount,
    filteredTokenCount: s.filteredTokenCount,
    coverage: s.filteredTokenCount / s.tokenCount,
    meanLoss: s.examples ? s.totalLoss / s.examples : 0,
    epochExamples: s.epochExamples,
  };
  if (includeGeometry) {
    const n = Math.min(80, s.words.length),
      rows = Array.from({ length: n }, (_, i) =>
        s.model.input.subarray(
          i * s.config.dimensions,
          (i + 1) * s.config.dimensions,
        ),
      ),
      projection = pca(rows, 2);
    payload.plot = {
      words: s.words.slice(0, n),
      coordinates: projection.coordinates,
      explainedVariance: projection.explainedVariance,
    };
    payload.neighborhoods = queries.map((w) =>
      nearestRows(s.model.input, s.words, s.config.dimensions, w),
    );
    const a = s.words.indexOf(queries[0]),
      b = s.words.indexOf(queries[1]);
    payload.similarity =
      a < 0 || b < 0
        ? null
        : cosine(
            s.model.input.subarray(
              a * s.config.dimensions,
              (a + 1) * s.config.dimensions,
            ),
            s.model.input.subarray(
              b * s.config.dimensions,
              (b + 1) * s.config.dimensions,
            ),
          );
    payload.similarityWords = queries.slice(0, 2);
  }
  return payload;
}
let state = null,
  paused = false,
  timer = null,
  started = 0,
  pausedAt = 0,
  pausedMs = 0,
  lastReport = 0,
  finishedElapsed = null,
  queries = ["anarchism", "government", "history"];
function elapsed() {
  if (finishedElapsed !== null) return finishedElapsed;
  return (
    (performance.now() -
      started -
      pausedMs -
      (paused ? performance.now() - pausedAt : 0)) /
    1000
  );
}
function sendProgress(type) {
  if (type === "complete" || type === "stopped") finishedElapsed = elapsed();
  postMessage({ type, ...snapshot(state, elapsed(), true, queries) });
}
function tick() {
  if (!state || paused || state.done) return;
  try {
    trainChunk(state, 500);
    if (state.done) {
      sendProgress("complete");
      timer = null;
      return;
    }
    if (performance.now() - lastReport > 250) {
      sendProgress("progress");
      lastReport = performance.now();
    }
    timer = setTimeout(tick, 12);
  } catch (e) {
    postMessage({ type: "error", message: e.message });
    state = null;
  }
}
if (typeof self !== "undefined" && typeof document === "undefined")
  self.onmessage = ({ data }) => {
    try {
      if (data.type === "start") {
        clearTimeout(timer);
        state = createTrainingState(data.tokens, data.config);
        queries = data.queries || ["anarchism", "government", "history"];
        paused = false;
        pausedMs = 0;
        finishedElapsed = null;
        started = performance.now();
        lastReport = started;
        sendProgress("progress");
        timer = setTimeout(tick, 0);
      } else if (data.type === "pause" && state && !state.done && !paused) {
        paused = true;
        pausedAt = performance.now();
        clearTimeout(timer);
        postMessage({ type: "paused" });
      } else if (data.type === "resume" && state && !state.done && paused) {
        pausedMs += performance.now() - pausedAt;
        paused = false;
        postMessage({ type: "resumed" });
        timer = setTimeout(tick, 0);
      } else if (data.type === "stop" && state) {
        clearTimeout(timer);
        sendProgress("stopped");
        state.done = true;
        paused = false;
      } else if (data.type === "inspect" && state) {
        queries = (data.words || queries).slice(0, 5);
        postMessage({
          type: "inspection",
          neighborhoods: queries.map((w) =>
            nearestRows(
              state.model.input,
              state.words,
              state.config.dimensions,
              w,
            ),
          ),
          ...snapshot(state, elapsed(), true, queries),
        });
      }
    } catch (e) {
      postMessage({ type: "error", message: e.message });
    }
  };
