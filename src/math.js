/** Independent, deterministic numerical kernels. Matrices are flat row-major arrays. */
export function dot(a, b) {
  if (a.length !== b.length) throw Error("Vector dimensions must agree");
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}
export function norm(a) {
  return Math.sqrt(dot(a, a));
}
export function cosine(a, b) {
  const n = norm(a) * norm(b);
  return n > 0 ? Math.max(-1, Math.min(1, dot(a, b) / n)) : 0;
}
export function normalize(a) {
  const n = norm(a);
  return Float64Array.from(a, (x) => (n ? x / n : 0));
}
export function euclidean(a, b) {
  if (a.length !== b.length) throw Error("Vector dimensions must agree");
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return Math.sqrt(s);
}
export function sigmoid(x) {
  return x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));
}
export function softplus(x) {
  return Math.max(x, 0) + Math.log1p(Math.exp(-Math.abs(x)));
}
export function logSigmoid(x) {
  return -softplus(-x);
}
export function logSumExp(xs) {
  if (!xs.length || Array.from(xs).some((x) => !Number.isFinite(x)))
    throw Error("Expected nonempty finite logits");
  const m = Math.max(...xs);
  return m + Math.log(Array.from(xs).reduce((s, x) => s + Math.exp(x - m), 0));
}
export function softmax(xs) {
  const l = logSumExp(xs);
  return Float64Array.from(xs, (x) => Math.exp(x - l));
}
export function seededRandom(seed = 42) {
  let a = Number(seed) >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export function contextIndices(length, center, radius, random = null) {
  if (
    !Number.isInteger(center) ||
    center < 0 ||
    center >= length ||
    !Number.isInteger(radius) ||
    radius < 1
  )
    throw Error("Invalid context window");
  const r = random ? 1 + Math.floor(random() * radius) : radius;
  const out = [];
  for (
    let j = Math.max(0, center - r);
    j <= Math.min(length - 1, center + r);
    j++
  )
    if (j !== center) out.push(j);
  return out;
}
export function noiseDistribution(counts, exponent = 0.75) {
  if (!counts.length || counts.some((x) => !Number.isFinite(x) || x <= 0))
    throw Error("Expected positive frequencies");
  const weights = counts.map((x) => x ** exponent),
    total = weights.reduce((a, b) => a + b, 0);
  return weights.map((x) => x / total);
}
export function makeSampler(probabilities) {
  let sum = 0;
  const cumulative = probabilities.map((p) => (sum += p));
  if (!(sum > 0)) throw Error("Empty sampling distribution");
  return (random) => {
    const x = random() * sum;
    let lo = 0,
      hi = cumulative.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (x < cumulative[mid]) hi = mid;
      else lo = mid + 1;
    }
    return lo;
  };
}
export function initializeModel(
  size,
  dimensions,
  seed = 42,
  randomOutput = false,
) {
  const rng = seededRandom(seed);
  return {
    input: Float64Array.from(
      { length: size * dimensions },
      () => (rng() - 0.5) / dimensions,
    ),
    output: Float64Array.from({ length: size * dimensions }, () =>
      randomOutput ? (rng() - 0.5) / dimensions : 0,
    ),
    dimensions,
    size,
  };
}
function checkExample(input, output, indices, target, d) {
  if (
    !Number.isInteger(d) ||
    d < 1 ||
    input.length !== output.length ||
    input.length % d ||
    !indices.length
  )
    throw Error("Invalid model dimensions");
  const n = input.length / d;
  if (
    !Number.isInteger(target) ||
    target < 0 ||
    target >= n ||
    indices.some((i) => !Number.isInteger(i) || i < 0 || i >= n)
  )
    throw Error("Word index out of range");
  return n;
}
function averageRows(input, indices, d) {
  const h = new Float64Array(d);
  for (const i of indices)
    for (let k = 0; k < d; k++) h[k] += input[i * d + k] / indices.length;
  return h;
}
/** Full softmax, gradients evaluated before any update; repeated CBOW rows accumulate. */
export function fullSoftmaxStep(
  input,
  output,
  indices,
  target,
  d,
  learningRate = 0,
  apply = false,
) {
  const n = checkExample(input, output, indices, target, d),
    h = averageRows(input, indices, d),
    logits = new Float64Array(n);
  for (let j = 0; j < n; j++)
    for (let k = 0; k < d; k++) logits[j] += output[j * d + k] * h[k];
  const probabilities = softmax(logits),
    loss = logSumExp(logits) - logits[target],
    inputGradient = new Float64Array(input.length),
    outputGradient = new Float64Array(output.length),
    hiddenGradient = new Float64Array(d);
  for (let j = 0; j < n; j++) {
    const delta = probabilities[j] - (j === target ? 1 : 0);
    for (let k = 0; k < d; k++) {
      outputGradient[j * d + k] = delta * h[k];
      hiddenGradient[k] += delta * output[j * d + k];
    }
  }
  for (const i of indices)
    for (let k = 0; k < d; k++)
      inputGradient[i * d + k] += hiddenGradient[k] / indices.length;
  if (apply) {
    for (let i = 0; i < input.length; i++) {
      input[i] -= learningRate * inputGradient[i];
      output[i] -= learningRate * outputGradient[i];
    }
  }
  return {
    h,
    logits,
    probabilities,
    loss,
    inputGradient,
    outputGradient,
    hiddenGradient,
  };
}
/** Negative samples are sampled with replacement. A positive collision is permitted and
 * represents another independently sampled noise term. Repeated rows aggregate gradients.
 * This is the stated K-draw NCE-style binary logistic objective, not the C code's skip policy. */
export function negativeSamplingStep(
  input,
  output,
  indices,
  target,
  negatives,
  d,
  learningRate = 0,
  apply = false,
  inspect = true,
) {
  const n = checkExample(input, output, indices, target, d);
  if (negatives.some((i) => !Number.isInteger(i) || i < 0 || i >= n))
    throw Error("Negative index out of range");
  const h = averageRows(input, indices, d),
    hiddenGradient = new Float64Array(d),
    outputGradients = new Map(),
    terms = [];
  let loss = 0;
  for (let t = 0; t <= negatives.length; t++) {
    const j = t ? negatives[t - 1] : target,
      label = t ? 0 : 1;
    let score = 0;
    for (let k = 0; k < d; k++) score += h[k] * output[j * d + k];
    const probability = sigmoid(score),
      delta = probability - label;
    loss += label ? softplus(-score) : softplus(score);
    let g = outputGradients.get(j);
    if (!g) {
      g = new Float64Array(d);
      outputGradients.set(j, g);
    }
    for (let k = 0; k < d; k++) {
      hiddenGradient[k] += delta * output[j * d + k];
      g[k] += delta * h[k];
    }
    if (inspect)
      terms.push({
        index: j,
        label,
        score,
        probability,
        loss: label ? softplus(-score) : softplus(score),
      });
  }
  const inputGradients = new Map();
  for (const i of indices) {
    let g = inputGradients.get(i);
    if (!g) {
      g = new Float64Array(d);
      inputGradients.set(i, g);
    }
    for (let k = 0; k < d; k++) g[k] += hiddenGradient[k] / indices.length;
  }
  if (apply) {
    for (const [i, g] of inputGradients)
      for (let k = 0; k < d; k++) input[i * d + k] -= learningRate * g[k];
    for (const [i, g] of outputGradients)
      for (let k = 0; k < d; k++) output[i * d + k] -= learningRate * g[k];
  }
  return { loss, h, hiddenGradient, inputGradients, outputGradients, terms };
}
/** Centered PCA by covariance power iteration with orthogonal deflation. */
export function pca(rows, components = 3) {
  if (!rows.length)
    return { coordinates: [], components: [], mean: [], explainedVariance: [] };
  const n = rows.length,
    d = rows[0].length,
    k = Math.min(components, d),
    mean = new Float64Array(d);
  for (const row of rows) {
    if (row.length !== d || Array.from(row).some((x) => !Number.isFinite(x)))
      throw Error("PCA requires finite, equal-size rows");
    for (let j = 0; j < d; j++) mean[j] += row[j] / n;
  }
  const centered = rows.map((row) =>
      Float64Array.from(row, (x, j) => x - mean[j]),
    ),
    cov = new Float64Array(d * d);
  for (const row of centered)
    for (let a = 0; a < d; a++)
      for (let b = 0; b <= a; b++)
        cov[a * d + b] += (row[a] * row[b]) / Math.max(1, n - 1);
  for (let a = 0; a < d; a++)
    for (let b = 0; b < a; b++) cov[b * d + a] = cov[a * d + b];
  let trace = 0;
  for (let i = 0; i < d; i++) trace += cov[i * d + i];
  const basis = [],
    explainedVariance = [],
    rng = seededRandom(73);
  for (let c = 0; c < k; c++) {
    let v = normalize(Float64Array.from({ length: d }, () => rng() - 0.5));
    for (let it = 0; it < 100; it++) {
      const q = new Float64Array(d);
      for (let a = 0; a < d; a++)
        for (let b = 0; b < d; b++) q[a] += cov[a * d + b] * v[b];
      for (const u of basis) {
        const proj = dot(q, u);
        for (let j = 0; j < d; j++) q[j] -= proj * u[j];
      }
      const qnorm = norm(q);
      if (qnorm < 1e-14) {
        v = new Float64Array(d);
        break;
      }
      const next = Float64Array.from(q, (x) => x / qnorm),
        change = euclidean(next, v);
      v = next;
      if (change < 1e-9) break;
    }
    let eigen = 0;
    for (let a = 0; a < d; a++)
      for (let b = 0; b < d; b++) eigen += v[a] * cov[a * d + b] * v[b];
    let pivot = 0;
    for (let j = 1; j < d; j++)
      if (Math.abs(v[j]) > Math.abs(v[pivot])) pivot = j;
    if (v[pivot] < 0) v = Float64Array.from(v, (x) => -x);
    basis.push(v);
    explainedVariance.push(trace ? Math.max(0, eigen) / trace : 0);
  }
  return {
    coordinates: centered.map((row) => basis.map((v) => dot(row, v))),
    components: basis.map((x) => Array.from(x)),
    mean: Array.from(mean),
    explainedVariance,
  };
}
export function nearestRows(input, words, dimensions, word, count = 5) {
  const index = words.indexOf(word);
  if (index < 0) return { word, missing: true, neighbors: [] };
  const query = input.subarray(index * dimensions, (index + 1) * dimensions),
    scores = [];
  for (let j = 0; j < words.length; j++)
    if (j !== index)
      scores.push({
        word: words[j],
        similarity: cosine(
          query,
          input.subarray(j * dimensions, (j + 1) * dimensions),
        ),
      });
  scores.sort(
    (a, b) => b.similarity - a.similarity || a.word.localeCompare(b.word),
  );
  return { word, missing: false, neighbors: scores.slice(0, count) };
}
