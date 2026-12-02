import test from "node:test";
import assert from "node:assert/strict";
import {
  dot,
  norm,
  cosine,
  normalize,
  euclidean,
  sigmoid,
  softplus,
  logSigmoid,
  softmax,
  logSumExp,
  seededRandom,
  contextIndices,
  noiseDistribution,
  makeSampler,
  initializeModel,
  fullSoftmaxStep,
  negativeSamplingStep,
  pca,
  nearestRows,
} from "../src/math.js";
import {
  createTrainingState,
  trainChunk,
  snapshot,
  validateConfig,
} from "../src/training-worker.js";
function near(actual, expected, tolerance = 1e-9) {
  assert.ok(
    Math.abs(actual - expected) < tolerance,
    `${actual} != ${expected} (tolerance ${tolerance})`,
  );
}
function gradientCheck(objective, parameters, gradient) {
  let maxError = 0;
  for (let i = 0; i < parameters.length; i++) {
    const previous = parameters[i],
      epsilon = 1e-5;
    parameters[i] = previous + epsilon;
    const plus = objective();
    parameters[i] = previous - epsilon;
    const minus = objective();
    parameters[i] = previous;
    const numerical = (plus - minus) / (2 * epsilon);
    maxError = Math.max(maxError, Math.abs(numerical - gradient[i]));
    near(numerical, gradient[i], 2e-8);
  }
  return maxError;
}
function flattenGradient(map, length, d) {
  const result = new Float64Array(length);
  for (const [i, g] of map)
    for (let j = 0; j < d; j++) result[i * d + j] = g[j];
  return result;
}

test("vector metrics, normalization, zero vectors, and unequal dimensions", () => {
  near(dot([1, 2, 3], [4, 5, 6]), 32);
  near(norm([3, 4]), 5);
  near(cosine([1, 0], [0, 1]), 0);
  near(cosine([1, 2], [2, 4]), 1);
  near(cosine([0, 0], [2, 4]), 0);
  near(euclidean([1, 2], [4, 6]), 5);
  assert.deepEqual([...normalize([0, 0])], [0, 0]);
  near(norm(normalize([5, 7, 9])), 1);
  assert.throws(() => dot([1], [1, 2]));
});
test("stable sigmoid and binary logistic loss at extreme logits", () => {
  near(sigmoid(1000), 1);
  near(sigmoid(-1000), 0);
  near(softplus(1000), 1000);
  near(softplus(-1000), 0);
  near(logSigmoid(-1000), -1000);
  assert.ok(Number.isFinite(logSigmoid(1e300)));
  near(sigmoid(0), 0.5);
  near(softplus(0), Math.log(2));
});
test("stable softmax, log-sum-exp, translation invariance, invalid input", () => {
  const p = softmax([1000, 1001, 999]);
  near(
    [...p].reduce((a, b) => a + b, 0),
    1,
  );
  softmax([0, 1, -1]).forEach((x, i) => near(x, p[i]));
  near(logSumExp([1000, 1000]), 1000 + Math.log(2));
  assert.throws(() => softmax([]));
  assert.throws(() => softmax([Infinity]));
  assert.throws(() => softmax([NaN]));
});
test("fixed windows truncate boundaries and exclude the center", () => {
  assert.deepEqual(contextIndices(9, 0, 2), [1, 2]);
  assert.deepEqual(contextIndices(9, 4, 2), [2, 3, 5, 6]);
  assert.deepEqual(contextIndices(9, 8, 2), [6, 7]);
  assert.deepEqual(contextIndices(1, 0, 2), []);
  assert.throws(() => contextIndices(4, 4, 2));
  assert.throws(() => contextIndices(4, 2, 0));
});
test("dynamic window radii are seeded, bounded, and include near neighbors", () => {
  const a = seededRandom(42),
    b = seededRandom(42),
    lengths = new Set();
  for (let i = 0; i < 100; i++) {
    const x = contextIndices(21, 10, 5, a),
      y = contextIndices(21, 10, 5, b);
    assert.deepEqual(x, y);
    lengths.add(x.length);
    assert.ok(x.includes(9) && x.includes(11));
    assert.ok(x.every((j) => Math.abs(j - 10) <= 5 && j !== 10));
  }
  assert.equal(lengths.size, 5);
});
test("CBOW contexts and Skip-gram pair count derive from the same windows", () => {
  const sequence = ["a", "b", "c"],
    cbow = sequence.map((target, i) => ({
      inputs: contextIndices(3, i, 1).map((j) => sequence[j]),
      target,
    })),
    sg = sequence.flatMap((center, i) =>
      contextIndices(3, i, 1).map((j) => [center, sequence[j]]),
    );
  assert.deepEqual(cbow, [
    { inputs: ["b"], target: "a" },
    { inputs: ["a", "c"], target: "b" },
    { inputs: ["b"], target: "c" },
  ]);
  assert.deepEqual(sg, [
    ["a", "b"],
    ["b", "a"],
    ["b", "c"],
    ["c", "b"],
  ]);
});
test("noise distribution uses the three-quarter power and sums to one", () => {
  const p = noiseDistribution([1, 16, 81]);
  near(p[1] / p[0], 8);
  near(p[2] / p[0], 27);
  near(
    p.reduce((a, b) => a + b),
    1,
  );
  assert.ok(p[0] > 1 / 98);
  assert.throws(() => noiseDistribution([1, 0]));
  assert.throws(() => noiseDistribution([]));
});
test("inverse-CDF sampler reproduces the requested distribution", () => {
  const probs = [0.1, 0.2, 0.7],
    sample = makeSampler(probs),
    rng = seededRandom(91),
    counts = [0, 0, 0];
  for (let i = 0; i < 60000; i++) counts[sample(rng)]++;
  counts.forEach((x, i) => near(x / 60000, probs[i], 0.008));
});
test("initialization and random sequence reproducibility", () => {
  assert.deepEqual(initializeModel(8, 4, 12), initializeModel(8, 4, 12));
  assert.notDeepEqual(
    initializeModel(8, 4, 12).input,
    initializeModel(8, 4, 13).input,
  );
  assert.ok(initializeModel(8, 4, 12).input.every((x) => Math.abs(x) <= 0.125));
  assert.ok(initializeModel(8, 4, 12).output.every((x) => x === 0));
});
test("full softmax forward lookup, context average, normalization and cross entropy", () => {
  const input = Float64Array.from([1, 2, 3, 4, -1, 0]),
    output = Float64Array.from([0.2, 0.3, -0.1, 0.4, 0.5, -0.2]),
    result = fullSoftmaxStep(input, output, [0, 1], 2, 2);
  assert.deepEqual([...result.h], [2, 3]);
  near(result.logits[0], 1.3);
  near(result.logits[1], 1);
  near(result.logits[2], 0.4);
  near(result.loss, -Math.log(result.probabilities[2]));
  near(
    [...result.probabilities].reduce((a, b) => a + b),
    1,
  );
});
for (const [name, indices] of [
  ["Skip-gram", [1]],
  ["CBOW", [0, 2]],
  ["CBOW with repeated input rows", [0, 0, 2]],
])
  test(`finite-difference full-softmax gradients: ${name}`, () => {
    const m = initializeModel(4, 3, 83, true),
      r = fullSoftmaxStep(m.input, m.output, indices, 2, 3),
      objective = () => fullSoftmaxStep(m.input, m.output, indices, 2, 3).loss;
    gradientCheck(objective, m.input, r.inputGradient);
    gradientCheck(objective, m.output, r.outputGradient);
  });
for (const [name, indices, negative] of [
  ["Skip-gram", [1], [0, 3]],
  ["CBOW", [0, 2], [0, 3]],
  [
    "repeated CBOW and noise indices, including positive collision",
    [0, 0, 2],
    [2, 2, 3, 3, 3],
  ],
])
  test(`finite-difference negative-sampling gradients: ${name}`, () => {
    const m = initializeModel(4, 3, 52, true),
      r = negativeSamplingStep(m.input, m.output, indices, 2, negative, 3),
      objective = () =>
        negativeSamplingStep(m.input, m.output, indices, 2, negative, 3).loss;
    gradientCheck(
      objective,
      m.input,
      flattenGradient(r.inputGradients, m.input.length, 3),
    );
    gradientCheck(
      objective,
      m.output,
      flattenGradient(r.outputGradients, m.output.length, 3),
    );
  });
test("negative sampling duplicates retain distinct loss terms", () => {
  const input = Float64Array.from([1, 2, 3, 4]),
    output = Float64Array.from([0.2, 0.3, -0.1, 0.4]),
    r = negativeSamplingStep(input, output, [0], 1, [0, 0, 1], 2);
  near(r.loss, softplus(-0.7) + 2 * softplus(0.8) + softplus(0.7));
  assert.equal(r.terms.length, 4);
  assert.equal(r.outputGradients.size, 2);
});
test("gradient updates lower the same objective with a small learning rate", () => {
  for (const kind of ["full", "negative"]) {
    const m = initializeModel(5, 3, 17, true),
      fn =
        kind === "full"
          ? (apply) =>
              fullSoftmaxStep(m.input, m.output, [0, 0, 2], 1, 3, 0.01, apply)
          : (apply) =>
              negativeSamplingStep(
                m.input,
                m.output,
                [0, 0, 2],
                1,
                [3, 3, 4],
                3,
                0.01,
                apply,
              ),
      before = fn(false).loss;
    fn(true);
    assert.ok(fn(false).loss < before);
  }
});
test("PCA fits a centered linear subspace with orthogonal components", () => {
  const rows = Array.from({ length: 21 }, (_, i) => {
      const x = i - 10;
      return [10 + x, 20 + 2 * x, 30 - 3 * x];
    }),
    result = pca(rows, 3);
  result.mean.forEach((x, i) => near(x, [10, 20, 30][i]));
  near(result.explainedVariance[0], 1, 1e-8);
  for (const p of result.coordinates) near(Math.hypot(...p.slice(1)), 0, 1e-7);
  near(norm(result.components[0]), 1);
  const reconstructed = result.coordinates.map((p) =>
    result.mean.map(
      (m, j) => m + p.reduce((s, x, k) => s + x * result.components[k][j], 0),
    ),
  );
  rows.forEach((row, i) =>
    row.forEach((x, j) => near(reconstructed[i][j], x, 1e-7)),
  );
});
test("PCA preserves all distances when all dimensions are retained", () => {
  const rng = seededRandom(2),
    rows = Array.from({ length: 25 }, () => [
      rng() * 5 + 3,
      rng() * 2 - 4,
      rng() + 9,
    ]),
    result = pca(rows, 3);
  near(
    result.explainedVariance.reduce((a, b) => a + b),
    1,
    1e-7,
  );
  for (let i = 1; i < rows.length; i++)
    near(
      euclidean(rows[0], rows[i]),
      euclidean(result.coordinates[0], result.coordinates[i]),
      1e-7,
    );
  for (let a = 0; a < 3; a++)
    for (let b = 0; b < a; b++)
      near(dot(result.components[a], result.components[b]), 0, 1e-7);
});
test("PCA handles empty and constant data without NaN", () => {
  assert.deepEqual(pca([]).coordinates, []);
  assert.deepEqual(
    pca(
      [
        [1, 1],
        [1, 1],
      ],
      2,
    ).coordinates,
    [
      [0, 0],
      [0, 0],
    ],
  );
  assert.throws(() => pca([[1], [NaN]]));
});
test("nearest neighbors use cosine, omit self, handle unknown and zero rows", () => {
  const r = nearestRows(
    Float64Array.from([1, 0, 2, 0, 0, 1, 0, 0]),
    ["a", "b", "c", "d"],
    2,
    "a",
    3,
  );
  assert.equal(r.neighbors[0].word, "b");
  near(r.neighbors[0].similarity, 1);
  assert.ok(!r.neighbors.some((x) => x.word === "a"));
  assert.equal(
    nearestRows(new Float64Array(8), ["a", "b", "c", "d"], 2, "missing")
      .missing,
    true,
  );
});
test("hyperparameters reject non-finite, fractional, and out-of-range inputs", () => {
  assert.throws(() => validateConfig({ dimensions: Infinity }));
  assert.throws(() => validateConfig({ epochs: 1.2 }));
  assert.throws(() => validateConfig({ learningRate: 0 }));
  assert.throws(() => validateConfig({ architecture: "transformer" }));
  assert.throws(() => createTrainingState(Array(20).fill("one"), {}));
});
const trainingTokens =
  "one two three four five six seven eight nine ten one two three four one two three four five six seven eight nine ten".split(
    " ",
  );
for (const architecture of ["skipgram", "cbow"])
  test(`actual ${architecture} training is seeded and independent of batch scheduling`, () => {
    const cfg = {
        architecture,
        dimensions: 4,
        minCount: 1,
        epochs: 2,
        seed: 200,
        negativeSamples: 3,
      },
      a = createTrainingState(trainingTokens, cfg),
      b = createTrainingState(trainingTokens, cfg),
      initial = Array.from(a.model.input);
    while (!a.done) trainChunk(a, 1);
    while (!b.done) trainChunk(b, 23);
    assert.deepEqual(a.model.input, b.model.input);
    assert.deepEqual(a.model.output, b.model.output);
    near(a.totalLoss, b.totalLoss);
    assert.notDeepEqual(Array.from(a.model.input), initial);
    assert.ok(a.examples > 0);
    assert.ok(a.model.input.every(Number.isFinite));
    const result = snapshot(a, 1.2, true, ["one", "two"]);
    assert.equal(result.progress, 1);
    assert.equal(result.vocabularySize, 10);
    assert.equal(result.dimensions, 4);
    assert.equal(result.epoch, 2);
    assert.equal(result.neighborhoods[0].neighbors.length, 5);
    assert.ok(result.meanLoss > 0);
  });
test("subsampling and dynamic windows remain reproducible for a fixed seed", () => {
  const tokens = Array.from({ length: 100 }, () => trainingTokens).flat(),
    cfg = {
      dimensions: 4,
      minCount: 1,
      epochs: 1,
      subsampling: true,
      dynamic: true,
      seed: 23,
    },
    a = createTrainingState(tokens, cfg),
    b = createTrainingState(tokens, cfg);
  while (!a.done) trainChunk(a, 7);
  while (!b.done) trainChunk(b, 50);
  assert.deepEqual(a.model.input, b.model.input);
  assert.equal(a.examples, b.examples);
  assert.ok(a.epochIds.length < a.ids.length);
});
test("inspection snapshots do not fabricate new loss history points", () => {
  const s = createTrainingState(trainingTokens, {
    dimensions: 4,
    minCount: 1,
    epochs: 1,
  });
  trainChunk(s, 10);
  const first = snapshot(s, 1, false);
  assert.equal(first.history.length, 1);
  const second = snapshot(s, 2, false);
  assert.equal(second.history.length, 1);
  near(second.loss, first.loss);
  while (!s.done) trainChunk(s, 100);
  const last = snapshot(s, 3, false),
    again = snapshot(s, 4, false);
  assert.equal(again.history.length, last.history.length);
  near(again.loss, last.loss);
});
