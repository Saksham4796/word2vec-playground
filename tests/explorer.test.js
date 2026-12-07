import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { createHash } from "node:crypto";
import {
  EmbeddingModel,
  dot,
  cosine,
  norm,
  euclidean,
  analogyVector,
  projectPoint,
  projectVector,
  verifyProjectionCoordinates,
} from "../src/embedding-worker.js";
import { parseOriginalSubset } from "../src/explorer.js";
const close = (a, b, tolerance = 1e-9) =>
  assert.ok(Math.abs(a - b) < tolerance, `${a} differs from ${b}`);
const toy = () =>
  new EmbeddingModel(
    ["right", "up", "diagonal", "left", "zero", "alsoRight"],
    new Float32Array([1, 0, 0, 1, 1, 1, -1, 0, 0, 0, 2, 0]),
    2,
  );
test("cosine is scale invariant and handles zero vectors explicitly", () => {
  close(cosine([1, 2], [3, 6]), 1);
  close(cosine([1, 0], [0, 1]), 0);
  close(cosine([1, 0], [-1, 0]), -1);
  assert.equal(cosine([0, 0], [1, 0]), null);
});
test("dot product, norm, and Euclidean distances use original values", () => {
  assert.equal(dot([1, 2], [3, 4]), 11);
  assert.equal(norm([3, 4]), 5);
  assert.equal(euclidean([1, 2], [4, 6]), 5);
});
test("exact ranking scans full vocabulary, excludes input, and uses index-order ties", () => {
  const m = toy();
  assert.deepEqual(
    m.neighbors("right", 3).map((r) => r.word),
    ["alsoRight", "diagonal", "up"],
  );
  assert.deepEqual(
    m.nearest([1, 0], 2, []).map((r) => r.word),
    ["right", "alsoRight"],
  );
});
test("least cosine ranking is a genuine exhaustive reversed search", () => {
  assert.deepEqual(
    toy()
      .neighbors("right", 2, true)
      .map((r) => r.word),
    ["left", "up"],
  );
});
test("zero queries and unknown case-sensitive entries fail explicitly", () => {
  assert.throws(() => toy().neighbors("zero", 3), /zero norm/);
  assert.throws(() => toy().vector("Right"), /case-sensitive/);
});
test("original vector data remains unchanged after all operations", () => {
  const m = toy(),
    before = new Float32Array(m.vectors);
  m.neighbors("right", 3);
  m.analogy("right", "left", "up", true, 3);
  m.similarity("right", "up");
  m.inspect("diagonal");
  m.relationships([
    ["right", "up"],
    ["up", "left"],
  ]);
  assert.deepEqual(m.vectors, before);
});
test("raw and normalized analogies have the stated arithmetic", () => {
  assert.deepEqual([...analogyVector([2, 0], [0, 2], [1, 1], false)], [3, -1]);
  const q = analogyVector([2, 0], [0, 2], [1, 1], true);
  close(q[0], 1 + 1 / Math.sqrt(2));
  close(q[1], -1 + 1 / Math.sqrt(2));
});
test("projection distinguishes affine points from linear displacements", () => {
  const p = {
    mean: [2, 3],
    components: [
      [1, 0],
      [0, 1],
    ],
  };
  assert.deepEqual(projectPoint([5, 7], p), [3, 4]);
  assert.deepEqual(projectVector([5, 7], p), [5, 7]);
  const a = projectPoint([8, 7], p),
    b = projectPoint([3, 5], p);
  assert.deepEqual(
    a.map((v, i) => v - b[i]),
    projectVector([5, 2], p),
  );
});
test("relationship similarities use displacement vectors, not projected points", () => {
  const m = new EmbeddingModel(
    ["a", "b", "c", "d"],
    new Float32Array([0, 0, 1, 1, 1, 0, 2, 1]),
    2,
  );
  close(
    m.relationships([
      ["a", "b"],
      ["c", "d"],
    ]).matrix[0][1],
    1,
  );
});
test("matrix is symmetric and has correct diagonal", () => {
  const m = toy(),
    r = m.matrix(["right", "up", "diagonal"]);
  close(r.values[0][0], 1);
  close(r.values[0][1], 0);
  close(r.values[0][2], r.values[2][0]);
});
test("shape, uniqueness, and non-finite values are rejected", () => {
  assert.throws(
    () => new EmbeddingModel(["a", "b"], new Float32Array(3), 2),
    /shape/,
  );
  assert.throws(
    () => new EmbeddingModel(["a", "a"], new Float32Array(4), 2),
    /unique/,
  );
  assert.throws(
    () => new EmbeddingModel(["a"], new Float32Array([NaN, 1]), 2),
    /non-finite/,
  );
});
test("local import rejects unrelated or truncated model formats", async () => {
  await assert.rejects(
    parseOriginalSubset(new ArrayBuffer(3)),
    /not a Word2Vec Playground model/,
  );
  await assert.rejects(parseOriginalSubset(new ArrayBuffer(10)), /cannot be read as a Word2Vec Playground model/);
});

const prepared = new URL("../data/prepared/", import.meta.url);
if (existsSync(new URL("manifest.json", prepared))) {
  const manifest = JSON.parse(
    readFileSync(new URL("manifest.json", prepared), "utf8"),
  );
  const vocabulary = JSON.parse(
    readFileSync(new URL("vocab.json", prepared), "utf8"),
  );
  const projection = JSON.parse(
    readFileSync(new URL("projection.json", prepared), "utf8"),
  );
  const buffers = manifest.chunks.map((c) =>
    readFileSync(new URL(c.file, prepared)),
  );
  const raw = Buffer.concat(buffers);
  const vectors = new Float32Array(
    raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength),
  );
  const model = new EmbeddingModel(vocabulary, vectors, 300, projection);
  const reference = JSON.parse(
    readFileSync(new URL("reference-results.json", prepared), "utf8"),
  );
  test("actual dataset is exactly 50,000 unique original 300D float32 vectors", () => {
    assert.equal(vocabulary.length, 50000);
    assert.equal(new Set(vocabulary).size, 50000);
    assert.equal(vectors.length, 15000000);
    assert.equal(raw.byteLength, 60000000);
    assert.equal(
      createHash("sha256").update(raw).digest("hex"),
      manifest.vectorsSha256,
    );
  });
  test("all chunk SHA-256 hashes match the reproducible manifest", () => {
    manifest.chunks.forEach((c, i) =>
      assert.equal(
        createHash("sha256").update(buffers[i]).digest("hex"),
        c.sha256,
      ),
    );
  });
  for (const r of reference.similarities)
    test(`Python parity: similarity ${r.a} / ${r.b}`, () => {
      const got = model.similarity(r.a, r.b);
      close(got.cosine, r.cosine);
      close(got.distance, r.euclidean);
    });
  for (const r of reference.neighbors)
    test(`Python parity: full-vocabulary neighbors of ${r.word}`, () => {
      const got = model.neighbors(r.word, 10);
      const expected = r.top || r.neighbors || r.results;
      assert.deepEqual(
        got.map((x) => x.word),
        expected.map((x) => x.word),
      );
      got.forEach((x, i) =>
        close(x.cosine, expected[i].score ?? expected[i].cosine),
      );
    });
  for (const r of reference.analogies)
    test(`Python parity: ${r.a} − ${r.b} + ${r.c}, ${r.normalized ? "normalized" : "raw"}`, () => {
      const got = model.analogy(r.a, r.b, r.c, r.normalized, 10);
      const expected = r.top || r.candidates || r.results;
      assert.deepEqual(
        got.candidates.map((x) => x.word),
        expected.map((x) => x.word),
      );
      got.candidates.forEach((x, i) =>
        close(x.cosine, expected[i].score ?? expected[i].cosine),
      );
    });
  test("global PCA points agree with independent Python coordinates", () => {
    for (const w of ["king", "cat", "Paris", "mathematics"]) {
      const i = model.id(w),
        p = projectPoint(model.vector(w), projection);
      p.forEach((x, j) => close(x, projection.coordinates[i][j], 1e-10));
    }
  });
  test("PCA basis is orthonormal and variance ratios are valid", () => {
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 3; j++)
        close(
          dot(projection.components[i], projection.components[j]),
          i === j ? 1 : 0,
          1e-10,
        );
    assert.ok(projection.explainedVariance.reduce((a, b) => a + b, 0) < 1);
    assert.ok(projection.explainedVariance.every((x) => x > 0));
  });
  test("prepared local import round trips and integrity check passes", async () => {
    const b = readFileSync(new URL("google-news.w2v", prepared));
    const p = await parseOriginalSubset(
      b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength),
    );
    assert.deepEqual(p.vocabulary, vocabulary);
    assert.equal(p.vectors.length, 15000000);
    assert.equal(p.vectors[14999999], vectors[14999999]);
  });
  test("all operations preserve original model checksum", () => {
    assert.equal(
      createHash("sha256").update(new Uint8Array(vectors.buffer)).digest("hex"),
      manifest.vectorsSha256,
    );
  });
  const packageBytes = readFileSync(new URL("google-news.w2v", prepared));
  const packageHeaderLength = packageBytes.readUInt32LE(0);
  const originalHeader = JSON.parse(packageBytes.subarray(4, 4 + packageHeaderLength).toString('utf8'));
  const hash = bytes => createHash('sha256').update(bytes).digest('hex');
  const round = x => Math.round(x * 1e6) / 1e6;
  const crossPlatformPins = {
    expectedVocabularySha256: hash(JSON.stringify(vocabulary)),
    expectedProjectionBasisSha256: hash(JSON.stringify({mean:projection.mean.map(round),components:projection.components.map(c=>c.map(round)),explainedVariance:projection.explainedVariance.map(round)})),
  };
  const repackage = edit => {
    const header = structuredClone(originalHeader); edit(header);
    const encoded = Buffer.from(JSON.stringify(header)); const length = Buffer.alloc(4); length.writeUInt32LE(encoded.length);
    const packed = Buffer.concat([length, encoded, raw]);
    return packed.buffer.slice(packed.byteOffset, packed.byteOffset + packed.byteLength);
  };
  test('known exact package uses its verified fast path',async()=>{
    const parsed = await parseOriginalSubset(packageBytes.buffer.slice(packageBytes.byteOffset, packageBytes.byteOffset+packageBytes.byteLength),manifest.vectorsSha256,hash(packageBytes),crossPlatformPins);
    assert.equal(parsed.projectionNeedsValidation,false);
  });
  test('platform-level PCA rounding differences preserve exact original vectors and validate every point',async()=>{
    const alternate = repackage(h=>{h.projection.mean[0]+=1e-12;});
    const parsed = await parseOriginalSubset(alternate,manifest.vectorsSha256,hash(packageBytes),crossPlatformPins);
    assert.equal(parsed.projectionNeedsValidation,true);
    assert.ok(verifyProjectionCoordinates(parsed.vectors,300,parsed.projection)<1e-5);
    assert.equal(hash(new Uint8Array(parsed.vectors.buffer)),manifest.vectorsSha256);
  });
  test('renamed or reordered vocabulary is rejected even with authentic vector bytes',async()=>{
    const alternate = repackage(h=>{[h.vocabulary[0],h.vocabulary[1]]=[h.vocabulary[1],h.vocabulary[0]];});
    await assert.rejects(parseOriginalSubset(alternate,manifest.vectorsSha256,hash(packageBytes),crossPlatformPins),/vocabulary does not match/);
  });
  test('altered PCA basis is rejected by its pinned rounded fingerprint',async()=>{
    const alternate = repackage(h=>{h.projection.components[0][0]+=.01;});
    await assert.rejects(parseOriginalSubset(alternate,manifest.vectorsSha256,hash(packageBytes),crossPlatformPins),/PCA basis does not match/);
  });
  test('manipulated projected positions are rejected before model activation',async()=>{
    const alternate = repackage(h=>{h.projection.coordinates[0][0]+=.001;});
    const parsed = await parseOriginalSubset(alternate,manifest.vectorsSha256,hash(packageBytes),crossPlatformPins);
    assert.equal(parsed.projectionNeedsValidation,true);
    assert.throws(()=>verifyProjectionCoordinates(parsed.vectors,300,parsed.projection),/coordinates do not match/);
  });
  test('changing any original float32 byte fails its immutable matrix checksum',async()=>{
    const alternate = repackage(()=>{});const byteView=new Uint8Array(alternate);byteView[alternate.byteLength-1]^=1;
    await assert.rejects(parseOriginalSubset(alternate,manifest.vectorsSha256,hash(packageBytes),crossPlatformPins),/original-vector integrity check failed/);
  });

}
