/* Exact, read-only operations over original float32 embeddings. No normalized
 * copy of the model is stored: normalization is applied in the dot product. */
export function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}
export function norm(a) {
  return Math.sqrt(dot(a, a));
}
export function cosine(a, b) {
  const n = norm(a) * norm(b);
  return n ? Math.max(-1, Math.min(1, dot(a, b) / n)) : null;
}
export function euclidean(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return Math.sqrt(s);
}
export function projectPoint(v, projection) {
  return projection.components.map((c) => {
    let s = 0;
    for (let j = 0; j < v.length; j++) s += (v[j] - projection.mean[j]) * c[j];
    return s;
  });
}
export function projectVector(v, projection) {
  return projection.components.map((c) => dot(v, c));
}
export function analogyVector(a, b, c, normalized = true) {
  const norms = normalized ? [norm(a), norm(b), norm(c)] : [1, 1, 1];
  if (norms.some((n) => n === 0))
    throw new Error("A zero-norm input cannot be normalized.");
  return Float64Array.from(
    a,
    (v, j) => v / norms[0] - b[j] / norms[1] + c[j] / norms[2],
  );
}
/** Alternate-platform PCA files are accepted only after every supplied point
 * agrees with its original vector and the pinned basis. This runs in a worker. */
export function verifyProjectionCoordinates(
  vectors,
  dimensions,
  projection,
  tolerance = 1e-5,
) {
  const [a, b, c] = projection.components;
  const mean = projection.mean;
  let maximumError = 0;
  for (let row = 0; row < vectors.length / dimensions; row++) {
    let x = 0,
      y = 0,
      z = 0;
    const offset = row * dimensions;
    for (let j = 0; j < dimensions; j++) {
      const value = vectors[offset + j] - mean[j];
      x += value * a[j];
      y += value * b[j];
      z += value * c[j];
    }
    const supplied = projection.coordinates[row];
    const error = Math.max(
      Math.abs(x - supplied[0]),
      Math.abs(y - supplied[1]),
      Math.abs(z - supplied[2]),
    );
    if (!Number.isFinite(error) || error > tolerance)
      throw new Error(
        "The PCA coordinates do not match the original vectors (tolerance 0.00001). Follow the model preparation guide to create google-news.w2v again.",
      );
    maximumError = Math.max(maximumError, error);
  }
  return maximumError;
}

export class EmbeddingModel {
  constructor(vocabulary, vectors, dimensions = 300, projection = null) {
    if (
      !(vectors instanceof Float32Array) ||
      vectors.length !== vocabulary.length * dimensions
    )
      throw new Error("The embedding matrix has an invalid shape.");
    if (
      new Set(vocabulary).size !== vocabulary.length ||
      vocabulary.some((w) => typeof w !== "string" || !w)
    )
      throw new Error("Vocabulary entries must be unique, nonempty strings.");
    this.vocabulary = vocabulary;
    this.vectors = vectors;
    this.dimensions = dimensions;
    this.projection = projection;
    this.index = new Map(vocabulary.map((w, i) => [w, i]));
    this.norms = new Float64Array(vocabulary.length);
    for (let i = 0; i < vocabulary.length; i++) {
      let s = 0;
      for (let j = 0; j < dimensions; j++) {
        const x = vectors[i * dimensions + j];
        if (!Number.isFinite(x))
          throw new Error("The model contains a non-finite coordinate.");
        s += x * x;
      }
      this.norms[i] = Math.sqrt(s);
    }
  }
  id(word) {
    const i = this.index.get(word);
    if (i === undefined)
      throw new Error(
        `“${word}” is outside this case-sensitive 50,000-entry vocabulary. Try the autocomplete suggestions.`,
      );
    return i;
  }
  vector(word) {
    const i = typeof word === "number" ? word : this.id(word);
    return this.vectors.subarray(
      i * this.dimensions,
      (i + 1) * this.dimensions,
    );
  }
  nearest(query, k = 10, exclude = [], least = false) {
    k = Math.max(1, Math.min(100, Math.round(k)));
    const qn = norm(query);
    if (!qn)
      throw new Error(
        "The query has zero norm, so its cosine similarity is undefined.",
      );
    const exclusions = new Set(
      exclude.map((w) => (typeof w === "number" ? w : this.index.get(w))),
    );
    const best = [];
    const sign = least ? -1 : 1;
    for (let i = 0; i < this.vocabulary.length; i++) {
      if (exclusions.has(i) || !this.norms[i]) continue;
      let s = 0;
      const off = i * this.dimensions;
      for (let j = 0; j < this.dimensions; j++)
        s += query[j] * this.vectors[off + j];
      const score = Math.max(-1, Math.min(1, s / (qn * this.norms[i])));
      if (best.length === k && score * sign <= best[k - 1].cosine * sign)
        continue;
      let p = best.length;
      while (p && score * sign > best[p - 1].cosine * sign) p--;
      best.splice(p, 0, {
        index: i,
        word: this.vocabulary[i],
        cosine: score,
        norm: this.norms[i],
      });
      if (best.length > k) best.pop();
    }
    return best.map((r) => ({
      ...r,
      distance: euclidean(query, this.vector(r.index)),
      point: this.projection ? this.projection.coordinates[r.index] : null,
    }));
  }
  neighbors(word, k, least) {
    return this.nearest(this.vector(word), k, [word], least);
  }
  similarity(a, b) {
    const av = this.vector(a),
      bv = this.vector(b),
      cos = cosine(av, bv);
    return {
      a,
      b,
      cosine: cos,
      dot: dot(av, bv),
      distance: euclidean(av, bv),
      norms: [norm(av), norm(bv)],
      angle: cos === null ? null : (Math.acos(cos) * 180) / Math.PI,
    };
  }
  analogy(a, b, c, normalized = true, k = 10) {
    const inputs = [this.vector(a), this.vector(b), this.vector(c)];
    const query = analogyVector(...inputs, normalized);
    const ns = normalized ? inputs.map(norm) : [1, 1, 1];
    const first = Float64Array.from(inputs[0], (x) => x / ns[0]);
    const subtract = Float64Array.from(inputs[1], (x) => -x / ns[1]);
    const add = Float64Array.from(inputs[2], (x) => x / ns[2]);
    const second = Float64Array.from(first, (x, i) => x + subtract[i]);
    const points = this.projection
      ? [first, second, query].map((v) => projectPoint(v, this.projection))
      : [];
    const arrows = this.projection
      ? [first, subtract, add].map((v) => projectVector(v, this.projection))
      : [];
    return {
      a,
      b,
      c,
      normalized,
      norm: norm(query),
      candidates: this.nearest(query, k, [a, b, c]),
      points,
      arrows,
      origin: this.projection
        ? projectPoint(new Float64Array(this.dimensions), this.projection)
        : null,
      inputPoints: this.projection
        ? inputs.map((v) => projectPoint(v, this.projection))
        : [],
      resultPoint: this.projection
        ? projectPoint(query, this.projection)
        : null,
    };
  }
  inspect(word) {
    const v = this.vector(word),
      values = Array.from(v),
      mean = values.reduce((s, x) => s + x, 0) / v.length;
    const minimum = Math.min(...values),
      maximum = Math.max(...values),
      histogram = new Array(20).fill(0);
    for (const x of values)
      histogram[
        Math.min(
          19,
          Math.floor(((x - minimum) / (maximum - minimum || 1)) * 20),
        )
      ]++;
    return { word, values, norm: norm(v), mean, minimum, maximum, histogram };
  }
  matrix(words) {
    const vs = words.map((w) => this.vector(w));
    return { words, values: vs.map((a) => vs.map((b) => cosine(a, b))) };
  }
  relationships(pairs) {
    const vectors = pairs.map(([a, b]) =>
      Float64Array.from(this.vector(b), (x, i) => x - this.vector(a)[i]),
    );
    return {
      pairs,
      matrix: vectors.map((a) => vectors.map((b) => cosine(a, b))),
      vectors: vectors.map((v) =>
        this.projection ? projectVector(v, this.projection) : [],
      ),
      points: pairs.map((p) =>
        p.map((w) =>
          this.projection ? this.projection.coordinates[this.id(w)] : [],
        ),
      ),
    };
  }
}

let model = null,
  cancelled = new Set();
const isWorker =
  typeof self !== "undefined" &&
  typeof document === "undefined" &&
  typeof self.postMessage === "function";
if (isWorker)
  self.onmessage = async ({ data: { id, type, payload = {} } }) => {
    const send = (result) => self.postMessage({ id, result });
    try {
      if (type === "cancel") {
        cancelled.add(payload.id);
        send({ cancelled: true });
        return;
      }
      if (type === "init") {
        if (payload.vocabulary.length !== 50000 || payload.dimensions !== 300)
          throw new Error(
            "Choose google-news.w2v from the model preparation guide. It contains the 50,000 Google News entries with 300 coordinates each that this explorer requires.",
          );
        const candidate = new EmbeddingModel(
          payload.vocabulary,
          new Float32Array(payload.vectors),
          payload.dimensions,
          payload.projection,
        );
        if (payload.verifyProjection)
          verifyProjectionCoordinates(
            candidate.vectors,
            candidate.dimensions,
            candidate.projection,
          );
        model = candidate;
        send({ count: model.vocabulary.length, dimensions: model.dimensions });
        return;
      }
      if (!model)
        throw new Error("Select Upload Word2Vec (.w2v) File in Explore and choose google-news.w2v first.");
      if (type === "neighbors")
        send(model.neighbors(payload.word, payload.k, payload.least));
      else if (type === "similarity")
        send(model.similarity(payload.a, payload.b));
      else if (type === "analogy")
        send(
          model.analogy(
            payload.a,
            payload.b,
            payload.c,
            payload.normalized,
            payload.k,
          ),
        );
      else if (type === "inspect") send(model.inspect(payload.word));
      else if (type === "matrix") send(model.matrix(payload.words));
      else if (type === "relationships")
        send(model.relationships(payload.pairs));
      else if (type === "benchmark") {
        const start = performance.now(),
          items = payload.questions;
        const categories = {};
        let eligible = 0,
          skipped = 0,
          top1 = 0,
          top5 = 0;
        const examples = [];
        for (let q = 0; q < items.length; q++) {
          if (cancelled.has(id)) break;
          const { words, category, kind } = items[q];
          const stat = (categories[category] ||= {
            kind,
            total: 0,
            eligible: 0,
            skipped: 0,
            top1: 0,
            top5: 0,
          });
          stat.total++;
          if (words.some((w) => !model.index.has(w))) {
            skipped++;
            stat.skipped++;
          } else {
            eligible++;
            stat.eligible++;
            const result = model.analogy(
              words[1],
              words[0],
              words[2],
              payload.normalized !== false,
              5,
            );
            const found = result.candidates.map((c) => c.word);
            const rank = found.indexOf(words[3]);
            if (rank === 0) {
              top1++;
              stat.top1++;
            }
            if (rank >= 0) {
              top5++;
              stat.top5++;
            }
            if (examples.length < 80)
              examples.push({
                words,
                category,
                predicted: found[0],
                candidates: result.candidates,
                rank: rank < 0 ? null : rank + 1,
              });
          }
          if (q % 5 === 0 || q === items.length - 1) {
            self.postMessage({
              id,
              progress: {
                processed: q + 1,
                total: items.length,
                eligible,
                skipped,
                top1,
                top5,
                categories,
                elapsed: performance.now() - start,
              },
            });
            await new Promise((r) => setTimeout(r, 0));
          }
        }
        send({
          total: items.length,
          processed: eligible + skipped,
          eligible,
          skipped,
          top1,
          top5,
          categories,
          examples,
          cancelled: cancelled.has(id),
          elapsed: performance.now() - start,
        });
        cancelled.delete(id);
      } else throw new Error(`Unknown embedding operation: ${type}`);
    } catch (error) {
      self.postMessage({ id, error: error.message || String(error) });
    }
  };
