import test from "node:test";
import assert from "node:assert/strict";
import {
  tokenize,
  windowIndices,
  effectiveRadius,
  examples,
} from "../src/context.js";
test("Unicode tokens, punctuation and empty input", () => {
  assert.deepEqual(tokenize("Cat, dog!"), ["Cat", "dog"]);
  assert.deepEqual(tokenize(""), []);
  assert.deepEqual(tokenize("don't café"), ["don't", "café"]);
});
test("Truncated windows exclude center and never cross corpus boundary", () => {
  assert.deepEqual(windowIndices(4, 0, 2), [1, 2]);
  assert.deepEqual(windowIndices(4, 3, 2), [1, 2]);
  assert.deepEqual(windowIndices(4, 1, 1), [0, 2]);
  assert.deepEqual(windowIndices(0, 0, 2), []);
});
test("Exact CBOW and skip-gram examples including singleton", () => {
  const t = ["a", "b", "c"];
  assert.equal(examples(t, 1).length, 4);
  assert.deepEqual(examples(t, 1, "cbow"), [
    { input: ["b"], target: "a" },
    { input: ["a", "c"], target: "b" },
    { input: ["b"], target: "c" },
  ]);
  assert.deepEqual(examples(["a"], 2), []);
});
test("Dynamic radii are bounded and seeded reproducibly", () => {
  const a = Array.from({ length: 100 }, (_, i) => effectiveRadius(4, i, 42));
  assert(a.every((r) => r >= 1 && r <= 4));
  assert.deepEqual(
    a,
    Array.from({ length: 100 }, (_, i) => effectiveRadius(4, i, 42)),
  );
  assert.notDeepEqual(
    a,
    Array.from({ length: 100 }, (_, i) => effectiveRadius(4, i, 43)),
  );
});
