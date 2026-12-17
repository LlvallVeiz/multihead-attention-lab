import { test } from "node:test";
import assert from "node:assert/strict";
import {
  MultiHeadAttention,
  Rng,
  causalMask,
  concatHeads,
  gradcheck,
  keyPaddingMask,
  maxAbsDiff,
  splitHeads,
} from "../dist/index.js";

function randomInput(rng, n, d) {
  return Array.from({ length: n }, () => Array.from({ length: d }, () => rng.gaussian()));
}

test("forward shapes: output, per-head weights, concat", () => {
  const model = new MultiHeadAttention(16, 4, 5);
  const X = randomInput(new Rng(5), 7, 16);
  const { output, headWeights, headOutputs, concat } = model.forward(X);
  assert.equal(output.length, 7);
  assert.equal(output[0].length, 16);
  assert.equal(headWeights.length, 4);
  assert.deepEqual([headWeights[0].length, headWeights[0][0].length], [7, 7]);
  assert.deepEqual([headOutputs[0].length, headOutputs[0][0].length], [7, 4]);
  assert.deepEqual([concat.length, concat[0].length], [7, 16]);
  for (const weights of headWeights) {
    for (const row of weights) {
      assert.ok(Math.abs(row.reduce((s, v) => s + v, 0) - 1) < 1e-12);
    }
  }
});

test("splitHeads and concatHeads are exact inverses", () => {
  const X = randomInput(new Rng(9), 5, 12);
  const heads = splitHeads(X, 3);
  assert.equal(heads.length, 3);
  assert.equal(heads[0][0].length, 4);
  assert.equal(maxAbsDiff(concatHeads(heads), X), 0);
  assert.throws(() => splitHeads(X, 5));
});

test("parameter count does not depend on the head count", () => {
  for (const heads of [1, 2, 4, 8, 16]) {
    assert.equal(new MultiHeadAttention(16, heads, 1).parameterCount(), 4 * (256 + 16));
  }
  assert.throws(() => new MultiHeadAttention(16, 3, 1));
  assert.throws(() => new MultiHeadAttention(16, 0, 1));
});

test("same seed gives identical initial matrices for any head count", () => {
  const one = new MultiHeadAttention(16, 1, 42);
  const four = new MultiHeadAttention(16, 4, 42);
  assert.deepEqual(one.params, four.params);
  const again = new MultiHeadAttention(16, 4, 42);
  const X = randomInput(new Rng(2), 4, 16);
  assert.equal(maxAbsDiff(four.forward(X).output, again.forward(X).output), 0);
});

test("causal mask zeroes every future weight in every head", () => {
  const model = new MultiHeadAttention(8, 2, 7);
  const X = randomInput(new Rng(7), 6, 8);
  const { headWeights } = model.forward(X, causalMask(6));
  for (const weights of headWeights) {
    for (let i = 0; i < 6; i++) {
      for (let j = i + 1; j < 6; j++) assert.equal(weights[i][j], 0);
    }
  }
});

test("padding mask zeroes the padding key column in every head", () => {
  const model = new MultiHeadAttention(8, 2, 7);
  const X = randomInput(new Rng(7), 5, 8);
  const { headWeights } = model.forward(X, keyPaddingMask([true, true, true, false, false]));
  for (const weights of headWeights) {
    for (const row of weights) {
      assert.equal(row[3], 0);
      assert.equal(row[4], 0);
    }
  }
});

test("without positional encoding, attention is permutation-equivariant", () => {
  const rng = new Rng(11);
  const model = new MultiHeadAttention(12, 3, 11);
  const X = randomInput(rng, 6, 12);
  const perm = rng.permutation(6);
  const base = model.forward(X).output;
  const permuted = model.forward(perm.map((i) => X[i])).output;
  const expected = perm.map((i) => base[i]);
  assert.ok(maxAbsDiff(expected, permuted) < 1e-12);
});

test("a fully masked row outputs exactly the output bias", () => {
  const model = new MultiHeadAttention(8, 2, 4);
  model.params.bo = [1, 2, 3, 4, 5, 6, 7, 8];
  const X = randomInput(new Rng(4), 3, 8);
  const mask = [
    [true, true, true],
    [false, false, false],
    [true, false, true],
  ];
  const { output } = model.forward(X, mask);
  assert.deepEqual(output[1], [1, 2, 3, 4, 5, 6, 7, 8]);
});

test("backward pass passes numerical gradient checking (plain)", () => {
  const rng = new Rng(3);
  const model = new MultiHeadAttention(8, 2, 3);
  const X = randomInput(rng, 4, 8);
  const target = randomInput(rng, 4, 8);
  const result = gradcheck(model, X, target);
  assert.equal(result.checkedParameters, 4 * (64 + 8));
  assert.ok(result.maxAbsError < 1e-8, `maxAbsError ${result.maxAbsError}`);
  assert.ok(result.maxRelError < 1e-5, `maxRelError ${result.maxRelError}`);
});

test("backward pass passes numerical gradient checking (causal mask, 4 heads)", () => {
  const rng = new Rng(6);
  const model = new MultiHeadAttention(8, 4, 6);
  const X = randomInput(rng, 5, 8);
  const target = randomInput(rng, 5, 8);
  const result = gradcheck(model, X, target, causalMask(5));
  assert.ok(result.maxAbsError < 1e-8, `maxAbsError ${result.maxAbsError}`);
  assert.ok(result.maxRelError < 1e-5, `maxRelError ${result.maxRelError}`);
});

test("wrong input width throws", () => {
  const model = new MultiHeadAttention(8, 2, 1);
  assert.throws(() => model.forward([[1, 2, 3]]));
  assert.throws(() => model.forward([]));
});
