import { test } from "node:test";
import assert from "node:assert/strict";
import {
  causalMask,
  combineMasks,
  keyPaddingMask,
  rowEntropies,
  scaledDotProductAttention,
  softmaxRows,
} from "../dist/index.js";

const close = (a, b, tol = 1e-12) => assert.ok(Math.abs(a - b) <= tol, `${a} != ${b}`);

test("softmax rows sum to 1 and match hand-computed values", () => {
  const w = softmaxRows([[1, 0, -1]]);
  const denom = Math.E + 1 + 1 / Math.E;
  close(w[0][0], Math.E / denom);
  close(w[0][1], 1 / denom);
  close(w[0][2], 1 / Math.E / denom);
  close(w[0].reduce((s, v) => s + v, 0), 1);
});

test("softmax is stable for huge scores", () => {
  const w = softmaxRows([[10000, 10001, 9999]]);
  assert.ok(w[0].every(Number.isFinite));
  close(w[0].reduce((s, v) => s + v, 0), 1);
  assert.ok(w[0][1] > w[0][0] && w[0][0] > w[0][2]);
});

test("masked positions get weight exactly 0", () => {
  const w = softmaxRows(
    [
      [5, 5, 5],
      [0, 10, 0],
    ],
    [
      [true, false, true],
      [true, false, true],
    ],
  );
  assert.equal(w[0][1], 0);
  assert.equal(w[1][1], 0);
  close(w[0][0], 0.5);
  close(w[1][0], 0.5);
});

test("a fully masked row is all zeros, not NaN", () => {
  const w = softmaxRows([[1, 2]], [[false, false]]);
  assert.deepEqual(w, [[0, 0]]);
});

test("scaled dot-product attention matches a hand computation", () => {
  // Q.K^T / sqrt(2): scores [1/sqrt2, 0]; weights softmax of that.
  const { output, weights, scores } = scaledDotProductAttention(
    [[1, 0]],
    [
      [1, 0],
      [0, 1],
    ],
    [
      [10, 0],
      [0, 20],
    ],
  );
  close(scores[0][0], 1 / Math.sqrt(2));
  close(scores[0][1], 0);
  const p = Math.exp(1 / Math.sqrt(2)) / (Math.exp(1 / Math.sqrt(2)) + 1);
  close(weights[0][0], p);
  close(output[0][0], 10 * p);
  close(output[0][1], 20 * (1 - p));
});

test("the 1/sqrt(d_k) scale really divides by sqrt(d_k)", () => {
  const d = 64;
  const Q = [new Array(d).fill(1)];
  const K = [new Array(d).fill(1)];
  const V = [[3]];
  const { scores } = scaledDotProductAttention(Q, K, V);
  close(scores[0][0], d / Math.sqrt(d)); // raw dot is 64, scaled is 8
});

test("causal mask blocks exactly the future", () => {
  assert.deepEqual(causalMask(3), [
    [true, false, false],
    [true, true, false],
    [true, true, true],
  ]);
});

test("key padding mask blocks padding keys for every query", () => {
  const mask = keyPaddingMask([true, true, false]);
  assert.deepEqual(mask, [
    [true, true, false],
    [true, true, false],
    [true, true, false],
  ]);
});

test("combined causal + padding mask is the element-wise AND", () => {
  const mask = combineMasks(causalMask(3), keyPaddingMask([true, false, true]));
  assert.deepEqual(mask, [
    [true, false, false],
    [true, false, false],
    [true, false, true],
  ]);
});

test("entropy of a uniform row is ln(n); of a one-hot row is 0", () => {
  const [uniform, oneHot] = rowEntropies([
    [0.25, 0.25, 0.25, 0.25],
    [1, 0, 0, 0],
  ]);
  close(uniform, Math.log(4));
  close(oneHot, 0);
});

test("shape mismatches throw instead of silently broadcasting", () => {
  assert.throws(() => scaledDotProductAttention([[1, 2]], [[1]], [[1]]));
  assert.throws(() =>
    scaledDotProductAttention(
      [[1]],
      [
        [1],
        [2],
      ],
      [[1]],
    ),
  );
  assert.throws(() => softmaxRows([[1, 2]], [[true]]));
});
