import { test } from "node:test";
import assert from "node:assert/strict";
import { compareHeads, makeDataset, zeroBaseline } from "../dist/index.js";

test("dataset is deterministic and targets are the true group means", () => {
  const a = makeDataset(1001, 16);
  const b = makeDataset(1001, 16);
  assert.deepEqual(a, b);
  for (const example of a) {
    assert.equal(example.X.length, 7);
    assert.equal(example.X[0][0], 1); // query flag
    assert.ok(example.positionsA.length >= 1 && example.positionsA.length <= 3);
    assert.ok(example.positionsB.length >= 1 && example.positionsB.length <= 3);
    // Recompute the means from the raw input rows, value dims 4..9.
    for (let j = 0; j < 6; j++) {
      const meanA =
        example.positionsA.reduce((s, pos) => s + example.X[pos][4 + j], 0) /
        example.positionsA.length;
      const meanB =
        example.positionsB.reduce((s, pos) => s + example.X[pos][4 + j], 0) /
        example.positionsB.length;
      assert.ok(Math.abs(example.target[4 + j] - meanA) < 1e-12);
      assert.ok(Math.abs(example.target[10 + j] - meanB) < 1e-12);
    }
    // Flag dims of the target are zero.
    assert.deepEqual(example.target.slice(0, 4), [0, 0, 0, 0]);
  }
});

test("zero-predictor baseline is substantial (task is not trivial)", () => {
  const baseline = zeroBaseline(makeDataset(2002, 256));
  assert.ok(baseline > 0.3 && baseline < 0.7, `baseline ${baseline}`);
});

test("two heads crush one head at identical parameter count", () => {
  const result = compareHeads({ epochs: 100 });
  assert.equal(result.parameterCount, 1088);
  // The single head plateaus near its structural floor...
  assert.ok(result.singleHead.testMse > 0.1, `single ${result.singleHead.testMse}`);
  // ...while two heads essentially solve the task.
  assert.ok(result.multiHead.testMse < 0.01, `multi ${result.multiHead.testMse}`);
  assert.ok(result.mseRatio > 20, `ratio ${result.mseRatio}`);
  // And the heads specialise: one relation each.
  const [head0, head1] = result.multiHead.heads;
  const specialised =
    (head0.massOnA > 0.9 && head0.massOnB < 0.05 && head1.massOnB > 0.9 && head1.massOnA < 0.05) ||
    (head0.massOnB > 0.9 && head0.massOnA < 0.05 && head1.massOnA > 0.9 && head1.massOnB < 0.05);
  assert.ok(specialised, JSON.stringify(result.multiHead.heads));
});
