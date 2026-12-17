// Scripted examples. Run with: npm run examples
// Output is captured verbatim in examples/demo-output.txt.
import {
  MultiHeadAttention,
  Rng,
  causalMask,
  compareHeads,
  formatMatrix,
  gradcheck,
  maxAbsDiff,
} from "../dist/index.js";

console.log("== 1. One head vs two heads on the two-relation retrieval task ==");
const result = compareHeads();
console.log(
  `dModel=16, parameters per model=${result.parameterCount} (same for any head count), ` +
    `train=${result.trainSize}, test=${result.testSize}, epochs=${result.epochs}`,
);
console.log(`zero-predictor test MSE : ${result.zeroBaselineTest.toFixed(4)}`);
console.log(
  `1 head  : train MSE ${result.singleHead.trainMse.toFixed(4)}  test MSE ${result.singleHead.testMse.toFixed(4)}`,
);
console.log(
  `2 heads : train MSE ${result.multiHead.trainMse.toExponential(2)}  test MSE ${result.multiHead.testMse.toExponential(2)}`,
);
console.log(`test MSE ratio: ${result.mseRatio.toFixed(0)}x in favour of two heads`);
result.multiHead.heads.forEach((head, h) => {
  console.log(
    `  2-head head ${h}: mass on A=${head.massOnA.toFixed(3)} mass on B=${head.massOnB.toFixed(3)} ` +
      `entropy=${head.entropy.toFixed(3)} nats`,
  );
});
console.log(
  `  1-head head 0: mass on A=${result.singleHead.heads[0].massOnA.toFixed(3)} ` +
    `mass on B=${result.singleHead.heads[0].massOnB.toFixed(3)} ` +
    `entropy=${result.singleHead.heads[0].entropy.toFixed(3)} nats`,
);

console.log("");
console.log("== 2. Causal mask: head weights are exactly 0 on future positions ==");
const rng = new Rng(7);
const model = new MultiHeadAttention(8, 2, 7);
const X = Array.from({ length: 5 }, () => Array.from({ length: 8 }, () => rng.gaussian()));
const { headWeights } = model.forward(X, causalMask(5));
console.log("head 0 weights:");
console.log(formatMatrix(headWeights[0]));
console.log("head 1 weights:");
console.log(formatMatrix(headWeights[1]));

console.log("");
console.log("== 3. Permutation equivariance without positional encoding ==");
const rng2 = new Rng(11);
const model2 = new MultiHeadAttention(12, 3, 11);
const X2 = Array.from({ length: 6 }, () => Array.from({ length: 12 }, () => rng2.gaussian()));
const perm = rng2.permutation(6);
const base = model2.forward(X2).output;
const permuted = model2.forward(perm.map((i) => X2[i])).output;
console.log(
  `max |permute(f(X)) - f(permute(X))| = ${maxAbsDiff(perm.map((i) => base[i]), permuted).toExponential(2)}`,
);

console.log("");
console.log("== 4. Numerical gradient check of the hand-written backward pass ==");
const rng3 = new Rng(3);
const model3 = new MultiHeadAttention(8, 2, 3);
const X3 = Array.from({ length: 4 }, () => Array.from({ length: 8 }, () => rng3.gaussian()));
const target3 = Array.from({ length: 4 }, () => Array.from({ length: 8 }, () => rng3.gaussian()));
const check = gradcheck(model3, X3, target3);
console.log(
  `${check.checkedParameters} parameters: max abs error ${check.maxAbsError.toExponential(2)}, ` +
    `max rel error ${check.maxRelError.toExponential(2)}`,
);
