#!/usr/bin/env node
import { Matrix, Vector, formatMatrix, maxAbsDiff } from "./matrix";
import { causalMask, combineMasks, formatMask, keyPaddingMask } from "./masks";
import { MultiHeadAttention, gradcheck } from "./mha";
import { compareHeads, ComparisonResult } from "./task";
import { Rng } from "./rng";

function randomInput(rng: Rng, n: number, d: number): Matrix {
  return Array.from({ length: n }, () => Array.from({ length: d }, () => rng.gaussian()));
}

function formatMse(value: number): string {
  return value < 0.001 ? value.toExponential(2) : value.toFixed(4);
}

export function printComparison(result: ComparisonResult): void {
  console.log("Two-relation retrieval task (dModel=16, seqLen=7)");
  console.log(
    `  train=${result.trainSize} test=${result.testSize} epochs=${result.epochs} ` +
      `parameters per model=${result.parameterCount} (identical for any head count)`,
  );
  console.log(`  zero-predictor test MSE : ${formatMse(result.zeroBaselineTest)}`);
  console.log(
    `  1 head  : train MSE ${formatMse(result.singleHead.trainMse)}  ` +
      `test MSE ${formatMse(result.singleHead.testMse)}`,
  );
  console.log(
    `  ${result.multiHead.numHeads} heads : train MSE ${formatMse(result.multiHead.trainMse)}  ` +
      `test MSE ${formatMse(result.multiHead.testMse)}`,
  );
  console.log(`  test MSE ratio (1 head / ${result.multiHead.numHeads} heads): ${result.mseRatio.toFixed(1)}x`);
  const describe = (label: string, heads: ComparisonResult["singleHead"]["heads"]): void => {
    heads.forEach((head, h) => {
      console.log(
        `  ${label} head ${h}: query-row mass on A=${head.massOnA.toFixed(3)} ` +
          `on B=${head.massOnB.toFixed(3)} entropy=${head.entropy.toFixed(3)} nats`,
      );
    });
  };
  describe("1-head ", result.singleHead.heads);
  describe(`${result.multiHead.numHeads}-head `, result.multiHead.heads);
}

function demoMasks(): void {
  const rng = new Rng(7);
  const model = new MultiHeadAttention(8, 2, 7);
  const X = randomInput(rng, 5, 8);
  const mask = combineMasks(causalMask(5), keyPaddingMask([true, true, true, true, false]));
  console.log("Causal + key-padding mask (last key is padding), '.'=allowed 'X'=blocked:");
  console.log(formatMask(mask));
  const { headWeights } = model.forward(X, mask);
  console.log("Head 0 attention weights (blocked entries are exactly 0):");
  console.log(formatMatrix(headWeights[0] as Matrix));
  console.log("Head 1 attention weights:");
  console.log(formatMatrix(headWeights[1] as Matrix));
}

function demoEquivariance(): void {
  const rng = new Rng(11);
  const model = new MultiHeadAttention(12, 3, 11);
  const X = randomInput(rng, 6, 12);
  const perm = rng.permutation(6);
  const permutedX = perm.map((i) => X[i] as Vector);
  const base = model.forward(X).output;
  const permuted = model.forward(permutedX).output;
  const expected = perm.map((i) => base[i] as Vector);
  console.log(
    `Permutation equivariance (no positional encoding): max |permute(f(X)) - f(permute(X))| = ` +
      `${maxAbsDiff(expected, permuted).toExponential(2)}`,
  );
}

function demoGradcheck(): void {
  const rng = new Rng(3);
  const model = new MultiHeadAttention(8, 2, 3);
  const X = randomInput(rng, 4, 8);
  const target = randomInput(rng, 4, 8);
  const plain = gradcheck(model, X, target);
  const masked = gradcheck(model, X, target, causalMask(4));
  console.log(
    `Gradcheck (${plain.checkedParameters} parameters, central differences): ` +
      `max abs error ${plain.maxAbsError.toExponential(2)}, max rel error ${plain.maxRelError.toExponential(2)}`,
  );
  console.log(
    `Gradcheck with causal mask: max abs error ${masked.maxAbsError.toExponential(2)}, ` +
      `max rel error ${masked.maxRelError.toExponential(2)}`,
  );
}

function main(argv: string[]): void {
  const command = argv[2] ?? "demo";
  switch (command) {
    case "demo":
      printComparison(compareHeads());
      console.log("");
      demoMasks();
      console.log("");
      demoEquivariance();
      demoGradcheck();
      break;
    case "compare":
      printComparison(compareHeads());
      break;
    case "masks":
      demoMasks();
      break;
    case "gradcheck":
      demoGradcheck();
      break;
    default:
      console.error(`unknown command: ${command} (expected demo|compare|masks|gradcheck)`);
      process.exitCode = 1;
  }
}

if (require.main === module) {
  main(process.argv);
}
