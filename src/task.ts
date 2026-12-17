import { Matrix, Vector, zeros, zerosVector } from "./matrix";
import { MHAParams, MultiHeadAttention } from "./mha";
import { rowEntropies } from "./attention";
import { Rng } from "./rng";

/**
 * The two-relation retrieval task: a measurable case where one attention
 * distribution is not enough.
 *
 * Each sequence (dModel = 16, length 7) is:
 *   position 0      a QUERY token (flag dim 0)
 *   other positions a shuffled mix of:
 *     - 1-3 "A" tokens (flag dim 1), each carrying a random 6-vector in dims 4..9
 *     - 1-3 "B" tokens (flag dim 2), each carrying a random 6-vector in dims 4..9
 *     - distractor tokens (flag dim 3) carrying noise in dims 4..9
 * The target at the query position is [0 0 0 0 | mean(A values) | mean(B values)].
 *
 * Why a single head cannot solve this, even with tricks: its output is
 * Wo * (sum_i alpha_i V x_i) + bo. Because A and B values live in the SAME
 * input dimensions, the value mixture the head can form is one 6-vector
 * p * meanA + q * meanB (plus distractor noise), and a fixed linear map
 * of a 6-vector cannot recover the independent 12-vector (meanA, meanB).
 * (An earlier draft put A and B values in disjoint dimensions; a single
 * head then cheats via an "attention sink" on the query token, keeping
 * alpha_A and alpha_B each roughly constant and rescaling the output.
 * Sharing the value dimensions closes that loophole.)
 *
 * Two heads have no such bottleneck: head 1 can attend (near-)uniformly
 * to the A tokens, head 2 to the B tokens, and Wo routes each head's
 * 8-dim output to its half of the target.
 *
 * Both models have dModel = 16 and therefore exactly the same parameter
 * count; they even start from identical initial matrices. Only the head
 * factorisation differs.
 */
export const TASK_D_MODEL = 16;
export const TASK_SEQ_LEN = 7;
const VALUE_DIMS = [4, 10] as const; // shared value dims [4, 10) for A and B
const TARGET_A = [4, 10] as const;
const TARGET_B = [10, 16] as const;

export interface TaskExample {
  X: Matrix;
  target: Vector;
  positionsA: number[];
  positionsB: number[];
}

export function makeExample(rng: Rng, countA: number, countB: number): TaskExample {
  const d = TASK_D_MODEL;
  const query = zerosVector(d);
  query[0] = 1;

  const others: { row: Vector; kind: "A" | "B" | "D" }[] = [];
  const valuesA: Vector[] = [];
  const valuesB: Vector[] = [];
  const makeToken = (flagDim: number, kind: "A" | "B" | "D"): Vector => {
    const row = zerosVector(d);
    row[flagDim] = 1;
    const value = Array.from({ length: 6 }, () => rng.gaussian());
    value.forEach((v, i) => (row[VALUE_DIMS[0] + i] = v));
    if (kind === "A") valuesA.push(value);
    if (kind === "B") valuesB.push(value);
    others.push({ row, kind });
    return row;
  };
  for (let i = 0; i < countA; i++) makeToken(1, "A");
  for (let i = 0; i < countB; i++) makeToken(2, "B");
  while (others.length < TASK_SEQ_LEN - 1) makeToken(3, "D");
  rng.shuffle(others);

  const mean = (values: Vector[]): Vector =>
    Array.from({ length: 6 }, (_, j) =>
      values.reduce((sum, v) => sum + (v[j] as number), 0) / values.length,
    );
  const target = zerosVector(d);
  mean(valuesA).forEach((v, i) => (target[TARGET_A[0] + i] = v));
  mean(valuesB).forEach((v, i) => (target[TARGET_B[0] + i] = v));

  const positionsOf = (kind: "A" | "B"): number[] =>
    others.flatMap((o, i) => (o.kind === kind ? [i + 1] : []));
  return {
    X: [query, ...others.map((o) => o.row)],
    target,
    positionsA: positionsOf("A"),
    positionsB: positionsOf("B"),
  };
}

/** Balanced dataset: (countA, countB) combinations cycle evenly. */
export function makeDataset(seed: number, size: number): TaskExample[] {
  const rng = new Rng(seed);
  const combos: [number, number][] = [
    [2, 2],
    [1, 3],
    [3, 1],
    [2, 1],
    [1, 2],
    [3, 3],
    [1, 1],
    [3, 2],
  ];
  return Array.from({ length: size }, (_, i) => {
    const [countA, countB] = combos[i % combos.length] as [number, number];
    return makeExample(rng, countA, countB);
  });
}

/** MSE at the query position, averaged over examples and dimensions. */
export function evaluate(model: MultiHeadAttention, data: TaskExample[]): number {
  let sum = 0;
  for (const example of data) {
    const out = (model.forward(example.X).output[0] as Vector);
    for (let j = 0; j < TASK_D_MODEL; j++) {
      const diff = (out[j] as number) - (example.target[j] as number);
      sum += diff * diff;
    }
  }
  return sum / (data.length * TASK_D_MODEL);
}

/** MSE of the all-zero predictor: the floor any untrained model must beat. */
export function zeroBaseline(data: TaskExample[]): number {
  let sum = 0;
  for (const example of data) {
    for (const v of example.target) sum += v * v;
  }
  return sum / (data.length * TASK_D_MODEL);
}

type ParamTree = MHAParams;

function zeroTree(d: number): ParamTree {
  const m = (): Matrix => zeros(d, d);
  const v = (): Vector => zerosVector(d);
  return { Wq: m(), Wk: m(), Wv: m(), Wo: m(), bq: v(), bk: v(), bv: v(), bo: v() };
}

const MATRIX_KEYS = ["Wq", "Wk", "Wv", "Wo"] as const;
const VECTOR_KEYS = ["bq", "bk", "bv", "bo"] as const;

function addInto(acc: ParamTree, grads: ParamTree, scaleFactor: number): void {
  for (const key of MATRIX_KEYS) {
    const a = acc[key];
    const g = grads[key];
    for (let i = 0; i < a.length; i++) {
      for (let j = 0; j < (a[i] as Vector).length; j++) {
        (a[i] as Vector)[j] =
          ((a[i] as Vector)[j] as number) + scaleFactor * ((g[i] as Vector)[j] as number);
      }
    }
  }
  for (const key of VECTOR_KEYS) {
    for (let i = 0; i < acc[key].length; i++) {
      acc[key][i] = (acc[key][i] as number) + scaleFactor * (grads[key][i] as number);
    }
  }
}

/** Full-batch Adam on the hand-written gradients. Deterministic. */
export function train(
  model: MultiHeadAttention,
  data: TaskExample[],
  epochs: number,
  learningRate = 0.02,
): number[] {
  const d = model.dModel;
  const m = zeroTree(d);
  const v = zeroTree(d);
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const history: number[] = [];

  for (let epoch = 1; epoch <= epochs; epoch++) {
    const grads = zeroTree(d);
    for (const example of data) {
      const cache = model.forward(example.X);
      const dOutput = zeros(TASK_SEQ_LEN, d);
      const outRow = cache.output[0] as Vector;
      const dRow = dOutput[0] as Vector;
      for (let j = 0; j < d; j++) {
        dRow[j] = (2 * ((outRow[j] as number) - (example.target[j] as number))) / d;
      }
      addInto(grads, model.backward(example.X, cache, dOutput).grads, 1 / data.length);
    }

    const step = (param: number, grad: number, mi: number, vi: number): [number, number, number] => {
      const mNext = beta1 * mi + (1 - beta1) * grad;
      const vNext = beta2 * vi + (1 - beta2) * grad * grad;
      const mHat = mNext / (1 - Math.pow(beta1, epoch));
      const vHat = vNext / (1 - Math.pow(beta2, epoch));
      return [param - (learningRate * mHat) / (Math.sqrt(vHat) + eps), mNext, vNext];
    };
    for (const key of MATRIX_KEYS) {
      const p = model.params[key];
      for (let i = 0; i < d; i++) {
        for (let j = 0; j < d; j++) {
          const [np, nm, nv] = step(
            (p[i] as Vector)[j] as number,
            (grads[key][i] as Vector)[j] as number,
            (m[key][i] as Vector)[j] as number,
            (v[key][i] as Vector)[j] as number,
          );
          (p[i] as Vector)[j] = np;
          (m[key][i] as Vector)[j] = nm;
          (v[key][i] as Vector)[j] = nv;
        }
      }
    }
    for (const key of VECTOR_KEYS) {
      for (let i = 0; i < d; i++) {
        const [np, nm, nv] = step(
          model.params[key][i] as number,
          grads[key][i] as number,
          m[key][i] as number,
          v[key][i] as number,
        );
        model.params[key][i] = np;
        m[key][i] = nm;
        v[key][i] = nv;
      }
    }
    if (epoch === 1 || epoch % 100 === 0 || epoch === epochs) {
      history.push(evaluate(model, data));
    }
  }
  return history;
}

export interface HeadStats {
  /** Mean query-row attention mass summed over all A tokens. */
  massOnA: number;
  massOnB: number;
  /** Mean query-row attention entropy in nats (max = ln 7 ~ 1.946). */
  entropy: number;
}

export function headStats(model: MultiHeadAttention, data: TaskExample[]): HeadStats[] {
  const stats: HeadStats[] = Array.from({ length: model.numHeads }, () => ({
    massOnA: 0,
    massOnB: 0,
    entropy: 0,
  }));
  for (const example of data) {
    const { headWeights } = model.forward(example.X);
    headWeights.forEach((weights, h) => {
      const row = weights[0] as Vector;
      const s = stats[h] as HeadStats;
      for (const pos of example.positionsA) s.massOnA += row[pos] as number;
      for (const pos of example.positionsB) s.massOnB += row[pos] as number;
      s.entropy += rowEntropies(weights)[0] as number;
    });
  }
  for (const s of stats) {
    s.massOnA /= data.length;
    s.massOnB /= data.length;
    s.entropy /= data.length;
  }
  return stats;
}

export interface ComparisonResult {
  epochs: number;
  trainSize: number;
  testSize: number;
  parameterCount: number;
  zeroBaselineTest: number;
  singleHead: { trainMse: number; testMse: number; heads: HeadStats[] };
  multiHead: { numHeads: number; trainMse: number; testMse: number; heads: HeadStats[] };
  /** singleHead.testMse / multiHead.testMse */
  mseRatio: number;
}

/**
 * Train a 1-head and a multi-head model from IDENTICAL initial matrices
 * on the same data and compare held-out MSE.
 */
export function compareHeads(
  options: { epochs?: number; multiHeads?: number; seed?: number } = {},
): ComparisonResult {
  const epochs = options.epochs ?? 150;
  const multiHeads = options.multiHeads ?? 2;
  const seed = options.seed ?? 42;
  const trainData = makeDataset(1001, 128);
  const testData = makeDataset(2002, 256);

  const single = new MultiHeadAttention(TASK_D_MODEL, 1, seed);
  const multi = new MultiHeadAttention(TASK_D_MODEL, multiHeads, seed);
  // Same seed => identical Wq/Wk/Wv/Wo and biases; only the split differs.

  train(single, trainData, epochs);
  train(multi, trainData, epochs);

  const singleTest = evaluate(single, testData);
  const multiTest = evaluate(multi, testData);
  return {
    epochs,
    trainSize: trainData.length,
    testSize: testData.length,
    parameterCount: single.parameterCount(),
    zeroBaselineTest: zeroBaseline(testData),
    singleHead: {
      trainMse: evaluate(single, trainData),
      testMse: singleTest,
      heads: headStats(single, testData),
    },
    multiHead: {
      numHeads: multiHeads,
      trainMse: evaluate(multi, trainData),
      testMse: multiTest,
      heads: headStats(multi, testData),
    },
    mseRatio: singleTest / multiTest,
  };
}
