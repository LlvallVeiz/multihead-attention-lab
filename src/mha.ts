import {
  Matrix,
  Vector,
  addBias,
  clone,
  columnSums,
  concatCols,
  matmul,
  shape,
  sliceCols,
  transpose,
  writeCols,
  zeros,
  zerosVector,
} from "./matrix";
import { Mask } from "./masks";
import { scaledDotProductAttention } from "./attention";
import { Rng } from "./rng";

export interface MHAParams {
  Wq: Matrix;
  Wk: Matrix;
  Wv: Matrix;
  Wo: Matrix;
  bq: Vector;
  bk: Vector;
  bv: Vector;
  bo: Vector;
}

export type MHAGrads = MHAParams;

export interface MHAForward {
  /** (n x dModel) final output after the output projection. */
  output: Matrix;
  /** Per-head (n x n) attention weights, in head order. */
  headWeights: Matrix[];
  /** Per-head (n x dHead) outputs before concatenation. */
  headOutputs: Matrix[];
  /** (n x dModel) concatenated head outputs, before Wo. */
  concat: Matrix;
  Q: Matrix;
  K: Matrix;
  V: Matrix;
}

/** Split an (n x dModel) matrix into `numHeads` column blocks of width dHead. */
export function splitHeads(m: Matrix, numHeads: number): Matrix[] {
  const [, cols] = shape(m);
  if (!Number.isInteger(numHeads) || numHeads <= 0 || cols % numHeads !== 0) {
    throw new Error(`cannot split ${cols} columns into ${numHeads} heads`);
  }
  const dHead = cols / numHeads;
  return Array.from({ length: numHeads }, (_, h) => sliceCols(m, h * dHead, (h + 1) * dHead));
}

/** Inverse of splitHeads: concatenate head blocks side by side. */
export function concatHeads(heads: Matrix[]): Matrix {
  return concatCols(heads);
}

function randomMatrix(rng: Rng, rows: number, cols: number, std: number): Matrix {
  return Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => rng.gaussian() * std),
  );
}

/**
 * Multi-head self-attention (Vaswani et al., 2017), from scratch:
 *
 *   Q = X Wq + bq,  K = X Wk + bk,  V = X Wv + bv
 *   head_h = Attention(Q_h, K_h, V_h)        (column block h of Q, K, V)
 *   Y = concat(head_1..head_h) Wo + bo
 *
 * Note what does NOT change with the head count: at fixed dModel the
 * parameter count 4 * (dModel^2 + dModel) is identical for 1 head or 16.
 * Heads re-factorise the same budget into parallel attention patterns,
 * each of width dHead = dModel / numHeads. The comparison in task.ts
 * exploits exactly that: same parameters, different factorisation.
 *
 * There is deliberately NO positional encoding here. Without one,
 * self-attention is permutation-equivariant: permuting the input rows
 * permutes the output rows identically (pinned by a test). Position
 * information has to be injected by the caller, as in the original paper.
 */
export class MultiHeadAttention {
  readonly dModel: number;
  readonly numHeads: number;
  readonly dHead: number;
  params: MHAParams;

  constructor(dModel: number, numHeads: number, seed = 1) {
    if (!Number.isInteger(dModel) || dModel <= 0) {
      throw new Error(`dModel must be a positive integer, got ${dModel}`);
    }
    if (!Number.isInteger(numHeads) || numHeads <= 0 || dModel % numHeads !== 0) {
      throw new Error(`dModel ${dModel} is not divisible by numHeads ${numHeads}`);
    }
    this.dModel = dModel;
    this.numHeads = numHeads;
    this.dHead = dModel / numHeads;
    const rng = new Rng(seed);
    const std = 1 / Math.sqrt(dModel);
    this.params = {
      Wq: randomMatrix(rng, dModel, dModel, std),
      Wk: randomMatrix(rng, dModel, dModel, std),
      Wv: randomMatrix(rng, dModel, dModel, std),
      Wo: randomMatrix(rng, dModel, dModel, std),
      bq: zerosVector(dModel),
      bk: zerosVector(dModel),
      bv: zerosVector(dModel),
      bo: zerosVector(dModel),
    };
  }

  static fromParams(dModel: number, numHeads: number, params: MHAParams): MultiHeadAttention {
    const model = new MultiHeadAttention(dModel, numHeads, 0);
    model.params = {
      Wq: clone(params.Wq),
      Wk: clone(params.Wk),
      Wv: clone(params.Wv),
      Wo: clone(params.Wo),
      bq: [...params.bq],
      bk: [...params.bk],
      bv: [...params.bv],
      bo: [...params.bo],
    };
    return model;
  }

  parameterCount(): number {
    return 4 * (this.dModel * this.dModel + this.dModel);
  }

  forward(X: Matrix, mask?: Mask): MHAForward {
    const [n, cols] = shape(X);
    if (cols !== this.dModel) {
      throw new Error(`expected input width ${this.dModel}, got ${cols}`);
    }
    if (n === 0) throw new Error("input must have at least one row");
    const { Wq, Wk, Wv, Wo, bq, bk, bv, bo } = this.params;
    const Q = addBias(matmul(X, Wq), bq);
    const K = addBias(matmul(X, Wk), bk);
    const V = addBias(matmul(X, Wv), bv);

    const qHeads = splitHeads(Q, this.numHeads);
    const kHeads = splitHeads(K, this.numHeads);
    const vHeads = splitHeads(V, this.numHeads);

    const headOutputs: Matrix[] = [];
    const headWeights: Matrix[] = [];
    for (let h = 0; h < this.numHeads; h++) {
      const result = scaledDotProductAttention(
        qHeads[h] as Matrix,
        kHeads[h] as Matrix,
        vHeads[h] as Matrix,
        mask,
      );
      headOutputs.push(result.output);
      headWeights.push(result.weights);
    }
    const concat = concatHeads(headOutputs);
    const output = addBias(matmul(concat, Wo), bo);
    return { output, headWeights, headOutputs, concat, Q, K, V };
  }

  /**
   * Hand-written backward pass. Given dL/dY (same shape as the output),
   * returns gradients for every parameter plus dL/dX.
   *
   * Per head, with A = softmax(S), S = Q_h K_h^T / sqrt(dHead),
   * H = A V_h:
   *   dA = dH V_h^T,  dV_h = A^T dH
   *   dS_ij = A_ij (dA_ij - sum_k A_ik dA_ik)     (softmax Jacobian)
   *   dQ_h = dS K_h / sqrt(dHead),  dK_h = dS^T Q_h / sqrt(dHead)
   * Fully masked rows have A = 0, hence dS = 0, as they should.
   * Verified against central finite differences in gradcheck().
   */
  backward(X: Matrix, cache: MHAForward, dOutput: Matrix): { grads: MHAGrads; dX: Matrix } {
    const [n] = shape(X);
    const d = this.dModel;
    const { Wq, Wk, Wv, Wo } = this.params;

    const dWo = matmul(transpose(cache.concat), dOutput);
    const dbo = columnSums(dOutput);
    const dConcat = matmul(dOutput, transpose(Wo));

    const dQ = zeros(n, d);
    const dK = zeros(n, d);
    const dV = zeros(n, d);
    const qHeads = splitHeads(cache.Q, this.numHeads);
    const kHeads = splitHeads(cache.K, this.numHeads);
    const vHeads = splitHeads(cache.V, this.numHeads);
    const invSqrt = 1 / Math.sqrt(this.dHead);

    for (let h = 0; h < this.numHeads; h++) {
      const A = cache.headWeights[h] as Matrix;
      const dH = sliceCols(dConcat, h * this.dHead, (h + 1) * this.dHead);
      const vH = vHeads[h] as Matrix;
      const dA = matmul(dH, transpose(vH));
      const dVh = matmul(transpose(A), dH);

      const dS = zeros(n, n);
      for (let i = 0; i < n; i++) {
        const aRow = A[i] as Vector;
        const dARow = dA[i] as Vector;
        let dot = 0;
        for (let j = 0; j < n; j++) dot += (aRow[j] as number) * (dARow[j] as number);
        const dSRow = dS[i] as Vector;
        for (let j = 0; j < n; j++) {
          dSRow[j] = (aRow[j] as number) * ((dARow[j] as number) - dot);
        }
      }
      const dQh = matmul(dS, kHeads[h] as Matrix).map((row) => row.map((v) => v * invSqrt));
      const dKh = matmul(transpose(dS), qHeads[h] as Matrix).map((row) =>
        row.map((v) => v * invSqrt),
      );
      writeCols(dQ, dQh, h * this.dHead);
      writeCols(dK, dKh, h * this.dHead);
      writeCols(dV, dVh, h * this.dHead);
    }

    const grads: MHAGrads = {
      Wq: matmul(transpose(X), dQ),
      Wk: matmul(transpose(X), dK),
      Wv: matmul(transpose(X), dV),
      Wo: dWo,
      bq: columnSums(dQ),
      bk: columnSums(dK),
      bv: columnSums(dV),
      bo: dbo,
    };
    const dX = [matmul(dQ, transpose(Wq)), matmul(dK, transpose(Wk)), matmul(dV, transpose(Wv))]
      .reduce((acc, term) => acc.map((row, i) => row.map((v, j) => v + ((term[i] as Vector)[j] as number))));
    return { grads, dX };
  }
}

/** Mean squared error over all entries of output vs target. */
export function mseLoss(output: Matrix, target: Matrix): number {
  const [rows, cols] = shape(output);
  let sum = 0;
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      const diff = ((output[i] as Vector)[j] as number) - ((target[i] as Vector)[j] as number);
      sum += diff * diff;
    }
  }
  return sum / (rows * cols);
}

export interface GradcheckResult {
  maxAbsError: number;
  maxRelError: number;
  checkedParameters: number;
}

/**
 * Numerical gradient check: central finite differences of the MSE loss
 * against the analytic backward pass, over EVERY parameter entry.
 * Parameters are perturbed in place and restored exactly.
 */
export function gradcheck(
  model: MultiHeadAttention,
  X: Matrix,
  target: Matrix,
  mask?: Mask,
  eps = 1e-6,
): GradcheckResult {
  const cache = model.forward(X, mask);
  const [rows, cols] = shape(cache.output);
  const dOutput = cache.output.map((row, i) =>
    row.map((value, j) => (2 * (value - ((target[i] as Vector)[j] as number))) / (rows * cols)),
  );
  const { grads } = model.backward(X, cache, dOutput);

  let maxAbsError = 0;
  let maxRelError = 0;
  let checked = 0;
  const matrixKeys = ["Wq", "Wk", "Wv", "Wo"] as const;
  const vectorKeys = ["bq", "bk", "bv", "bo"] as const;

  const compare = (analytic: number, numeric: number): void => {
    const abs = Math.abs(analytic - numeric);
    const rel = abs / Math.max(1e-8, Math.abs(analytic) + Math.abs(numeric));
    maxAbsError = Math.max(maxAbsError, abs);
    maxRelError = Math.max(maxRelError, rel);
    checked++;
  };

  for (const key of matrixKeys) {
    const param = model.params[key];
    const grad = grads[key];
    for (let i = 0; i < param.length; i++) {
      for (let j = 0; j < (param[i] as Vector).length; j++) {
        const original = (param[i] as Vector)[j] as number;
        (param[i] as Vector)[j] = original + eps;
        const plus = mseLoss(model.forward(X, mask).output, target);
        (param[i] as Vector)[j] = original - eps;
        const minus = mseLoss(model.forward(X, mask).output, target);
        (param[i] as Vector)[j] = original;
        compare((grad[i] as Vector)[j] as number, (plus - minus) / (2 * eps));
      }
    }
  }
  for (const key of vectorKeys) {
    const param = model.params[key];
    const grad = grads[key];
    for (let i = 0; i < param.length; i++) {
      const original = param[i] as number;
      param[i] = original + eps;
      const plus = mseLoss(model.forward(X, mask).output, target);
      param[i] = original - eps;
      const minus = mseLoss(model.forward(X, mask).output, target);
      param[i] = original;
      compare(grad[i] as number, (plus - minus) / (2 * eps));
    }
  }
  return { maxAbsError, maxRelError, checkedParameters: checked };
}
