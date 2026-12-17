import { Matrix, Vector, matmul, scale, shape, transpose, zeros } from "./matrix";
import { Mask } from "./masks";

/**
 * Row-wise softmax with an optional boolean "allowed" mask.
 *
 * Numerical stability: each row is shifted by its maximum allowed score
 * before exponentiating, so scores of magnitude 1e4 do not overflow.
 * Blocked positions get weight exactly 0. A row whose positions are ALL
 * blocked returns an all-zero row (documented choice; the alternative,
 * NaN from 0/0, silently poisons downstream layers — real frameworks
 * differ here, and tests pin this behaviour down).
 */
export function softmaxRows(scores: Matrix, mask?: Mask): Matrix {
  const [rows, cols] = shape(scores);
  if (mask !== undefined && (mask.length !== rows || mask.some((row) => row.length !== cols))) {
    throw new Error(`mask shape does not match scores ${rows}x${cols}`);
  }
  const out = zeros(rows, cols);
  for (let i = 0; i < rows; i++) {
    const scoreRow = scores[i] as Vector;
    const maskRow = mask?.[i];
    let max = -Infinity;
    for (let j = 0; j < cols; j++) {
      if (maskRow === undefined || maskRow[j]) {
        max = Math.max(max, scoreRow[j] as number);
      }
    }
    if (max === -Infinity) continue; // fully masked row -> zeros
    let sum = 0;
    const outRow = out[i] as Vector;
    for (let j = 0; j < cols; j++) {
      if (maskRow === undefined || maskRow[j]) {
        const e = Math.exp((scoreRow[j] as number) - max);
        outRow[j] = e;
        sum += e;
      }
    }
    for (let j = 0; j < cols; j++) {
      outRow[j] = (outRow[j] as number) / sum;
    }
  }
  return out;
}

export interface AttentionResult {
  /** (nQuery x dValue) weighted sums of value rows. */
  output: Matrix;
  /** (nQuery x nKey) attention weights; rows sum to 1 unless fully masked. */
  weights: Matrix;
  /** (nQuery x nKey) scaled scores Q K^T / sqrt(dKey), before softmax. */
  scores: Matrix;
}

/**
 * Scaled dot-product attention (Vaswani et al., 2017):
 *
 *   Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
 *
 * The 1/sqrt(d_k) factor keeps the dot products at unit-ish variance when
 * the components of q and k are independent with unit variance; without
 * it, large d_k pushes softmax into saturation where gradients vanish.
 */
export function scaledDotProductAttention(
  Q: Matrix,
  K: Matrix,
  V: Matrix,
  mask?: Mask,
): AttentionResult {
  const [nQuery, dKey] = shape(Q);
  const [nKey, dKeyK] = shape(K);
  const [nValue] = shape(V);
  if (dKey !== dKeyK) throw new Error(`Q/K key dimension mismatch: ${dKey} vs ${dKeyK}`);
  if (nKey !== nValue) throw new Error(`K/V length mismatch: ${nKey} keys vs ${nValue} values`);
  if (nQuery === 0 || nKey === 0) throw new Error("Q and K must be non-empty");

  const scores = scale(matmul(Q, transpose(K)), 1 / Math.sqrt(dKey));
  const weights = softmaxRows(scores, mask);
  const output = matmul(weights, V);
  return { output, weights, scores };
}

/** Shannon entropy (nats) of each row of a weight matrix. */
export function rowEntropies(weights: Matrix): Vector {
  return weights.map((row) => {
    let entropy = 0;
    for (const p of row) {
      if (p > 0) entropy -= p * Math.log(p);
    }
    return entropy;
  });
}
