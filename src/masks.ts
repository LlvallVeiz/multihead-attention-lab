/**
 * Attention masks. Convention used everywhere in this lab:
 *
 *   mask[i][j] === true   -> query position i MAY attend to key position j
 *   mask[i][j] === false  -> blocked; the attention weight is exactly 0
 *
 * (Some frameworks use the opposite convention, or additive float masks;
 * the boolean "allowed" form is the least ambiguous to reason about.)
 */
export type Mask = boolean[][];

function checkSquare(mask: Mask, n: number): void {
  if (mask.length !== n || mask.some((row) => row.length !== n)) {
    throw new Error(`mask must be ${n}x${n}`);
  }
}

/**
 * Causal (autoregressive / decoder) mask: position i may attend to
 * positions j <= i only. This is what stops a language model from
 * reading the token it is supposed to predict.
 */
export function causalMask(n: number): Mask {
  if (!Number.isInteger(n) || n <= 0) throw new Error(`n must be a positive integer, got ${n}`);
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => j <= i),
  );
}

/**
 * Key-padding mask: `valid[j]` says whether key position j holds a real
 * token (true) or padding (false). The same key validity applies to
 * every query row.
 */
export function keyPaddingMask(valid: boolean[]): Mask {
  const n = valid.length;
  if (n === 0) throw new Error("valid must not be empty");
  return Array.from({ length: n }, () => [...valid]);
}

/** Element-wise AND of two masks of the same shape (e.g. causal + padding). */
export function combineMasks(a: Mask, b: Mask): Mask {
  const n = a.length;
  checkSquare(a, n);
  checkSquare(b, n);
  return a.map((row, i) => row.map((allowed, j) => allowed && ((b[i] as boolean[])[j] as boolean)));
}

/** A mask that allows everything (equivalent to passing no mask). */
export function fullMask(n: number): Mask {
  return Array.from({ length: n }, () => new Array<boolean>(n).fill(true));
}

export function formatMask(mask: Mask): string {
  return mask.map((row) => row.map((allowed) => (allowed ? "  . " : "  X ")).join("")).join("\n");
}
