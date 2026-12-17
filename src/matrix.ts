/**
 * Dense matrices as `number[][]` (row-major). Deliberately small and
 * explicit: this lab is about the attention math, not about BLAS.
 */
export type Matrix = number[][];
export type Vector = number[];

export function shape(m: Matrix): [number, number] {
  const rows = m.length;
  const cols = rows === 0 ? 0 : (m[0] as Vector).length;
  for (const row of m) {
    if (row.length !== cols) throw new Error("ragged matrix: rows differ in length");
  }
  return [rows, cols];
}

export function zeros(rows: number, cols: number): Matrix {
  return Array.from({ length: rows }, () => new Array<number>(cols).fill(0));
}

export function zerosVector(n: number): Vector {
  return new Array<number>(n).fill(0);
}

export function clone(m: Matrix): Matrix {
  return m.map((row) => [...row]);
}

export function transpose(m: Matrix): Matrix {
  const rows = m.length;
  const cols = rows === 0 ? 0 : (m[0] as Vector).length;
  const out = zeros(cols, rows);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      (out[j] as Vector)[i] = (m[i] as Vector)[j] as number;
    }
  }
  return out;
}

export function matmul(a: Matrix, b: Matrix): Matrix {
  const rows = a.length;
  const inner = rows === 0 ? 0 : (a[0] as Vector).length;
  const innerB = b.length;
  const cols = innerB === 0 ? 0 : (b[0] as Vector).length;
  if (inner !== innerB) {
    throw new Error(`matmul shape mismatch: ${rows}x${inner} times ${innerB}x${cols}`);
  }
  const out = zeros(rows, cols);
  for (let i = 0; i < rows; i++) {
    const aRow = a[i] as Vector;
    const outRow = out[i] as Vector;
    for (let k = 0; k < inner; k++) {
      const aik = aRow[k] as number;
      if (aik === 0) continue;
      const bRow = b[k] as Vector;
      for (let j = 0; j < cols; j++) {
        outRow[j] = (outRow[j] as number) + aik * (bRow[j] as number);
      }
    }
  }
  return out;
}

/** Add the same bias vector to every row (broadcast). Returns a new matrix. */
export function addBias(m: Matrix, bias: Vector): Matrix {
  const cols = m.length === 0 ? 0 : (m[0] as Vector).length;
  if (bias.length !== cols) {
    throw new Error(`bias length ${bias.length} does not match ${cols} columns`);
  }
  return m.map((row) => row.map((value, j) => value + (bias[j] as number)));
}

export function add(a: Matrix, b: Matrix): Matrix {
  const [rows, cols] = shape(a);
  const [rowsB, colsB] = shape(b);
  if (rows !== rowsB || cols !== colsB) {
    throw new Error(`add shape mismatch: ${rows}x${cols} vs ${rowsB}x${colsB}`);
  }
  return a.map((row, i) => row.map((value, j) => value + ((b[i] as Vector)[j] as number)));
}

export function scale(m: Matrix, factor: number): Matrix {
  return m.map((row) => row.map((value) => value * factor));
}

/** Columns [start, end) of every row, as a new matrix. */
export function sliceCols(m: Matrix, start: number, end: number): Matrix {
  const cols = m.length === 0 ? 0 : (m[0] as Vector).length;
  if (start < 0 || end > cols || start >= end) {
    throw new Error(`invalid column slice [${start}, ${end}) of ${cols} columns`);
  }
  return m.map((row) => row.slice(start, end));
}

/** Concatenate matrices side by side; all must share the row count. */
export function concatCols(parts: Matrix[]): Matrix {
  if (parts.length === 0) throw new Error("concatCols needs at least one matrix");
  const [rows] = shape(parts[0] as Matrix);
  for (const part of parts) {
    if (part.length !== rows) throw new Error("concatCols row count mismatch");
  }
  const out: Matrix = Array.from({ length: rows }, () => []);
  for (const part of parts) {
    for (let i = 0; i < rows; i++) {
      (out[i] as Vector).push(...(part[i] as Vector));
    }
  }
  return out;
}

/** Write `block` into `target` at column offset `colStart`, in place. */
export function writeCols(target: Matrix, block: Matrix, colStart: number): void {
  const [rows, cols] = shape(block);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      (target[i] as Vector)[colStart + j] = (block[i] as Vector)[j] as number;
    }
  }
}

export function columnSums(m: Matrix): Vector {
  const [rows, cols] = shape(m);
  const out = zerosVector(cols);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      out[j] = (out[j] as number) + ((m[i] as Vector)[j] as number);
    }
  }
  return out;
}

export function maxAbsDiff(a: Matrix, b: Matrix): number {
  const [rows, cols] = shape(a);
  const [rowsB, colsB] = shape(b);
  if (rows !== rowsB || cols !== colsB) {
    throw new Error(`maxAbsDiff shape mismatch: ${rows}x${cols} vs ${rowsB}x${colsB}`);
  }
  let worst = 0;
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      worst = Math.max(worst, Math.abs(((a[i] as Vector)[j] as number) - ((b[i] as Vector)[j] as number)));
    }
  }
  return worst;
}

export function formatMatrix(m: Matrix, digits = 3): string {
  return m
    .map((row) => row.map((value) => value.toFixed(digits).padStart(digits + 4)).join(" "))
    .join("\n");
}
