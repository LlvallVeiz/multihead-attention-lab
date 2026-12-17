# multihead-attention-lab

Multi-head attention from first principles in TypeScript — scaled
dot-product attention, head splitting and concatenation, causal and
padding masks, a hand-written backward pass verified by numerical
gradient checking, and a measured answer to "why more than one head?"
on a task where a single head provably cannot win.

No ML library and no runtime dependencies: dense matrices are
`number[][]`, gradients are derived and coded by hand, and every
headline number below is copied from a real run of this code
(`examples/demo-output.txt`).

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

## Theory in 60 seconds

One attention head (Vaswani et al., 2017):

```
Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
```

Each query row forms **one** probability distribution over key
positions and returns the corresponding weighted average of value rows.
The `1/sqrt(d_k)` factor keeps dot products at unit-ish variance so the
softmax does not saturate as dimension grows.

Multi-head attention runs `h` of these in parallel on column blocks of
the projected Q, K, V, then concatenates and re-projects:

```
Q = X Wq + bq,   K = X Wk + bk,   V = X Wv + bv
head_i = Attention(Q_i, K_i, V_i)          d_head = d_model / h
Y = concat(head_1, ..., head_h) Wo + bo
```

The fact this lab is built around: **at fixed `d_model`, the parameter
count `4 * (d_model^2 + d_model)` is identical for 1 head or 16.**
Heads do not add capacity; they re-factorise the same budget into
parallel distributions that can look at different positions, for
different reasons, at the same time.

Two more properties are implemented and pinned by tests:

- **Masks.** A boolean "allowed" mask (`mask[i][j] = true` means query
  `i` may attend to key `j`). Blocked weights are exactly 0. Causal
  (decoder) and key-padding masks are provided and composable. A fully
  masked row returns zeros — and its output row is exactly the output
  bias — instead of NaNs.
- **Permutation equivariance.** With no positional encoding, permuting
  input rows permutes output rows identically (measured max deviation
  `6.66e-16`). Attention alone has no notion of order; position must be
  injected by the caller, exactly as in the original paper.

## Headline result: one head vs two heads, same parameters

The **two-relation retrieval task** (`src/task.ts`): each length-7
sequence has a query token plus a shuffled mix of 1–3 "A" tokens, 1–3
"B" tokens, and distractors. A and B tokens each carry a random
6-vector **in the same input dimensions**. The target at the query
position is `[0 0 0 0 | mean(A values) | mean(B values)]`.

A single head can only form one value mixture `p * meanA + q * meanB`
(a 6-vector) and apply a fixed linear map to it; that cannot recover
the independent 12-vector `(meanA, meanB)`. Two heads face no such
bottleneck: one averages the A tokens, the other the B tokens.

Both models have `d_model = 16`, **1088 parameters**, identical initial
matrices (same seed), the same 128 training examples, full-batch Adam
on the hand-written gradients, 150 epochs. Held-out set: 256 examples.

| model | train MSE | test MSE | query-row mass on A | mass on B |
|---|---|---|---|---|
| zero predictor | — | 0.4884 | — | — |
| 1 head | 0.2091 | 0.2536 | 0.084 | 0.907 |
| 2 heads | 4.30e-5 | 5.19e-5 | head 0: 0.985 / head 1: 0.006 | head 0: 0.009 / head 1: 0.984 |

**Test MSE ratio: 4888x in favour of two heads**, at identical
parameter count. The heads specialise cleanly (one relation each,
entropy 0.673 and 0.628 nats vs the `ln 7 = 1.946` maximum), while the
single head mostly gives up on A (mass 0.084) and plateaus near its
structural floor. Reproduce with `npm run demo` or `npm run examples`.

### Design note: the attention-sink loophole

The first draft of this task put A values and B values in *disjoint*
dimensions, with A/B each present in half the examples. A single head
nearly solved it (test MSE 0.0013 vs 0.0010 for two heads): it parked
most of its mass on the query token — an attention sink — keeping
`alpha_A` and `alpha_B` each roughly constant, then rescaled the
output. Sharing the value dimensions between A and B closes that
loophole, because the bottleneck becomes the rank of the mixture, not
the size of the weights. The sink effect itself is well documented in
trained models (Clark et al., 2019; see `docs/RESEARCH.md`).

## Quick start

Requires Node >= 20. TypeScript is a devDependency; there are no
runtime dependencies.

```bash
npm install
npm test          # builds with tsc, then runs node --test (25 tests)
npm run demo      # comparison + masks + equivariance + gradcheck
npm run examples  # the scripted examples in examples/
node dist/cli.js compare    # just the 1-head vs 2-head comparison
node dist/cli.js masks      # causal + padding mask weights
node dist/cli.js gradcheck  # numerical gradient check, plain + masked
```

## What's inside

| file | contents |
|---|---|
| `src/matrix.ts` | dense `number[][]` helpers: matmul, transpose, column slice/concat |
| `src/rng.ts` | seeded mulberry32 RNG + Box-Muller Gaussians (everything reproduces) |
| `src/masks.ts` | causal, key-padding, combined, and full masks |
| `src/attention.ts` | numerically stable masked softmax, scaled dot-product attention, row entropy |
| `src/mha.ts` | `MultiHeadAttention` forward + hand-written backward, split/concat heads, `gradcheck` |
| `src/task.ts` | two-relation retrieval task, full-batch Adam, head-specialisation stats, `compareHeads` |
| `src/cli.ts` | `demo` / `compare` / `masks` / `gradcheck` commands |
| `src/index.ts` | public API re-exports |
| `tests/` | 25 tests: hand-computed attention, mask exactness, equivariance, gradcheck, task outcome |
| `examples/` | scripted examples + captured real output (`demo-output.txt`) |
| `docs/RESEARCH.md` | sources (Vaswani, Bahdanau, Luong, Voita, Michel, Clark, FlashAttention, …) and design decisions |

## Verification

- **Gradient checking:** central finite differences over *every*
  parameter (288 at `d_model = 8`, 2 heads): max abs error `2.57e-10`,
  max rel error `2.11e-7`; also passes under a causal mask with 4 heads.
- **Hand-computed attention:** weights and outputs checked against
  closed-form values; the `1/sqrt(d_k)` factor pinned exactly at
  `d_k = 64`; softmax checked at scores of magnitude 10000.
- **Mask exactness:** blocked weights are `=== 0`, not approximately 0,
  in every head, for causal and padding masks.
- **Equivariance:** `max |permute(f(X)) - f(permute(X))| = 6.66e-16`.
- **Task outcome:** the test suite re-trains both models (100 epochs)
  and asserts the single head stays above MSE 0.1, two heads go below
  0.01, the ratio exceeds 20x, and the heads specialise
  (own-relation mass > 0.9, other < 0.05).

## Limitations

- Self-attention only (Q, K, V from the same input); cross-attention is
  a small extension of `scaledDotProductAttention`, which already
  accepts separate Q/K/V.
- The full `n x n` weight matrix is materialised on purpose, for
  inspection. For large `n`, see FlashAttention (cited in
  `docs/RESEARCH.md`).
- No positional encoding, dropout, or residual/LayerNorm wrapper: this
  is the attention mechanism in isolation, not a full Transformer block.
- The retrieval task is synthetic and deliberately adversarial to a
  single head; it demonstrates the factorisation argument, not a claim
  about how many heads real models need (often fewer than they have —
  see Michel et al., 2019, in `docs/RESEARCH.md`).

## License

MIT — see `LICENSE`.
