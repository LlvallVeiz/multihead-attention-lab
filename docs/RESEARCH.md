# Research notes: multi-head attention

Sources consulted for this lab, and what each one contributed. All URLs
were the canonical publisher/arXiv pages for the works cited.

## Primary source

- **Vaswani et al. (2017), "Attention Is All You Need"**, NeurIPS 2017.
  https://arxiv.org/abs/1706.03762
  Defines scaled dot-product attention
  `softmax(Q K^T / sqrt(d_k)) V`, multi-head attention as parallel
  attention functions on linearly projected Q/K/V whose outputs are
  concatenated and projected again (`Concat(head_1..head_h) W^O`), the
  `d_k = d_model / h` split (their base model: `d_model = 512`, `h = 8`,
  `d_k = 64`), masking of future positions in the decoder, and the need
  for positional encoding because the mechanism itself is
  permutation-equivariant. The 1/sqrt(d_k) scaling is justified there by
  the variance of dot products of unit-variance components. This lab
  implements exactly that formulation, biases included.

## Lineage

- **Bahdanau, Cho & Bengio (2015), "Neural Machine Translation by
  Jointly Learning to Align and Translate"**, ICLR 2015.
  https://arxiv.org/abs/1409.0473
  Additive attention over encoder states: the first widely used
  "soft search" mechanism, and the reason attention weights are read as
  alignments. No scaling factor and no heads; a single distribution.
- **Luong, Pham & Manning (2015), "Effective Approaches to
  Attention-based Neural Machine Translation"**, EMNLP 2015.
  https://arxiv.org/abs/1508.04025
  Dot-product ("general"/"concat") scoring variants; dot-product scoring
  is the direct ancestor of the scaled version used here.

## What heads actually do (and how many you need)

- **Voita et al. (2019), "Analyzing Multi-Head Self-Attention:
  Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned"**,
  ACL 2019. https://arxiv.org/abs/1905.09418
  Finds specialised head roles (positional, syntactic, rare-token) and
  that many heads can be pruned at inference with little loss. The
  two-relation task in this lab is the toy extreme of specialisation:
  each head takes exactly one relation.
- **Michel, Levy & Neubig (2019), "Are Sixteen Heads Really Better than
  One?"**, NeurIPS 2019. https://arxiv.org/abs/1905.10650
  Head pruning during training/inference; often one head per layer
  suffices in trained translation models, but some layers genuinely need
  several. Motivates measuring the 1-vs-many gap on a task where the
  answer is provable instead of assuming more heads always help.
- **Clark et al. (2019), "What Does BERT Look At? An Analysis of BERT's
  Attention"**, BlackboxNLP 2019. https://arxiv.org/abs/1906.04341
  Attention patterns in a trained model: heads attending to delimiters,
  previous tokens, and syntactic dependents; also documents
  high-mass "sink"-like behaviour on separator tokens — the same effect
  that defeated this lab's first task draft (see README, "Design note").

## Implementation references

- **PyTorch `nn.MultiheadAttention` documentation.**
  https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html
  Reference for mask semantics in production frameworks: additive float
  masks vs boolean masks, `key_padding_mask`, and the fully-masked-row
  NaN hazard. This lab uses a boolean "allowed" mask and defines
  fully-masked rows as zeros (pinned by tests) instead of NaNs.
- **Dao et al. (2022), "FlashAttention: Fast and Memory-Efficient Exact
  Attention with IO-Awareness"**, NeurIPS 2022.
  https://arxiv.org/abs/2205.14135
  Not implemented here (this lab materialises the full n x n weight
  matrix on purpose, for inspection), but the reference for how exact
  attention is computed at scale without materialising it.
- **Rush (2018), "The Annotated Transformer"** (Harvard NLP).
  https://nlp.seas.harvard.edu/annotated-transformer/
  Line-by-line implementation walkthrough; useful cross-check for the
  split-heads / concat / output-projection data flow.

## Design decisions taken from the literature

1. **Scale by 1/sqrt(d_head), not 1/sqrt(d_model).** The scaling uses the
   per-head key dimension, as in Vaswani et al.; a test pins the exact
   factor at d_k = 64.
2. **Parameter count is head-count invariant at fixed d_model**
   (4 * (d_model^2 + d_model) with biases). The 1-vs-2-head comparison
   therefore isolates factorisation, not capacity — the control that
   Michel et al.'s pruning experiments apply after the fact.
3. **No positional encoding.** Permutation equivariance is a feature to
   demonstrate, not a bug: position must be injected by the caller.
4. **Fully-masked rows return zeros.** Frameworks differ (NaN vs zeros);
   zeros keep gradients finite and are documented + tested here.
