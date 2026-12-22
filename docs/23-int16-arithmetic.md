# 16-bit integer operations for large models (draft for testnet 2)

**Status: `[DRAFT, NOT CONSENSUS]`.** No transaction refers to these operations yet. Two implementations exist and agree
(`vearl-core/tools/int16_ops.py`: numpy reference and GPU; `vearl-core/src/int16.rs`: the judge in the language of the chain),
and one real model runs entirely on them. Commitments, the model registry and the verification protocol are not designed here.

## 1. Why a new number format

The tensor programs of `docs/07` §12 compute with 8-bit integers. A 0.6 billion model reached a cosine of only 0.77 with its
floating-point original in that format, despite many model-specific tricks (`docs/12` §4 nonies). With **int8 weights and int16
activations**, one scale per output row of every matrix, the same family of models reaches 0.996 to 0.998 without any of them.

## 2. Conventions

- An activation is an int16 in `[-32767, 32767]`; a weight an int8 in `[-127, 127]`.
- A tensor is `(tokens, features)`; no operation requires a square tensor or a fixed size.
- `rhu(v, s) = floor((v + 2^(s-1)) / 2^s)` (rounding half up), `s` in `1..=62`; `sat(v) = clamp(v, -32767, 32767)`.
- A multiplier `m` is in `0..=32767`. A real scale ratio `ρ` is written `m · 2^-s` with `m` in `[16384, 32767]` (`m = 0` when
  negligible). The pairs `(m, s)` are part of the model, computed off chain; no floating point takes part in a result.
- Rows, columns and groups have at most `2^16` entries, so that every intermediate value fits in 64 bits.

## 3. The operations

| operation | output | what a judge reads for one output |
|---|---|---|
| `Linear` (weights × activations) | `sat(rhu(m_i · Σ_k W[i][k] · x[t][k], s_i))` | row `i` of `W`, the vector of token `t` |
| `MatMul` (activations × activations) | `sat(rhu(m · Σ_k a[i][k] · b[k][j], s))` | one row, one column |
| `RmsNorm` (per token, groups of `g` features) | `r = max(1, isqrt(floor(Σ v² · 65536 / g)))`, `y_i = sat(nearest(v_i · G_i / r))` | one group and its gains `G` |
| `Rope` (per head of size `h`) | `y_i = sat(rhu(a_i·cos_i − b_i·sin_i, 14))`, `y_{h/2+i} = sat(rhu(b_i·cos_i + a_i·sin_i, 14))` | four numbers |
| `Softmax` (per query, causal or not) | see below | the scores of one query |
| `Lut` | `T[x + 32768]` (65,536 entries) | one number, one table entry |
| `Mul` | `sat(rhu(a · b · m, s))` | two numbers |
| `Add` | `sat(rhu(a·m_a + b·m_b, s))` | two numbers |

`nearest(a / r) = floor((2a + r) / 2r)`. `a`, `b` in `Rope` are the two halves of the head; `cos`, `sin` are tables in units of
`2^-14`. `G_i` carries the learned gain of the layer, the factor 256 of the root and the output scale (`|G_i| ≤ 2^40`).

**Softmax.** Over the keys a query sees (causal: keys `0..=q`; the others output 0), with `top` the largest score:
`idx = rhu((top − v) · m, s)` in 1/256 of an octave; `e = E[idx mod 256] >> (idx div 256)` if `idx < 24 · 256`, else 0, where
`E[f] = round(2^30 · 2^(−f/256))`; output `nearest(e · 32767 / Σ e)`.

**Exactness on a GPU.** Matrix products are cut into bytes (`x = 256·hi + lo`, `|hi|, |lo| ≤ 128`) and into runs of 1024 terms:
every partial sum of the 32-bit floating-point units is then an integer below `2^24`, hence exact in any order of summation.
Reduced-precision modes (TF32) must be off.

## 4. A Qwen3 model in this format (`tools/qwen3_int16.py`)

Off chain, once, in floating point: the gains of the two norms of each layer are folded into the matrices that follow them and the
residual stream is rotated by a fixed orthogonal matrix (both exact); every matrix is rounded to int8 with one scale per row;
static activation scales are taken from calibration texts (152 here) with a margin of 1.5. The result is the integer model:
matrices, multipliers and shifts, normalisation gains, one SiLU table per layer, the cos/sin tables, the rotated word table.
The client turns the verified integer state of the last token into the usual unit vector (unrotation, final norm: public).

One layer: `RmsNorm → Linear (q, k, v) → RmsNorm per head → Rope → MatMul (scores) → Softmax → MatMul (context) → Linear → Add →
RmsNorm → Linear (gate, up) → Lut → Mul → Linear (down) → Add`.

## 5. Measured (NVIDIA A10, `[MEASURED]`)

| | Qwen3-Embedding-0.6B | Qwen3-Embedding-4B |
|---|---|---|
| cosine to the float model, 112 short sentences (min) | 0.9959 (0.9918) | 0.9978 (0.9937) |
| cosine, 8 documents of 180 to 230 tokens (min) | 0.9927 (0.9899) | 0.9922 (0.9845) |
| cosine, 1,379 STS-B sentences (min) | 0.9953 (0.9795) | 0.9975 (0.9855) |
| STS-B Spearman, float → integer | 0.8459 → 0.8464 | 0.8687 → 0.8693 |
| saturated activations on the topic sentences and documents | none | none |
| integer model size | 0.70 GiB | 4.11 GiB |
| GPU memory, short texts / up to 2,048 tokens | 1.4 / 4.9 GiB | 5.7 / 12.9 GiB |
| tokens per second (1 text of 64 to 2,048 tokens; 16 of 128) | 530 to 1,750 | 170 to 360 |
| 12 texts alone or in one batch | same integers | same integers |
| numpy reference against GPU, whole model, one short sentence | identical | identical |

The speed is that of a plain torch implementation with 64-bit integers everywhere, not of a dedicated kernel.

## 6. Not done

- Commitments of the tensors, model registry, job transactions, verification by re-execution and bisection to one operation.
- Determinism measured on two GPU models (A10, RTX 4070 SUPER) against a CPU reference: other GPU generations must be tested.
- A dedicated GPU kernel (speed and memory); lengths beyond 2,048 tokens.
- Larger and adversarial calibration: an unusual text could saturate a value (it stays verifiable, only less accurate).
- Generation of text (key/value cache, deterministic sampling) for the chat and proof models.
