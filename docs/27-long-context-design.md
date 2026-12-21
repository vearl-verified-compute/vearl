# 27. Long context: what limits it today and a design that does not weaken verification

Status: **design only. Nothing in this document is implemented, deployed or active on any network.** Every item below changes what a trace commits to, so it is a
consensus change (a new program version) and needs the process of section 7 before any code reaches a public network. The numbers in sections 1-2 are
measured or computed from the real Qwen3-4B program (36 layers, 32 query heads, 8 key/value heads, head size 128); sections 3-6 are proposals.

Scope: the models the chain has (Qwen3-0.6B, Qwen3-Embedding-4B, Qwen3-4B, Pythagoras-Prover-4B, ESMC-6B). No model of 10 billion parameters or more is assumed.

## 1. What limits the context today

Three limits, in the order they bite:

1. `MAX_SEQ = 1024` tokens (`inferjob.rs`), a policy constant of the job format.
2. `MAX_TENSOR = 2^28` values (`infer.rs`): a tensor of `Scores` or `Softmax` has `heads * T * T` values, so for 32 heads the limit is T = 2,896.
3. **The whole trace is held in memory and committed in full.** Every tensor of every operation is a leaf set of the trace. The attention tensors are quadratic in T.

Measured and computed for the Qwen3-4B program (int16 values, 2 bytes each; the fit `values = 2.73 M * T + 2,304 * T^2` reproduces the measured
2.002 G values at T = 512, 0.387 G at T = 128 and 5.21 G at T = 1,024):

| tokens T | trace now | of which attention tensors (`Scores`, `Softmax`) | one `Scores` tensor | trace if attention is one fused operation |
|---|---|---|---|---|
| 128 | 0.8 GB | 0.08 GB | 0.5 M values | 0.7 GB |
| 512 | 4.0 GB | 1.2 GB | 8.4 M | 2.8 GB |
| 1,024 | 10.4 GB | 4.8 GB | 33.6 M | 5.6 GB |
| 2,048 | 30.5 GB | 19.3 GB | 134 M | 11.2 GB |
| 4,096 | 100 GB | 77 GB | **537 M (over MAX_TENSOR)** | 22.4 GB |
| 32,768 | 5.1 TB | 4.95 TB | 34.4 G | 179 GB |

So raising `MAX_SEQ` alone does not give a long context: past 2,048 tokens the trace of the current program cannot exist on any single machine, and past 2,896 a
tensor is refused by the validity check. A 32k context needs two changes: the attention must stop being committed as T x T tensors, and the executor must stop keeping every
tensor (even the linear part is 179 GB at 32k).

What does not limit it: the K/V cache itself is small (36 layers x 2 x 8 heads x 128 x 2 bytes = **147 KB per token**, 4.8 GB at 32k), and the arithmetic cost of attention
per generated token is linear in T.

## 2. What is already good

* K and V are ordinary committed tensors of the trace, row per token. A generation step's K/V rows for earlier tokens are the rows of the step before (`same_prefix`,
  `Trace::after`): the integrity of the cache is the integrity of the commitments, checked by the dispute game like any other tensor. No new assumption.
* The dispute game ends on one recomputed cell by the judge; its cost per cell is bounded by the operation (`int16::MAX_LEN` = 65,536 multiply-adds).
* On the card, a generation step already computes every operation at the cost of a few rows (docs/26 section 3.3-3.4).

## 3. Proposal A: attention as ONE committed operation (`Attention`)

A new operation kind `Attention { q, k, vt?, heads, kv_heads, hd, m_scores, s_scores, m_soft, s_soft, m_ctx, s_ctx, causal }` that has the **exact integer semantics of the
composition** `Scores -> Softmax(causal) -> Context` that the programs use now (same rounding, same table), but whose trace contains only its output (T, heads * hd).
The T x T tensors are never committed.

Soundness argument (what has to hold, nothing weaker is accepted):

* The output cell `out[i][h*hd + c]` is a pure function of the committed tensors `q`, `k`, `v` and the parameters. The judge can recompute any one cell:
  `scores[j] = round(q_i,h . k_j,h)` for `j <= i` (`hd` MACs each), the integer softmax weights of that row (a max and a sum over `i+1` entries, then one division per
  weight), then `sum_j w_j * v[j][c]` (`i+1` MACs). **Cost of one cell: `(i + 1) * (hd + 2)` MACs and `i + 1` table lookups**, at most `T * (hd + 2)`: 4.2 M at T = 32k,
  hd = 128. That is not a single dot of `MAX_LEN` terms, so it needs its own bound (`MAX_CELL_MACS`, section 5) and the judge must be allowed that cost.
* To keep each dispute move small, the loser of the first game is asked to open the row-level intermediates of the disputed cell: the scores row and the weights row, under
  a Merkle root announced in the move. The game then continues on these two vectors with the ordinary single-cell rules (one score = `hd` MACs, one weight = the row max/sum, one
  context cell = `i+1` MACs). A party that announces a root that is inconsistent with the committed `q`, `k`, `v` loses at the first cell that does not match. Moves are at most
  one row of T int16 values: 64 KB at 32k.
* Two executors that agree on the output are not thereby right: the output is checked against the program only if somebody challenges, as for every other operation. No
  verification count or security parameter changes; the set of operations that can be challenged is the same (the cells of the output of `Attention`).

**New security assumption introduced: none** beyond the existing ones (collision resistance of the Merkle hash, availability of at least one honest challenger). One new
*resource* assumption: validators can afford `MAX_CELL_MACS` per dispute step.

Executor cost: no T x T tensor in memory or on the wire; per layer the memory is linear. On the card the operation is a fused kernel (section 6).

## 4. Proposal B: do not keep every tensor (streaming commitment)

Even with A, 179 GB of trace at 32k does not fit. The executor does not need to **keep** the tensors, only to commit to them:

* While running, it hashes each tensor as the card produces it (what docs/26 section 3.7 already does on the card, one root per tensor), keeps the roots and the
  K/V cache, and drops the tensors.
* When a dispute asks for the cells of operation `k`, the executor **re-runs the step** (the program is deterministic and bit-exact, a property that is tested
  on every release) and regenerates the tensors it needs, checking that the roots it produces are the roots it committed to. A mismatch means the executor
  cannot defend its commitment, which is a lost dispute, never a wrong win.
* Cost: one extra step run per dispute, paid by the party that was challenged. Disputes are rare and the price of a lost one is the stake.

This also removes the 28 GB host-RAM requirement of ESMC at 1,024 residues (docs/26 section 3.5) with no change of the protocol: it is a change of `Trace`/`Prover`
storage only, and could be done first, independently of A.

## 5. Constants and limits to set (all of them part of a new program version)

| constant | now | proposal | reason |
|---|---|---|---|
| `MAX_SEQ` | 1,024 | 32,768 for programs that use `Attention` | a policy of the job format, versioned per program |
| `MAX_TENSOR` | 2^28 values | unchanged | with A no attention tensor is committed; the largest tensor at 32k is `T x ffn` = 319 M: needs 2^29 (a change) or chunked tensors |
| `MAX_CELL_MACS` | not needed (a cell is one dot of at most 65,536 terms) | `T_max * (hd + 2)` = 4.3 M | bounds the work of a judge for one cell |
| price of a job | `macs_for` counts `Scores` and `Context` | `Attention` counts `heads * T^2/2 * (2 hd + 2)` | the job price follows the real work |

The 4.3 M MACs per judged cell is about 3 ms on a CPU core; it must be priced into the dispute fee (the loser pays) so that frivolous disputes stay expensive.

## 6. The card side (what would be built after the design is accepted)

* A fused integer attention kernel: for a block of query rows and a head, pass 1 computes the scores and the row maximum, pass 2 the sum of the weights (the integer
  softmax divides by the final sum with a rounding that does not allow the usual running-max rescaling of floating-point FlashAttention), pass 3 the weights and the context.
  The scores are computed three times (cheap against reading K and V once per pass from the cache); all in exact integers, bit for bit equal to `Scores -> Softmax -> Context`
  (tests: the existing kernels are the oracle, then the CPU code).
* K/V cache in pages on the card (page = 128 tokens x 8 heads x 128 x 2 bytes = 256 KB), appended once per step, read in place by the kernel: no re-upload and no copy of
  the prefix. 4.8 GB at 32k, so the context fits next to the weights of a 4B model on a 24 GB card (8 GB of weights, 4.8 GB of cache).
* A generation step then costs the new row of every operation plus one attention row per head: linear in T, which is what makes 30+ tokens/s possible at long context.

## 7. Process before any of this reaches a network

1. This document reviewed, with the dispute game owner (the cell-level rule of section 3 is the part to attack).
2. Reference implementation on the CPU (`Op::Attention` in `infer.rs`), with the oracle test: for random programs, the output equals the composition of the three existing
   operations bit for bit (`tests/`), including saturation cases, causal masks, grouped heads (`heads % kv_heads == 0`).
3. The dispute game extended and fuzzed: honest vs cheater at every cell of the fused operation, at short T, with and without the row-level opening.
4. Card kernel with `diff` tests against the CPU, then the suite of docs/26 (`bench_suite.py`) on the models with an `Attention` variant of their program.
5. A **new program version** for each model (the program is part of the model id, so existing registered models and jobs are untouched: no flag day, no migration of
   running jobs); an isolated devnet with both versions side by side.
6. Only then a decision, by the maintainers, to register the new versions on a public network. Nothing here is deployed automatically.

## 8. Not covered, on purpose

* Speculative decoding, INT4/FP8 weights or activations, and proof aggregation each change what a trace commits to or add a new verification assumption; each needs its own
  design note. They are not needed for the long-context work above.
* Models of 10 billion parameters or more: out of the present scope.
