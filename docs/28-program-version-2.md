# 28. Program version 2: one growing trace, attention without the T x T tensors

Status: **Tested locally** (processors, NVIDIA A10 on Linux, RTX 4070 SUPER on Windows), **chosen for Testnet 2**, not yet run on a public network. Version 2 changes the consensus rules of
verified inference: it can only be part of a network whose genesis is created with software that knows it (rc30 or later). Programs of version 1 keep their meaning, their identifiers and their roots.

## 1. Why

In version 1 a generation of G tokens is G complete programs, each with its own trace, and every attention commits to its scores and weights: heads x T x T values. The commitment, not
the matrix products, set the pace: on an A10 with Qwen3-4B, 0.022 s per token after 32 tokens, 0.091 s after 512, 0.555 s after 900.

## 2. Two operations

They are appended to the list of operations; a program that has one of them is of version 2, and only `Embed, EmbedT, Linear, Rms, Lut, Mul, Add, Bias` (row by row), `Rope` and
`Attention` (before the tail) and `Tail` are allowed in it. `Program::fused()` turns a version 1 program into version 2: same weights, tables and outputs, another model id.

* `Attention { q, k, v, heads, kv_heads, hd, score, soft, ctx, causal }`: exactly the arithmetic of `Scores`, `Softmax` and `Context` of version 1 one after the other
  (docs/23), as one operation. For the query t, the head h and the column c, with S = t + 1 keys when causal, T otherwise:
  `s_j = sat(round(q_t,h . k_j,g(h)))`, `w = softmax_int(s_0 .. s_S-1)`, `out = sat(round(sum_j w_j v_j,g(h),c))`. Only `out` (T x heads*hd) is committed.
* `Tail { x }`: the last `tail` rows of x. `tail` is a property of the job: 1 for a run, the number of generated tokens for a generation. What follows it is computed for those rows only.

Limits: 2^30 values per tensor, 32,768 positions (`MAX_SEQ_V2`), or fewer if the Rope tables of the model are shorter.

## 3. The commitment

Tensors, chunks (1,024 values), leaves and the trace tree are those of version 1. Every operation adds rows and never changes an old one, so each tree grows from the left: an executor
keeps the unfinished chunk and one finished subtree per level. **The sizes of the blocks in which it computes do not appear in the roots.**

A generation is one run on `prompt + generated[..-1]` with `tail` = the number of generated tokens. The claim is the tokens and the root of that trace. Row i of the last operation is
the logits that token i comes from (argmax, or the sampler with the seed of the chain).

## 4. The dispute

1. The claims have different tokens: let i be the first one that differs. Each party posts the root of the run on what both agree on, with a tail of one row (`PrefixRoots`). Same root:
   the one whose token is not the one those logits give loses (`Argmax`). Different roots: the dispute goes on between these two traces.
2. Same tokens: walk down the trace to the first tensor that differs, then to its first chunk and cell, as in version 1.
3. A cell of an attention depends on up to 2 S values and a softmax. Each party posts three roots: the row of scores, the row of weights, the running sums (`AttnRoots`). The first row
   that differs is walked down (`AttnRow`, `AttnChunk`) to one entry, and the judge computes that entry alone: one score (hd products), one weight (one row of scores), one addition,
   or the final rounding.

`PrefixRoot` and `AttnRoots` are statements that nothing earlier binds. If several executors play on one side and one of them posts a wrong statement, that member is judged alone (its
stake, `Loser::A/B` of the sub-dispute) and the dispute goes back to the checkpoint before it. An honest executor never plays on a statement of a team mate that it finds wrong.

**Time to answer.** Each side has one clock for the whole dispute: 180 blocks (and the seconds of the job), of which each answer takes what it used; an answer always has 12 blocks at least.
The same clock holds for jobs of version 1. Before, they gave 3 blocks for each answer: a cheater that also mines wins by default when its opponent's answer was left out of 3 blocks in a row, once in the whole dispute. Simulation
(`tools/adversary_sim.py default`): with 10 / 20 / 30 % of the mining, 13 / 80 / 99.9 % of the disputes won with 3 blocks; none up to 30 % with the clock, 0.3 % at 40 %, 17 % at 45 %.

## 5. Challenges

Every challenge filed in the window is heard, one after the other; challengers that filed the same root are heard once. A lost challenge does not open the window again, a won one does.
This replaces the limit of two challenges per job of earlier drafts, which let two dishonest challengers close the door to an honest one.

## 6. The engine

* `stream::Session` is the reference (processor, plain loops, tests compare everything with it).
* `int16gpu::GpuBatch` is the card: the keys (T x dk) and the values (dk x T) stay in its memory, a block holds rows of several sequences, the leaves and nodes are hashed on
  the card, only the last operation comes back. If the card fails the reference takes the sequence over, and says so on stderr.
* Workers of one process are grouped without a queue thread: the first to find the card free computes a block with everything that waits; it waits at most 2 ms for the sequences of the
  previous block.
* The beginning of a finished sequence can serve again (`share`): only inside the scope given by the caller. Jobs of the chain use one public scope, because their inputs are public. A
  service with private requests must give each client its own scope: **the time to the first token tells whether a beginning was already there**.

## 7. Measured (A10 24 GB, driver 595, Qwen3-4B int8 weights / int16 activations, 2026-12-22)

One sequence, 48 tokens generated, commitments included. Version 1: 6 to 12 tokens, median step.

| prompt | v1, per token | v2, per token (p50 / p95) | v2, first token |
|---|---|---|---|
| 32 | 22 ms | 16.5 / 16.6 ms | 0.018 s |
| 512 | 91 ms | 17.5 / 18.1 ms | 0.13 s |
| 900 | 555 ms | 18.6 / 19.1 ms | 0.27 s |
| 2,000 | not possible | 20.9 / 21.4 ms | 0.69 s |
| 4,000 | not possible | 25.6 / 26.0 ms | 1.78 s |
| 8,000 | not possible | 35.5 / 36.1 ms | 5.1 s |
| 16,000 | not possible | 55.5 / 56.1 ms | 16.8 s |

Together, prompt of 512: 8 sequences 352 tokens/s, 32 sequences 878 tokens/s (steps only, one caller); 24 independent workers of 128 tokens each 440 tokens/s (prompts included).

Checks behind these numbers: tokens of version 1 = tokens of version 2, and all roots card = processor, on the 4B model (prompts of 32 and 300 tokens); every tensor and root on a small
model for seven lengths, three ways to cut the blocks (`tests/infer_v2_gpu.rs`); six deliberate faults in the kernels, all found by those tests.

Disputes on the 4B model, wrong value inside an attention: 45 to 51 moves, 18 kB in all; honest party 0.31 s of computing at 1,000 tokens. A wrong token: 5 moves, 346 kB.

Quality at long contexts, negative log-likelihood on this repository's own documentation, predictions of the last 512 to 2,048 positions of each window:

| context | windows | float (bf16) | integer program | perplexity |
|---|---|---|---|---|
| 1,024 | 16 | 3.1012 | 3.1080 | +0.7 % |
| 4,096 | 4 | 2.9573 | 2.9723 | +1.5 % |
| 8,192 | 2 | 2.7955 | 2.8067 | +1.1 % |
| 16,384 | 1 | 2.3582 | 2.3512 | -0.7 % |

One kind of text and few windows: this shows that nothing breaks with the length, not a general quality score.

### After the rewriting of the attention (same day, same card, same roots)

The table above is the first engine. The attention was then written again (`s_dot_tiled`, `s_softmax`, `s_ctx_one` in `gpu/vearl_int16.cu`); **no value changes**: same roots as the
earlier program at 512, 4,096 and 16,000 tokens.

| context | first token, before | after | next tokens, before | after |
|---|---|---|---|---|
| 512 | 0.128 s | 0.121 s | 17.6 ms | 16.8 ms |
| 4,096 | 1.82 s | 1.38 s | 25.8 ms | 18.2 ms |
| 16,000 | 16.6 s | 9.4 s | 55.3 ms | 22.5 ms |
| 32,000 | 62.4 s | 32.7 s | 94.8 ms | 28.3 ms |

What was found with Nsight Compute: the weights did about 140 operations per value, most of them 64-bit divisions and shifts for values that round to 0 (now two limits found once per row, and
a multiplication by the inverse corrected to the exact quotient); the operands crossed the memory of the card several times (now tiles in shared memory, ordered so that neighbours share the
long operand, and the keys of a head stored together); one kernel lacked registers and wrote seven times too much; a single new token walked the whole context with one group of threads.

**Against ordinary inference** (same card, same model in bf16, PyTorch 2.15 and transformers 5.27, SDPA attention, a plain loop, nothing verified; `gateway/bench/float_reference.py`):

| prompt, sequences | first token: PyTorch | first token: verified | next tokens: PyTorch | next tokens: verified |
|---|---|---|---|---|
| 512, 1 | 0.085 s | 0.121 s | 26.6 ms | 16.8 ms |
| 512, 8 | 0.58 s | 1.06 s | 28.7 ms | 21.0 ms |
| 512, 32 | 2.26 s | 4.31 s | 45.0 ms | 34.9 ms |
| 4,096, 1 | 0.65 s | 1.38 s | 27.6 ms | 18.2 ms |
| 4,096, 4 | 2.51 s | 5.54 s | 39.1 ms | 23.3 ms |
| 16,000, 1 | 3.29 s | 9.38 s | 38.6 ms | 22.5 ms |

Reading the prompt is 1.4 to 2.9 times slower than PyTorch: **this is what remains to improve** (an int16 product is four products of bytes). The next tokens are faster, for a reason that is
not the verification: weights on 8 bits instead of 16, half the memory to read.

**Against the reference engines** (same card and model, nothing verified in them; llama.cpp 1.2.0 with flash attention, vLLM 0.35.0 in bf16 without prefix cache; first token / each next token):

| prompt | verified (int8 weights) | llama.cpp, 8 bits | llama.cpp, bf16 | vLLM, bf16 |
|---|---|---|---|---|
| 512 | 0.122 s / 16.8 ms | 0.079 s / 10.5 ms | 0.096 s / 17.2 ms | 0.076 s / 18.9 ms |
| 4,096 | 1.41 s / 18.3 ms | 0.65 s / 11.5 ms | 0.67 s / 18.3 ms | 0.51 s / 20.2 ms |
| 16,000 | 9.6 s / 22.6 ms | 3.5 s / 15.0 ms | 3.6 s / 21.7 ms | 3.0 s / 23.7 ms |
| 32 sequences of 512, tokens/s after the prompts | 887 | 1,276 | 995 | 1,206 |

At equal size of the weights (8 bits), the verified engine takes 1.5 to 1.6 times as long per token as llama.cpp and 1.5 to 2.7 times as long to read a prompt. One run of each engine with its usual settings, not tuned.

Card against processor on this model: prompt of 512, 128 generated tokens, same root (`4597ccd7...`), 17.6 ms per token on the card and 1,338 ms on 30 processor cores.

**Two cards, two systems** (Qwen3-4B, real text, 64 to 128 generated tokens; A10 with driver 595 on Linux, RTX 4070 SUPER with driver 621 on Windows): **same trace roots** at 512, 4,096 and 16,000
tokens and for 8 sequences together. On the RTX 4070 SUPER: first token 0.116 / 1.14 / 8.6 s, next tokens 22.6 / 23.5 / 27.4 ms.

**The four models of Testnet 2 in version 2**: Qwen3-Embedding-4B, Qwen3-4B, Pythagoras-Prover-4B and ESMC-6B give the last row of their version 1 reference, bit for bit, on three texts each. ESMC-6B on the
A10, commitments included: 300 residues 0.17 s (0.55 s in version 1), 1,000 residues 0.92 s (8.4 s).

## 8. Known limits

* The attention over a long prompt is quadratic: 9.4 s before the first token at 16,000, 33 s at 32,000.
* 32,000 tokens then 16 more on the A10 (24 GB): 33 s before the first token, 28 ms for each next one. The root was not compared with another machine at this length (it was up to 16,384 tokens
  between the grouped and the single run). Quality measured up to 16,384.
* No result for Hopper or Blackwell.
* A model that reads both ways (ESMC-6B) is computed in one block: 1,000 residues fit in 24 GB, 2,000 do not and go to the processor, far more slowly.
* The draw of the executors can be biased by a miner that withholds blocks (docs/09): version 2 does not change that.
* A job that offers more than the executors have at stake finds nobody and waits for its deadline (the client is refunded). Ask first: `vearl-cli infer-quote`.
