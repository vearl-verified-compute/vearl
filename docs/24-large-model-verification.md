# 24 — Verifying large models by blind re-execution (design draft for testnet 2)

**Status: first implementation `[IMPL]` (reference engine, dispute game, job state machine, tests), not yet reachable from the network: no worker, no node message, no GPU kernel, and the models are registered in code, not in the genesis file.** It builds on `docs/23` (16-bit integer operations, whose judge functions exist in `src/int16.rs` and are tested against a second implementation) and on the level-2 job life cycle of `docs/10`. Every number below that is not marked `[MEASURED]` is a target or an estimate.

## 1. The rule this design must keep

Everything is **verified and verifiable**: no result is paid on trust, there is no "optimistic" mode, and any third party holding the model can reproduce a result bit for bit. For a 4-billion-parameter model the level-1 method (Freivalds check of each product) would move about 8 GB and take about an hour per pass (`docs/11` estimate); re-executing is cheaper and simpler once the arithmetic is exact (`docs/23`, `[MEASURED]`: the same bits on GPU, CPU reference and batched/alone).

The security argument is therefore **exact determinism + a judge that can decide one tiny operation**, not statistics on a sample of products.

## 2. Objects

**Model.** `model_id = H("vearl/model/v1", arch_hash, weights_root)`.
- `arch` = the list of operations of `docs/23` (type, shapes, multipliers, shifts, tables, Rope tables): a few hundred to a thousand small entries per model, stored on chain.
- `weights_root` = Merkle root over the int8 weight rows (one leaf per output row, plus the per-row multipliers). The weights themselves (about 4 GB) are **not** on chain; they are distributed as content-addressed packs (`.vblocks`, `docs/22`-style model store) and anyone can check a pack against the root.
- Testnet 2: the list of models is **fixed in the genesis** (our four chosen models, one after the other). Open registration (a deposit, a public reproduction, a delay) comes after the testnet: a bad model cannot be told apart from a good one by the chain.

**Holders.** A worker declares `Hold{model_id}` with a bond. It runs the conformance vectors of the model first (`tests/vectors/int16.json` plus a few full-model vectors) and refuses to declare a model it does not reproduce. Not answering a drawn job costs a part of the bond.

**Job.** `Infer{model_id, input, kind, escrow, deadline}`.
- `input` = the token ids (≤ `MAX_SEQ`, 1,024 since 2026-12-14: see section 17), in the transaction: public, like every level-2 job. A private-input mode is out of scope.
- `kind` = `Embed` first (the answer is the last hidden state, an int16 vector; the client does the final float norm, `docs/23` §4). `Generate` is phase B (§8).
- No sampling randomness in `Embed`. In `Generate`, all randomness is derived from the chain (§8), never from the worker.

## 3. The trace

Executing the model produces a sequence of **operations**, each with an output tensor. For Qwen3-4B that is about 20 operations per layer × 36 layers (≈ 720; times the number of generated tokens for `Generate`).
- Output tensor of an operation → Merkle tree over chunks of 1,024 int16 values (the same chunk as the exact GPU accumulation of `docs/23`).
- **Trace root** = Merkle root over the output-tensor roots, in operation order (depth ≈ 10 for an embedding, ≈ 17 for a long generation).
- Only the trace root and the result go on chain. The executor keeps **one checkpoint per layer** (about 94 MB at 512 tokens) and recomputes any layer on demand during a dispute, so it never stores the ≈ 2–6 GB of intermediate tensors. Hashing all intermediate tensors during the run (BLAKE3) is the main extra cost: `[TO MEASURE]`.

## 4. Life cycle (the normal case)

1. **Submit** — escrow locked (the 10 % burn of the market stays).
2. **Draw** — `D = 2` blocks after the submit, a seed `s = H(block_hash(height+D), job_id)` picks **k distinct holders** by stake weight (k = 2 by default, 3 for large escrows). Nobody, the client included, knows the draw before block `height+D`.
3. **Commit** — each drawn worker computes the whole trace **alone** and posts `Commit{job, H(trace_root ‖ result ‖ salt)}`. The commitments are hidden until every drawn worker has committed (or the lease runs out). This is what stops a lazy worker from copying another one: it cannot know what to copy.
4. **Reveal** — each posts `Reveal{job, trace_root, result, salt}`; the chain checks it against the commitment.
5. **Agreement** — if all k roots and results are identical, the result is **marked agreed by k independent executions** and the client can use it at once.
6. **Challenge window** `W` (target 5 minutes, 30 blocks): anyone who holds the model may open a dispute (§6). It covers the case where all k drawn workers colluded or share the same bug.
7. **Settle** — after `W` with no dispute, the executors are paid (price minus fee, split equally) and bonds are released. **Payment never happens before the window closes.**

## 5. Disagreement: bisection down to one operation

If two revealed roots differ, the two workers (A and B) play against the chain, which only stores hashes and recomputes one operation at the end.
1. **Walk down the trace tree.** At each round the chain holds a node on which A and B disagree. Each posts the two children of the node (64 bytes). The chain keeps the left child if the left children differ, otherwise the right. About 10 rounds (17 for a long generation), one move per party per round, `move_timeout` 2 minutes: a party that does not move loses.
2. **Reach one operation.** The leaf is the output-tensor root of the first operation whose output differs. Its inputs are outputs of earlier operations (equal in A and B: the roots are equal) or weights (opened against `weights_root`).
3. **Find one cell.** The party that is right opens one differing cell: the value in A's tensor and in B's tensor (Merkle openings, each ≈ 20 hashes), the input rows the cell depends on (openings against the agreed earlier roots) and the weight row (opening against `weights_root`).
4. **Judge.** The chain recomputes that cell with `src/int16.rs` (`linear_cell`, `matmul_cell`, `rmsnorm_group`, `rope_head`, `softmax_row`, `lut`, `mul_cell`, `add_cell`). Cost is bounded: a cell of a linear layer is one dot product of ≤ 10,000 terms; the largest judged object is one softmax row or one RMS group (≤ `MAX_SEQ` or hidden size). The party whose value is not the recomputed one **loses its bond**: half to the winner, half burned. If both are wrong, both lose.
5. Result: the correct root is the agreed one; the winner is paid the full price share, the client is never charged twice.

An accusation of a correct trace fails at step 4 (the judge recomputes the same value), so a challenger who is wrong loses its own challenge bond.

## 6. Public challenge (any holder, any time in `W`)

`Challenge{job, bond}` lets a holder who recomputed the job and obtained a different root dispute the agreed root against **one of the executors** (the chain picks it by the seed), with the same bisection. Reward: half the loser's bond. Cost for the challenger if wrong: its own bond. This is what protects the case where the k workers colluded: security needs **one honest holder who bothers to recompute**, which the reward pays for `[HYP: relies on at least one honest, well-equipped watcher per model]`. The project itself runs watchers during the testnet.

## 7. Why the pieces are there

| attack | answer |
|---|---|
| executor returns a cheaper wrong result | its root differs from the blind honest replica → bisection → judged on one operation → bond lost |
| lazy worker copies the others | commit before reveal; the draw is unknown before block `height+D` |
| attacker fills the holder set with Sybils | draw weighted by **bond**, not by count: probability that all k drawn are the attacker ≈ `f^k` (f = attacker bond share: 10 % → 1 % with k = 2, 0.1 % with k = 3); beyond that the public challenge (§6) |
| the draw is ground by a miner | the seed is a block hash found with proof of work: grinding costs a block per try, so it is not worth it for a job price |
| honest worker with a GPU bug | the bisection ends on a CPU-reference judgement; the self-test at `Hold` time and a partial first-time slash (testnet) limit the cost; **cross-hardware determinism is still unproven (§9)** |
| worker never answers | lease expires, partial bond lost, a new draw |
| huge dispute transactions (DoS) | `MAX_SEQ`, one cell per judgement, a limit of disputes judged per block (as `MAX_L2_FRAUD_PER_BLOCK`) |
| client and executors collude to get the escrow back | the escrow goes to the executors, not to the client: no gain |

## 8. `Generate` (phase B)

- The whole answer is **one job**. The seed `s` of the job (§4 step 2) makes the randomness: for token `t` and vocabulary entry `i`, noise `n(t,i) = G[H(s,t,i) mod 2¹⁶]` where `G` is a frozen table of integer Gumbel noise; the next token is `argmax_i (logit_i · τ⁻¹ + n(t,i))` (the Gumbel-max trick, in integers). Temperature and top-p cut-offs are part of the model program.
- The `argmax` over ≈ 152,000 entries is judged **without opening the whole vocabulary** (300 KB): a max-tree is committed and the dispute descends it (≈ 18 rounds, each judged as the comparison of two values). `[TO MEASURE]`.
- A KV-cache is just earlier operations' outputs: the disputed operation opens what it needs.

## 9. Not done / to prove before it is consensus

1. **Cross-hardware determinism.** Bit-exactness is measured on one GPU type against the CPU reference only (`docs/23` §5). The test on a second architecture (RTX 40 series, then the 50 series) comes **before** anything else is built on this.
2. **A dedicated GPU kernel** for the int16 operations: the current measurement (170–360 tokens/s on a 4B model) uses unoptimised torch. The cost of hashing every intermediate tensor is not measured.
3. **State machine** in `chain.rs`: new transaction tags, registry, draw, commit-reveal, bisection, judge, with the independent Python validators and frozen vectors as for every consensus rule (`docs/07` §12). A tiny two-layer test model first, in the unit tests.
4. **Worker side**: model packs loaded from the store, trace commitment, serving openings, dispute moves, restart in the middle of a dispute.
5. **Economics**: values of price, bond, `W`, `move_timeout`, slash split are placeholders to tune on the testnet.
6. **Open questions for the project**: k = 2 or 3 as the default; whether the client may use the result at agreement or only after `W`; who runs the watchers; open registration of models after the testnet.
7. **Not covered**: private inputs; result quality (a model that is exactly executed can still be a poor model: the quality gate is the STS-type measurement of `docs/23` §5, done once at registration).
8. Chain-level prerequisites from the testnet 1 audit remain open and come first: chain id in signed transactions, fee-zero mempool flooding, lock poisoning, restart replay time.

## 10. What exists in the code (`[IMPL]`, draft, testnet 2)

| piece | file | tests |
|---|---|---|
| program of integer operations (Input, Embed, Linear, MatMulT, Rms, Rope, Softmax, Lut, Mul, Add), weights with a multiplier and a shift per row, side tables, commitments (tensor root over chunks of 1,024 values, trace root over operations) | `src/infer.rs` | `tests/infer.rs` |
| the reference execution (`run_input`) and the judge are **the same function** (`compute_cell`), fed either by the executor's tensors or by openings checked against committed roots | `src/infer.rs` | idem |
| the dispute: walk down the trace tree, then the tensor tree of the first differing operation, one chunk, one cell judged; first differing leaf decides; padding and input checked by the chain | `src/infer.rs` (`Dispute`, `Prover`) | a cheater at each of the 10 operations (as A and as B), both wrong at the same cell, first differing cell, other input, junk in the padding, forged moves and evidence |
| jobs on the chain: `Hold`/`Unhold` (free bond, models held), `Submit`, `Draw` (seed = hash of the block 2 blocks after the submission, weighted by free bond), `Commit`, `Reveal`, `Close` (silent parties lose their stake, re-draw without them, up to 3 tries), `Move`, `Challenge`, `Settle` (payment only after the window), stakes locked per job, pot split half to the winners and half burned | `src/inferjob.rs`, `TxKind::Infer`, `State::{models, holders, infer, hashes}` | `tests/infer_state.rs` (8): honest agreement and payment after the window, cheater at three operations, silent executor, colluding executors caught by a public challenge, wrong challenge, 3 executions with 1 wrong, silent party in a dispute, input checks; the supply invariant is checked after each step |

Choices made while writing it (all changeable, none measured): `k` is 2 or 3 chosen by the client; stake per executor = max(1 VRL, net escrow); a lost public challenge opens a fresh window; each side of a dispute has one clock of 180 blocks for all its moves, at least 12 for each (docs/28, section 4), and never less than the seconds of `Timing::infer_move_secs` (= `serve_secs`) for a move; commit and reveal phases last 30 blocks and 5 × `serve_secs`.

Added after the first draft: attention for grouped heads (`Scores`, `Context`, `Transpose`: the rows of the heads are stacked, the causal mask reads the token as row modulo T), a word table of int16 values (`EmbedT`), and a bulk executor (`compute_op`, threads) used by `run_input` for every operation; a test compares it with the judge's function cell by cell (`tests/infer_heads.rs`). The node runs the worker loop (`src/inferworker.rs`, flags `--infer-model FILE`, `--infer-bond`, `--infer-watch`), the genesis file may list models (`"models": [{program, weights_root}]`, hash of the genesis covers them only when there are some), and the client has `infer-submit`, `infer-status` and `infer-result` (reads the last token's vector from an executor and checks every hash against the agreed root).

**Real models (`[MEASURED]`, A10 server, 30-core CPU, no GPU used by the Rust side).** `tools/export_qwen3_model.py` writes the integer Qwen3 model of docs/23 as raw arrays; `vearl-infermodel build` makes the model file. The Rust reference execution (the same function the judge uses) gives, for three texts of 5 to 13 tokens, the SAME integers as the GPU engine of `tools/qwen3_int16.py` on every one of the 5 to 13 tokens' last state values, for Qwen3-Embedding-0.6B (589 operations, 0.76 GB) and Qwen3-Embedding-4B (757 operations, 4.1 GB). Time of the reference execution on the CPU: 4B, 5 to 13 tokens 3.6 to 4.6 s; 200 tokens 10 s (+ 1.7 s to commit the tensors); 1,000 tokens 47 s (+ 16.5 s), 14 GB of memory (the attention tensors dominate). A dispute on the real 4B model (one wrong cell) ends in 17 to 18 rounds with 13 KB of moves in total (largest move 7 KB).

Still open on the code side: the sequence length is a parameter of the job (`Program::shapes_for`), so a model program holds Rope tables for the longest sequence; the gains of `Rms` are inline in the program; a retry after a lone survivor restarts the count of tries (bounded by the job deadline only); `Hold` has no model-conformance proof; the executors' GPU path is measured on one GPU type only (section 18); the client-side final step (unrotation and final norm, floating point, public) is in Python only; determinism on a second GPU type is not measured.

## 11. The two text models and the protein model (2026-12-13)

- **ESMC-6B** (protein language model, 80 layers, 2,560 features) runs in the verified program: 2,081 operations, `tools/esmc_int16.py`. The LayerNorms are turned into RMS norms by centering the stream (embedding rows and every matrix that writes into it), the gains are folded into the following matrices, the LayerNorm biases become `Bias` operations, the q/k norm is one group over the whole 2,560 features, attention is bidirectional, and the 1/sqrt(80/36) residual scale is folded into the output matrices. Quality against the float model (12 real proteins): residue cosine 0.9989 mean (worst 0.933), mean-pooled embedding cosine 0.99975. The reference executor equals the GPU engine bit for bit (about 25-31 s plus 6-10 s of hashing for 270-380 residues on the CPU). The client finishes with the final LayerNorm and the unrotation (public float steps).
- **Qwen3-4B and Pythagoras-Prover-4B**: the verified job is one forward pass (logits of the last position). Generation is done as one verified job per token, the client taking the arg-max (or sampling) of the verified logits: `vearl-infermodel generate MODEL TOKENS N [EOS]` does it greedily on the reference executor and prints the chain root (Merkle root of the step trace roots). Measured: 3.4-4.9 s per step on the CPU for a short prompt, so 12 tokens in about 50 s; the cost grows with the prefix because every step recomputes it. A single job with a step tree (sampling inside the program) remains a possible later optimisation: the dispute would first descend the step tree, then run the normal in-step dispute.

## 12. Distributing the model files

The `.vmodel` files are 4.4-6 GB. `vearl-core/tools/model_dist.py` cuts them in parts of 1.5 GiB (a GitHub release asset is limited to 2 GiB), writes `models-infer.json` (parts, sizes, SHA-256) and `SHA256SUMS`, and a miner runs `model_dist.py fetch MANIFEST DIR` (resumable with `curl -C -`, parts checked one by one, then joined and checked as a whole). The download is not trusted: the node recomputes the model id from the loaded file (hash of the program and of the Merkle root of the weights) and serves only a model whose id is in the genesis, so a swapped or corrupted file can never make a worker answer for the wrong model. Tested on Qwen3-4B (3 parts, joined file gives the same model id e87cb994…).

## 13. The client's last step, without Python

For an embedding model (Qwen3-Embedding, ESMC) the verified output is the rotated residual stream; the final norm and the unrotation are a public floating-point tail. The exporters write it in `finish.bin` (`VFIN0001`, d, output scale, eps, norm gain, rotation matrix). A client does:

```
vearl-cli infer-result NODE EXECUTOR JOB MODEL.vmodel STATE.i16 [all]   # reads the rows from an executor, checks every hash against the agreed root, writes raw int16
vearl-infermodel finish FINISH.bin STATE.i16 [--mean]                   # final norm + unrotation (--mean: mean over the rows, e.g. a protein)
```

`all` reads every row (a protein model wants every residue), otherwise only the last row (a text embedding). For the language models there is no tail: the head already gives int16 logits and the client takes the arg-max. Checked against numpy on Qwen3-Embedding-0.6B: maximum difference 2e-14.

## 14. Price of a job (testnet 2 values)

The flat floor of 1 VRL did not depend on the model or on the length of the input, so a 6B-model job on 300 residues could be bought for the price of a toy. The chain now refuses a `Submit` whose escrow is under `floor_price = MIN_ESCROW + ceil(GMAC) * k * PRICE_PER_GMAC`, where GMAC is the number of billions of multiply-accumulates of one execution (`Program::macs_for`: linear layers, attention scores and context) and `PRICE_PER_GMAC = 0.001 VRL` (a tunable testnet value, to be set again on the mainnet from measured costs). `vearl-cli infer-price - MODEL TOKENS K` prints it. For k = 2:

| model | tokens | GMAC per execution | floor |
|---|---|---|---|
| Qwen3-Embedding-4B | 8 / 200 | 29 / 738 | 1.06 / 2.48 VRL |
| Qwen3-4B | 8 / 200 | 29 / 739 | 1.06 / 2.48 VRL |
| Pythagoras-Prover-4B | 500 | 1,891 | 4.78 VRL |
| ESMC-6B | 100 / 300 | 638 / 1,940 | 2.28 / 4.88 VRL |

Unchanged: 10 % of the escrow is burned at creation; each executor locks a stake equal to the net escrow (at least 1 VRL), so cheating costs at least as much as the job pays; the loser's stake is split half to the honest parties and half burned; payment only after the challenge window. A worker's default bond (`--infer-bond`, 5 VRL) therefore serves jobs up to about 5.5 VRL of escrow; a worker that wants bigger jobs raises it. Recommended `k`: 2 by default (blind draw weighted by bond, public challenge window), 3 for jobs of high value.

## 15. Generation in ONE job

Until now a text of N tokens cost N jobs (the client took the arg-max of the verified logits of each job and sent the next one): about 70 s per token on the chain, so a 700-token proof of the prover model took hours of jobs. `InferTx::SubmitGen { model, tokens, new, eos, k, escrow, deadline }` makes it one job: the executors generate up to `new` tokens greedily after the prompt `tokens`, stopping after `eos`. The job is still `k` blind executions with commit-reveal, a dispute game and a challenge window.

**What an executor commits to.** Step `i` is the program run on the prompt and the `i` first generated tokens; its trace root is `S_i`; its token is `argmax(logits_i)` (the first of the highest int16 values, `infer::argmax`). The executor reveals the **generation root** `H("vearl/infer/gen/v1", H(tokens), steps_root)`, where `steps_root` is the Merkle root of `S_0 … S_{n-1}` padded with zero leaves to `new` leaves (so both parties' trees have the same depth). The traces of the steps are not kept (they are far too big): only their roots; a step is computed again when a dispute reaches it.

**Dispute.** The roots differ, so the chain asks each party to reveal its claim `(tokens, steps_root)` (anybody of the group may; the chain checks it hashes to the root). A claim that is no possible generation (more than `new` tokens, a token outside the vocabulary, a token after `eos`, or a shorter run that does not end with `eos`) makes its party lose at once. Then:

1. same `steps_root`, different tokens: both executions of every step agree, so one party's token is not the arg-max of the logits of the first step where the tokens differ. The judge takes the trace root of that step with its Merkle path, **the whole row of logits opened against it**, computes the arg-max and compares (one move of about 300 KB for a 150,000-word vocabulary; a client-side check can do the same);
2. different `steps_root`: both walk down the two Merkle trees of step roots to the first step `j` whose root differs (the usual `Descent`, one round per level, at most 11 for 2,048 steps). If tokens differ at a step `i < j`, case 1 applies at `i`. Otherwise both parties agree on the prompt and on the tokens before `j`, so the rest is **the ordinary game of section 5 on that one step**: the dispute is re-rooted at the two trace roots `S_j` with the input `prompt + tokens[..j]`, and goes down to one operation and one cell of the model.

Steps beyond a party's token count must have a zero leaf and steps within it a non-zero one, otherwise that party loses. When the first different token comes before the first different step, the last move opens the logits of that step against the tree of steps of **either** side (they are the same up to there; until 2026-12-22 the code only took the tree of side A, and an honest side B could not answer). Moves are timed by the clock of docs/28; an honest executor recomputes the disputed step once (cached for the next moves).

**Price.** The committed trace of step `i` is the whole sequence (there is no cache in the protocol), so the compute that is paid for is the sum of `macs_for(prompt + i)` for `i < new` (`floor_price_gen`, same `PRICE_PER_GMAC`); a run that stops early at `eos` is refunded the compute it did not use (section 17). `prompt + new` must fit in 1,024 tokens (`MAX_SEQ`). The commit and reveal windows are `1 + new/32` times longer than a one-pass job's (an executor has to compute every step before it can commit). `vearl-cli infer-price-gen - MODEL PROMPT_TOKENS NEW K` prints the floor.

**Client.** `vearl-cli infer-submit-gen NODE KEY MODEL TOKENS NEW EOS|- K ESCROW` submits; once the job is agreed, `vearl-cli infer-generated NODE EXECUTOR JOB` reads `(tokens, steps_root)` from an executor (`GetInferGen`) and checks that they hash to the agreed root. `vearl-infermodel generate` and `gen-dispute` run the same code locally.

**Limits.** Greedy only (sampling would need the sampler's randomness in the root). Recomputing the prefix at each step makes the cost quadratic in the length; a KV-cache program (where step `i` reads the cached keys and values of earlier steps from the trace of step `i-1`) would make it linear, at the price of a larger program change. The size of the trace of one step (all the tensors of a run, kept in RAM during a dispute) bounds the length a worker can dispute; it grows with the length and has not been measured beyond a few hundred tokens.

## 16. Hardening (2026-12-14)

- **Hostile numbers.** Every request a worker answers (`GetInferSpan`, `GetInferGen`) and every transaction of the inference state machine is fuzzed: `tests/fuzz_infer_state.rs` mutates the transactions of three real life cycles (honest, cheater at a late step, wrong token), re-signs them and applies them to every state the cycle went through (about 655,000 mutants per seed, no panic, money conserved); `src/netfuzz.rs` now sends each inference message and an inference transaction of every kind. With `overflow-checks = true` an unchecked `lo + len` in `open_span` was a remote panic; the span arithmetic is now checked (`tests/infer_robust.rs`).
- **No prompt kept after the job.** A job that is over (settled, failed, expired) drops its prompt (up to 2,048 tokens, 8 KB) and keeps only its length (`n_tokens`). Without this, a flood of cheap jobs grew the state of every node for ever.

## 17. Generation: cost, early stop, client policy, serving (2026-12-14)

- **Incremental executor (no protocol change).** The trace that is committed to is still the full run of each step, but an honest executor no longer recomputes it from scratch: a causal model gives the same values for the rows of the earlier tokens, so step `i` copies them from step `i-1` and computes only the new row of each tensor, the new column of the attention scores and the new row of the softmax (`run_input_inc`, `reuse_val` in `infer.rs`). `tests/infer_incremental.rs` checks that every tensor equals the full run, cell for cell, at every length. The work of the matrix products goes from quadratic to linear in the length; what stays quadratic is hashing the attention tensors of each step. The step that follows a tampered step (tests only) and the recomputation of a step for a dispute use the full run.
- **Early stop is refunded.** The chain does not know how many tokens were generated, only the agreed root. A job with a stop token is therefore settled by `InferTx::SettleGen { job, claim }`: the claim (tokens and steps root) must be well formed and hash to the agreed root (`gen_root`), and the executors are paid `escrow * floor(n steps) / floor(limit)` (`early_stop_pay`); the rest goes back to the client. A plain `Settle` is refused for such a job, so nobody can skip the refund. Workers send `SettleGen` themselves.
- **When to use a result (client policy).** `vearl-cli infer-advice ESCROW_VRL` prints it: under 20 VRL at stake, k = 2 and the result may be used at `agreed` (two blind executions agree; a wrong result can still be challenged until the window ends); from 20 VRL, k = 3 and wait for `settled`. `vearl-cli infer-wait NODE JOB [agreed|settled] [TIMEOUT]` blocks until then (exit 0), or exits 2 if the job failed or expired, 3 on timeout.
- **Serving spans.** `GetInferSpan` is answered outside the node lock (the trace is borrowed as one `Arc`), with at most 4 openings at the same time; the others get "busy, try again".
- **Miner.** `vearl-miner infer-models --from MANIFEST [NAME ...]` downloads the parts listed by `tools/model_dist.py make`, checks each part and the joined file (SHA-256), installs `NAME.vmodel` in `<home>/infer` and turns the model on in `miner.json` (`"infer_models"`; `"infer_watch": true` also recomputes agreed jobs to challenge). Where the files are hosted is a setting (`--from`, `VEARL_INFER_MODELS_URL`), not code. Each model needs 4-6 GB of RAM and a bond (default 5 VRL, so jobs up to about 5.5 VRL).
- **Sampling.** `InferTx::SubmitSample { ..., sampling: Sampling { top_k, unit } }` (a variant appended to the enum) makes a generation draw each token instead of taking the highest logit: among the `top_k` (2 to 256) highest, with a weight that halves every 16 `unit`s of raw logit below the best (`2^30 * 2^(-j/16)` by an integer recurrence, `sample_weights`), and the draw is `blake3(job id, step) mod total weight` (`pick` in `infer.rs`). All integer, so the judge recomputes the draw from the opened row of logits exactly, and a wrong token is still decided by one row; the job id commits to the sampler (`infer_sample_id`). The raw logit scale is `s_logit` of the export (about 0.0017 for Qwen3-4B): for a temperature `T`, `unit = T * ln 2 / (16 * s_logit)` (T = 0.6 gives about 15). `vearl-cli infer-submit-sample NODE KEY MODEL TOKENS NEW EOS|- TOP_K UNIT K ESCROW`. The seed of the draws is public: it is a reproducible choice, not a secret one.
- **Dependencies (cargo audit, 2026-12-14).** `snow` 0.9.6 -> 0.9.7 (handshake DoS and possible leak of an encrypted public key: it is the Noise transport of every node), `serde_json` 1.0.151 -> 1.0.157 (stack overflow on untrusted input), `webpki-roots` 1.0.9 -> 1.0.12. Still reported: `curve25519-dalek` 4.1.3 (AVX-512 backend bug; the fix needs a major version of `ed25519-dalek`, and that backend is not what a stable build compiles, to be confirmed) and `bincode` 1.3.3 (unmaintained; it fixes the wire format, so it stays).
- **Measured on the A10 build server (30 cores, 40 GB), Qwen3-4B.** A step with the incremental executor: 2.8 s at 120 tokens of context (12.5 s before, matrix products on one thread and `Model::check` at every step were the cost, now fixed: the units of `par_units` are dealt round-robin, the known rows are copied, the model is checked once per generation); 29 s at 1,000 tokens (15 s of compute + 14 s hashing the trace). A 12-token generation after 120 prompt tokens: 52 s against 162 s with `VEARL_NO_INCREMENTAL=1`. **RAM: 24.5 GB at 1,000 tokens** (9 GB of weights + two traces of about 7.5 GB: the step before is kept to be reused), so `MAX_SEQ` is 1,024, not 2,048. What is still quadratic: the hash of the whole trace of each step (the committed object), which a future cache program would remove.

## 18. The executors' GPU path (2026-12-16)

A node built with the `gpu` feature puts the weights of each model it serves on an NVIDIA GPU (`Model::accelerate`, `src/int16gpu.rs`, `gpu/vearl_int16.cu`) and computes there the operations that cost the time: `Linear`, `MatMulT`, `Scores`, `Context` and `Softmax`. The other operations, the hashing and the dispute stay on the CPU. **Nothing changes in the protocol**: the values are those of the CPU code, value for value.

- **How it stays exact.** int8 tensor cores (WMMA) multiply signed bytes only. An int16 value is split into two signed planes, `v = 256 * hi + lo + 128`; the terms in 128 are added back from the sums of the rows. Every partial sum is an exact 32-bit integer for up to 65,536 terms; the recombination, the multiplier, the shift and the saturation are 64-bit integer arithmetic. The softmax is the integer one of docs/23 with the same table.
- **Safety.** At load time the card runs a self-test against the reference functions, with the largest magnitudes and the longest sums; a card that differs is not used. Any failure during a job (no memory, a CUDA error) makes the CPU compute that operation. `VEARL_INFER_GPU=off` turns the GPU off, `VEARL_INFER_GPU=N` chooses the device (default: the first mining GPU).
- **Memory.** About the size of the model file (4-6.5 GB) per model served, plus a few hundred MB of buffers. A model that does not fit is computed on the CPU.
- **Checked (`[MEASURED]`, A10).** `tests/infer_gpu.rs`: every tensor equal to the CPU run for four small shapes and seven lengths, the same generation root with the earlier steps reused, concurrent jobs. The four testnet-2 models (120 tokens): same trace root and output on CPU and GPU. A real network with one GPU executor and one CPU executor on Qwen3-4B: the two agreed and the job settled. All the `infer*` tests with the GPU build, cheaters and disputes included.
- **Speed (`[MEASURED]`, A10 + 30-core CPU, Qwen3-4B).** A generation step at 1,000 tokens of context: 5 to 8 s of execution + 1 s of hashing, against 29 s before. Part of this gain is on the CPU side and applies without a GPU: the cheat hook of the tests is no longer called on every value of an honest run, and the tensors of a trace are hashed on all cores (14 s -> 1 s). What is left is mostly copying tensors to and from the card and the element-wise operations.
- **Not measured.** Any GPU other than the A10 (the kernel compiles for sm_80, 86, 89 and 90), Windows, and the speed on a machine with few CPU cores.

## 19. Late copies and the queue of a sender (2026-12-16)

A sender's nonces are a sequence: a pending transaction that can never apply holds back all the following ones until the node evicts it (30 s). Both holders
of a model, and both nodes of a side of a dispute, send the same step (`Draw`, `Close`, `Settle`, a move), so one copy always loses; the loser's next
`Commit` then waited behind it and could miss the commit window, which costs the stake. Measured: 7 failures out of 60 runs of the two-executor test.

- **Consensus rule:** a step that another node already made is valid and has NO effect (the sender pays its fee and its nonce is used). This covers `Draw`,
  `Close` (nothing overdue or job over), `Settle` on a finished job, `Challenge` (no result open to it) and a `Move` the game refuses from a party of the dispute.
  `Commit` and `Reveal` are unchanged: they are the sender's own duty and a late one is still refused.
- A worker does not send `Draw` while too few holders can be drawn (`State::infer_can_draw`).
- After a reorganisation the transactions of the abandoned blocks go back into the queue in nonce order together with the pending ones (before, they were
  added after them, all refused, and the pending ones left behind a hole).
- The explorer index does not count a second copy (`index.rs`).

Result: 0 failures out of 60 runs of the same test.

Related fix in the tensor-program worker (`net.rs`): a run dropped while another branch gave the job to someone else is now recomputed when the chain
comes back, also for a COMPLETE job (before, nobody could answer the client's data requests and the honest worker's bond was slashed).
